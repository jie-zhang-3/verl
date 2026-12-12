# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""FlyDSL (MLIR / ROCDL) kernels for the fused linear cross entropy on AMD CDNA GPUs.

Design (mirrors the optimized TileLang gfx950 backend):

* ``linear_cross_entropy_fwd_mainloop``: one CTA per (256 tokens x 256 vocab) tile, 8 waves (2 along tokens
  x 4 along vocab, 128x64 per wave), full-K bf16/fp16 GEMM on ``v_mfma_f32_32x32x16`` with fp32
  accumulators.  Operands are streamed global -> LDS with ``buffer_load ... lds`` (direct-to-LDS DMA)
  into a NUM_STAGES-deep XOR-swizzled LDS ring.  The MFMA operands are *swapped* (A = weight rows, B = hidden
  rows), so each lane owns whole token columns of the accumulator: the per-token online-softmax statistics
  need no cross-lane shuffles, only an 8-way merge through a small LDS table.  The epilogue applies
  bias / softcap / 1/T and writes per-(token, vocab tile) ``max``, ``sum exp(z - max)``,
  ``sum exp(z - max) * z`` partials (``[num_splits, M]`` fp32).  Target logits are captured in the same
  epilogue: per-lane compare for small topk, bucketed (row tile, vocab tile) lists + an LDS staging pass
  for large topk.
* ``linear_cross_entropy_bwd_dlogits``: same main loop over one vocab chunk, epilogue recomputes
  ``p = exp(z - lse)`` and writes bf16 ``dlogits = (p * (-g_sum - g_ent * (z - mean)) [+ g at label]) * dz/draw``.
* small FlyDSL helpers: partial merge (``local_reduce`` / ``finalize_local``), TP pack / finalize, the
  sparse one-hot label scatter for large topk, and the [H, M] fp32 -> [M, H] transpose-cast of dH.

All tunables live in ``FWD_CONFIG`` / ``BWD_CONFIG`` (and the kernel factory kwargs) so they can be
swept without touching kernel bodies.
"""

import contextlib
import functools
import os
import tempfile

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as _marith
from flydsl._mlir.dialects import llvm, scf
from flydsl._mlir.dialects import memref as _memref
from flydsl._mlir.dialects import vector as _mvector
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import arith, buffer_ops, const_expr, gpu, range_constexpr, rocdl, vector
from flydsl.expr import math as fmath
from flydsl.expr.typing import T
from flydsl.utils.smem_allocator import SmemAllocator, SmemPtr

WAVE = 64
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
_NEG_INF = float("-inf")

# ----------------------------------------------------------------------------------------------------
# Tunables (sweep these when retuning).  Tile / wave geometry is shared by forward and backward main loops.
# ----------------------------------------------------------------------------------------------------
FWD_CONFIG = dict(
    BLOCK_M=256,  # tokens per CTA
    BLOCK_N=256,  # vocab per CTA (= one forward split)
    BLOCK_K=64,
    WAVES_M=2,  # waves along tokens
    WAVES_N=4,  # waves along vocab
    NUM_STAGES=2,  # LDS ring depth (stage = (BLOCK_M + BLOCK_N) * BLOCK_K * 2 bytes)
    GROUP=8,  # grouped rasterization: GROUP row tiles x (all) vocab tiles
    XCD_REMAP=True,  # give each XCD a contiguous range of tiles (L2 locality on 8-XCD MI350X)
    DMA_AUX=0,  # cache-policy bits of the global->LDS DMA
    DMA_ASM=True,  # issue the DMA as inline asm (keeps LLVM from serialising it against ds_reads)
    SCHED=True,  # interleave next-K-step ds_reads with the current MFMAs (sched_group_barrier)
    COMPARE_MAX_TOPK=4,  # topk <= this: capture target logits by per-lane compare, else bucketed capture
    WAVES_PER_EU=0,
    XK_PREFETCH=True,  # read the next K tile's first fragments right after the per-tile barrier (_FwdMainLoop)
    XK_PRE=2,  # MFMAs of the last K step issued before the per-tile barrier
    EPI_PK=True,  # packed (v_pk_*_f32) FMA / add in the softmax-partials epilogue
    TREE_SEL=True,  # compare capture: binary select tree on the label offset bits
)
BWD_CONFIG = dict(
    BLOCK_M=256,
    BLOCK_N=256,
    BLOCK_K=64,
    WAVES_M=2,
    WAVES_N=4,
    NUM_STAGES=2,
    GROUP=8,
    XCD_REMAP=True,
    DMA_AUX=0,
    DMA_ASM=True,
    SCHED=True,
    WAVES_PER_EU=0,
    STORE_LDS=True,  # dlogits fast path: stage the bf16 tile through LDS -> 16-byte row-contiguous stores
    STORE_AUX=3,  # cache-policy bits of the dlogits stores (sc0|sc1 streaming: ~1% faster than 0)
    XK_PREFETCH=True,  # pipelined K-tile boundary (_FwdMainLoop.run_pipelined) in the dlogits main loop
    XK_PRE=2,  # MFMAs of the last K step issued before the per-tile barrier
)
NUM_XCDS = 8


# ----------------------------------------------------------------------------------------------------
# Toolkit / launch helpers
# ----------------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _toolkit_path():
    """ROCm toolkit path whose ``llvm/bin/ld.lld`` MLIR can invoke.

    The pip ROCm SDK (``_rocm_sdk_devel``) ships ``ld.lld`` as a small launcher that resolves the real
    binary from ``argv[0]``; MLIR's ROCDL serializer invokes it as plain ``ld.lld`` and the launcher
    fails ("Could not find path component of main program").  In that case build a private toolkit
    directory whose ``llvm/bin/ld.lld`` links the real ``lld`` and whose ``amdgcn`` links the device
    libraries.  Returns None when the ambient toolkit works as is.
    """
    base = os.environ.get("ROCM_PATH") or os.environ.get("ROCM_HOME") or "/opt/rocm"
    lld = os.path.join(base, "llvm", "bin", "ld.lld")
    real = None
    for cand in (os.path.join(base, "llvm", "bin", "lld"), os.path.join(base, "lib", "llvm", "bin", "lld")):
        if os.path.isfile(cand):
            real = os.path.realpath(cand)
            break
    try:
        is_launcher = os.path.isfile(lld) and os.path.getsize(os.path.realpath(lld)) < (1 << 20)
    except OSError:
        is_launcher = False
    if not is_launcher or real is None:
        return None
    root = os.path.join(tempfile.gettempdir(), f"verl_flydsl_toolkit_{os.getuid()}")
    bindir = os.path.join(root, "llvm", "bin")
    os.makedirs(bindir, exist_ok=True)
    links = {os.path.join(bindir, "ld.lld"): real}
    amdgcn = os.path.join(base, "amdgcn")
    if os.path.isdir(amdgcn):
        links[os.path.join(root, "amdgcn")] = os.path.realpath(amdgcn)
    for dst, src in links.items():
        if os.path.realpath(dst) != src:
            tmp = f"{dst}.{os.getpid()}"
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp)
            os.symlink(src, tmp)
            os.replace(tmp, dst)
    return root


@contextlib.contextmanager
def _toolkit_env():
    path = _toolkit_path()
    if path is None:
        yield
        return
    prev = os.environ.get("ROCM_PATH")
    os.environ["ROCM_PATH"] = path
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("ROCM_PATH", None)
        else:
            os.environ["ROCM_PATH"] = prev


class _Launcher:
    """Calls a ``@flyc.jit`` launcher on the current torch stream (compiling on first use)."""

    __slots__ = ("fn", "compiled")

    def __init__(self, fn):
        self.fn = fn
        self.compiled = False

    def __call__(self, *args):
        stream = torch.cuda.current_stream()
        if self.compiled:
            return self.fn(*args, stream)
        with _toolkit_env():
            out = self.fn(*args, stream)
        self.compiled = True
        return out


@functools.cache
def gcn_arch() -> str:
    try:
        return torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
    except Exception:  # pragma: no cover
        return ""


@functools.lru_cache(maxsize=1)
def _source_digest() -> str:
    import hashlib

    with open(__file__, "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()[:16]


def _cache_tag(*params) -> str:
    """FlyDSL's disk-cache key covers the launcher source and its scalar closure values only; helper
    classes and dict/object configs are invisible to it.  Each launcher references this tag (source
    digest of this file + its build parameters) so any edit or config change recompiles."""
    return f"{_source_digest()}:{params!r}"


def _hints(waves_per_eu):
    return {"waves_per_eu": waves_per_eu} if waves_per_eu else {}


# ----------------------------------------------------------------------------------------------------
# IR helpers (plain Python, traced inline inside kernel bodies)
# ----------------------------------------------------------------------------------------------------
def _raw(x):
    if isinstance(x, ir.Value):
        return x
    if hasattr(x, "ir_value"):
        return _raw(x.ir_value())
    return arith._to_raw(x)


def _v(x):
    if isinstance(x, arith.ArithValue):
        return x
    return arith.ArithValue(_raw(x))


def _ci(n):
    return _v(arith.constant(int(n), type=T.i32))


def _ci64(n):
    return _v(arith.constant(int(n), type=T.i64))


def _cf(x):
    return _v(arith.constant(float(x), type=T.f32))


def _i64(x):
    return _v(arith.extsi(T.i64, _raw(x)))


def _min(a, b):
    return _v(arith.minsi(_raw(a), _raw(b)))


def _max(a, b):
    return _v(arith.maxsi(_raw(a), _raw(b)))


def _fmax(a, b):
    return _v(arith.maxnumf(_raw(a), _raw(b)))


def _sel(c, a, b):
    return _v(arith.select(_raw(c), _raw(a), _raw(b)))


def _divu(a, b):
    return _v(arith.divui(_raw(a), _raw(b)))


def _exp2(x):
    return _v(fmath.exp2(_raw(x), fastmath=arith.FastMathFlags.afn))


def _log2(x):
    return _v(fmath.log2(_raw(x)))


def _ext(vec, i):
    return _v(vector.extract(vec, static_position=[i], dynamic_position=[]))


def _tid():
    return _v(fx.thread_idx.x)


def _bid():
    return _v(fx.block_idx.x)


def _rfl(x):
    return _v(rocdl.readfirstlane(T.i32, _raw(x)))


def _rsrc(tensor, base_bytes=None, nbytes=None):
    """Buffer resource on ``tensor`` (+ optional i64 byte base offset, exact i64 byte size)."""
    kw = {}
    if base_bytes is not None:
        kw["base_byte_offset"] = _raw(base_bytes)
    if nbytes is not None:
        kw["num_records_bytes"] = _raw(nbytes)
        return buffer_ops.create_buffer_resource(tensor, max_size=False, **kw)
    return buffer_ops.create_buffer_resource(tensor, max_size=True, **kw)


def _clamp_bytes(nbytes_i64):
    return _v(arith.minsi(_raw(nbytes_i64), _raw(_ci64(0xFFFFFFFF))))


def _load(rsrc, off, dtype, vec=1, mask=None):
    mask = None if mask is None else _raw(mask)
    return buffer_ops.buffer_load(rsrc, _raw(off), vec_width=vec, dtype=dtype, mask=mask)


def _store(val, rsrc, off, mask=None, cache_modifier=0):
    buffer_ops.buffer_store(
        _raw(val), rsrc, _raw(off), mask=None if mask is None else _raw(mask), cache_modifier=cache_modifier
    )


def _lds_index(off):
    return _raw(arith.index_cast(T.index, _raw(off)))


def _lds_store(val, view, off):
    _memref.store(_raw(val), view, [_lds_index(off)])


def _lds_load(view, off):
    return _v(_memref.load(view, [_lds_index(off)]))


def _waitcnt_vm(n=0):
    llvm.InlineAsmOp(None, [], f"s_waitcnt vmcnt({int(n)})", "", has_side_effects=True)


def _tanh(x):
    """tanh via exp2 (fp32; abs error ~1e-7)."""
    ax = _v(fmath.absf(_raw(x)))
    e = _exp2(ax * _cf(2.0 * LOG2E))
    t = _cf(1.0) - _cf(2.0) / (e + _cf(1.0))
    return _sel(x < _cf(0.0), -t, t)


def _tree_reduce(vals, op):
    """Pairwise reduction (short dependency chains)."""
    vals = list(vals)
    while len(vals) > 1:
        nxt = [op(vals[2 * t], vals[2 * t + 1]) for t in range(len(vals) // 2)]
        if len(vals) % 2:
            nxt.append(vals[-1])
        vals = nxt
    return vals[0]


def _pk_softmax_partials(ys, c2, nm2, valids=None):
    """sum(e) and sum(e * y) with e = exp2(y * c2 + nm2), using packed (v_pk_*_f32) FMA / add on value pairs."""
    v2 = T.vec(2, T.f32)
    c2v = vector.broadcast(v2, _raw(c2))
    nmv = vector.broadcast(v2, _raw(nm2))
    sacc = [None, None]
    wacc = [None, None]
    for k in range(0, len(ys), 2):
        yv = vector.from_elements(v2, [_raw(ys[k]), _raw(ys[k + 1])])
        av = fmath.fma(yv, c2v, nmv)
        e0 = _exp2_hw(_ext(av, 0))
        e1 = _exp2_hw(_ext(av, 1))
        if valids is not None:
            e0 = _sel(valids[k], e0, _cf(0.0))
            e1 = _sel(valids[k + 1], e1, _cf(0.0))
        ev = vector.from_elements(v2, [_raw(e0), _raw(e1)])
        sl = (k // 2) % 2
        if sacc[sl] is None:
            sacc[sl] = ev
            wacc[sl] = _marith.mulf(ev, yv)
        else:
            sacc[sl] = _marith.addf(sacc[sl], ev)
            wacc[sl] = fmath.fma(ev, yv, wacc[sl])
    S = sacc[0] if sacc[1] is None else _marith.addf(sacc[0], sacc[1])
    W = wacc[0] if wacc[1] is None else _marith.addf(wacc[0], wacc[1])
    return _ext(S, 0) + _ext(S, 1), _ext(W, 0) + _ext(W, 1)


def _max3_tree(vals):
    """max via a ternary tree (maps onto v_max3_f32)."""
    vals = list(vals)
    while len(vals) > 1:
        nxt = []
        for t in range(0, len(vals), 3):
            grp = vals[t : t + 3]
            r = grp[0]
            for x in grp[1:]:
                r = _fmax_nn(r, x)
            nxt.append(r)
        vals = nxt
    return vals[0]


def _fadd(a, b):
    return a + b


def _fmax_nn(a, b):
    """max of non-NaN values (no NaN canonicalisation -> v_max3_f32 trees)."""
    return _v(arith.maxnumf(_raw(a), _raw(b), fastmath=arith.FastMathFlags.nnan))


def _exp2_hw(x):
    """Raw v_exp_f32 (no denormal range reduction; inputs here are <= 0, tiny results flush to 0)."""
    return _v(rocdl.exp2(T.f32, _raw(x)))


def _fma_dot(pairs, nacc):
    """sum(a * b) with ``nacc`` independent FMA chains."""
    accs = []
    for k, (a, b) in enumerate(pairs):
        if k < nacc:
            accs.append(a * b)
        else:
            accs[k % nacc] = _v(fmath.fma(_raw(a), _raw(b), _raw(accs[k % nacc])))
    return _tree_reduce(accs, _fadd)


def _tree_select(ys, VT, lc):
    """Pick the lane value at vocab offset ``lc`` (offsets vt * 32 + i * 8 + j, j < 4) with a binary
    select tree on the bits of ``lc``; returns (value, hit)."""
    vals = [ys[(vt, i * 4 + j)] for vt in range(VT) for i in range(4) for j in range(4)]
    bit = 1
    while len(vals) > 1:
        if bit == 4:
            bit = 8
        cnd = _v(arith.cmpi(arith.CmpIPredicate.ne, _raw(lc & _ci(bit)), _raw(_ci(0))))
        vals = [_sel(cnd, vals[2 * t + 1], vals[2 * t]) for t in range(len(vals) // 2)]
        bit *= 2
    in_rng = _v(arith.cmpi(arith.CmpIPredicate.ult, _raw(lc), _raw(_ci(VT * 32))))
    no4 = _v(arith.cmpi(arith.CmpIPredicate.eq, _raw(lc & _ci(4)), _raw(_ci(0))))
    return vals[0], _v(arith.andi(_raw(in_rng), _raw(no4)))


def _tile_coords(pid, num_r, num_c, group, xcd_remap):
    """Map a 1-D CTA id to (row tile, col tile): optional XCD remap + grouped (GROUP rows) order."""
    if xcd_remap:
        total = num_r * num_c
        per = _divu(total, _ci(NUM_XCDS))
        rem = total - per * _ci(NUM_XCDS)
        xcd = pid & _ci(NUM_XCDS - 1)
        local = pid >> 3
        pid = xcd * per + _min(xcd, rem) + local
    width = _ci(group) * num_c
    gid = _divu(pid, width)
    first = gid * _ci(group)
    gsize = _min(num_r - first, _ci(group))
    inner = pid - gid * width
    row = first + (inner - _divu(inner, gsize) * gsize)
    col = _divu(inner, gsize)
    return row, col


# ----------------------------------------------------------------------------------------------------
# Shared GEMM main loop: acc[vt][tt] (32x32 MFMA tiles, rows = vocab, cols = tokens) over full K.
# ----------------------------------------------------------------------------------------------------
class _Geom:
    def __init__(self, cfg, K, dtype):
        self.BM = cfg["BLOCK_M"]
        self.BN = cfg["BLOCK_N"]
        self.BK = cfg["BLOCK_K"]
        self.WAVES_M = cfg["WAVES_M"]
        self.WAVES_N = cfg["WAVES_N"]
        self.THREADS = self.WAVES_M * self.WAVES_N * WAVE
        self.WM = self.BM // self.WAVES_M
        self.WN = self.BN // self.WAVES_N
        assert self.WM % 32 == 0 and self.WN % 32 == 0
        self.TT = self.WM // 32  # token sub-tiles per wave
        self.VT = self.WN // 32  # vocab sub-tiles per wave
        assert self.BK % 16 == 0 and K % self.BK == 0, (K, self.BK)
        self.K = K
        self.KT = K // self.BK
        self.KS = self.BK // 16
        self.CHUNKS = self.BK // 8  # 16-byte chunks per LDS row
        assert self.CHUNKS in (2, 4, 8)
        self.dtype = dtype
        self.ROW_BYTES = self.BK * 2
        self.H_BYTES = self.BM * self.ROW_BYTES
        self.W_BYTES = self.BN * self.ROW_BYTES
        self.STAGE_BYTES = self.H_BYTES + self.W_BYTES
        self.NS = cfg.get("NUM_STAGES", 2)
        assert self.NS >= 2
        self.OPERAND_BYTES = self.NS * self.STAGE_BYTES
        # XOR swizzle of the 16-byte chunks: phys = logical ^ ((row >> SWZ) % CHUNKS), so that any 16
        # consecutive rows of one logical chunk hit 16 distinct 16-byte bank groups.
        self.SWZ = max(0, (256 // self.ROW_BYTES).bit_length() - 1)
        assert self.H_BYTES % (self.THREADS * 16) == 0 and self.W_BYTES % (self.THREADS * 16) == 0
        self.DMA_H = self.H_BYTES // (self.THREADS * 16)
        self.DMA_W = self.W_BYTES // (self.THREADS * 16)
        assert (self.DMA_H + self.DMA_W) * (cfg.get("NUM_STAGES", 2) - 2) <= 63
        self.aux = cfg.get("DMA_AUX", 0)
        self.dma_asm = cfg.get("DMA_ASM", True)
        self.sched = cfg.get("SCHED", True)
        self.dma_cpol = {0: "", 1: " sc0", 2: " sc1", 3: " sc0 sc1"}.get(self.aux, "")

    def elem_type(self):
        return T.bf16 if self.dtype == "bf16" else T.f16

    def mfma(self, a, b, c):
        if self.dtype == "bf16":
            return rocdl.mfma_f32_32x32x16_bf16(T.vec(16, T.f32), [a, b, c, 0, 0, 0])
        return rocdl.mfma_f32_32x32x16_f16(T.vec(16, T.f32), [a, b, c, 0, 0, 0])


class _MainLoop:
    """Builds the K loop for one CTA tile.  ``hidden`` rows [row0, row0+BM), ``weight`` rows [col0, ...)."""

    def __init__(self, g, smem_base, hidden, weight, row0, rows_left, wrow0, wrows_left):
        self.g = g
        tid = _tid()
        self.lane = tid & _ci(WAVE - 1)
        self.wave = _rfl(tid >> 6)
        assert g.WAVES_N & (g.WAVES_N - 1) == 0, "WAVES_N must be a power of two"
        self.wave_m = self.wave >> (g.WAVES_N.bit_length() - 1)
        self.wave_n = self.wave & _ci(g.WAVES_N - 1)
        self.wm0 = self.wave_m * _ci(g.WM)
        self.wn0 = self.wave_n * _ci(g.WN)
        K2 = g.K * 2
        # Buffer resources over just this CTA's rows: rows past the end read back as zeros.
        h_base = _i64(row0) * _ci64(K2)
        h_bytes = _i64(_min(rows_left, _ci(g.BM))) * _ci64(K2)
        self.h_rsrc = _rsrc(hidden, h_base, h_bytes)
        w_base = _i64(wrow0) * _ci64(K2)
        w_bytes = _i64(_min(wrows_left, _ci(g.BN))) * _ci64(K2)
        self.w_rsrc = _rsrc(weight, w_base, w_bytes)
        # LDS views.
        self.smem_base = smem_base
        self.lds_e = SmemPtr(smem_base, 0, g.elem_type(), shape=(g.OPERAND_BYTES // 2,)).get()
        lds_addr = _v(_memref.extract_aligned_pointer_as_index(self.lds_e))
        self.lds_addr = _v(arith.index_cast(T.i64, _raw(lds_addr)))
        # Per-thread DMA source offsets (bytes, without the K offset) for the XOR-swizzled LDS layout:
        # LDS (row, phys chunk) holds global (row, phys chunk ^ ((row >> SWZ) % CHUNKS)).
        CH = g.CHUNKS
        self.h_voff = []
        for i in range_constexpr(g.DMA_H):
            idx = _ci(i * g.THREADS) + self.wave * _ci(WAVE) + self.lane
            row = idx >> (CH.bit_length() - 1)
            pch = idx & _ci(CH - 1)
            lch = pch ^ ((row >> g.SWZ) & _ci(CH - 1))
            self.h_voff.append(row * _ci(K2) + lch * _ci(16))
        self.w_voff = []
        for i in range_constexpr(g.DMA_W):
            idx = _ci(i * g.THREADS) + self.wave * _ci(WAVE) + self.lane
            row = idx >> (CH.bit_length() - 1)
            pch = idx & _ci(CH - 1)
            lch = pch ^ ((row >> g.SWZ) & _ci(CH - 1))
            self.w_voff.append(row * _ci(K2) + lch * _ci(16))
        self.wave_dma_off = _i64(self.wave * _ci(WAVE * 16))
        # Fragment read offsets (elements) inside a stage.
        hi = self.lane >> 5
        lo = self.lane & _ci(31)
        self.pch8 = []
        for ks in range_constexpr(g.KS):
            lch = _ci(ks * 2) + hi
            self.pch8.append((lch ^ ((lo >> g.SWZ) & _ci(CH - 1))) * _ci(8))
        self.h_lane = (self.wm0 + lo) * _ci(g.BK)
        self.w_lane = _ci(g.H_BYTES // 2) + (self.wn0 + lo) * _ci(g.BK)
        self.c16 = _ci(16)
        self.c0 = _ci(0)
        self.caux = _ci(g.aux)

    def issue_dma(self, k_tile, stage):
        """Global -> LDS DMA of K tile ``k_tile`` (i32) into ``stage`` (i32)."""
        g = self.g
        soff = k_tile * _ci(g.ROW_BYTES)
        stage_base = self.lds_addr + _i64(stage) * _ci64(g.STAGE_BYTES) + self.wave_dma_off
        jobs = [(self.h_rsrc, self.h_voff[i], i * g.THREADS * 16) for i in range(g.DMA_H)]
        jobs += [(self.w_rsrc, self.w_voff[i], g.H_BYTES + i * g.THREADS * 16) for i in range(g.DMA_W)]
        for rsrc, voff, lds_off in jobs:
            if g.dma_asm:
                # Opaque to LLVM: no conservative "vmcnt(0) before the next ds_read" is inserted; the
                # main loop waits for the DMA explicitly before its barrier.
                m0 = _rfl(_v(arith.trunci(T.i32, _raw(stage_base + _ci64(lds_off)))))
                llvm.InlineAsmOp(
                    None,
                    [_raw(voff), rsrc, _raw(soff), _raw(m0)],
                    "s_mov_b32 m0, $3\n\ts_nop 0\n\tbuffer_load_dwordx4 $0, $1, $2 offen lds" + g.dma_cpol,
                    "v,s,s,s,~{m0}",
                    has_side_effects=True,
                )
            else:
                ptr = buffer_ops.create_llvm_ptr(_raw(stage_base + _ci64(lds_off)), address_space=3)
                rocdl.raw_ptr_buffer_load_lds(
                    rsrc, ptr, _raw(self.c16), _raw(voff), _raw(soff), _raw(self.c0), _raw(self.caux)
                )

    def run(self):
        """Full-K main loop (NUM_STAGES-deep DMA ring, one barrier per K tile); returns the accumulators."""
        g = self.g
        NS, KT = g.NS, g.KT
        inflight = (NS - 2) * (g.DMA_H + g.DMA_W)
        zero = _raw(arith.constant_vector(0.0, T.vec(16, T.f32)))
        for s_ in range(NS - 1):
            self.issue_dma(_ci(min(s_, KT - 1)), _ci(s_))
        _waitcnt_vm(inflight)
        gpu.barrier()
        idx = lambda n: _raw(arith.constant(int(n), index=True))  # noqa: E731
        for_op = scf.ForOp(idx(0), idx(KT), idx(1), [zero] * (g.VT * g.TT))
        with ir.InsertionPoint(for_op.body):
            kt = _v(arith.index_cast(T.i32, _raw(for_op.induction_variable)))
            nxt = kt + _ci(NS - 1)
            if NS & (NS - 1) == 0:
                nstage, stage = nxt & _ci(NS - 1), kt & _ci(NS - 1)
            else:
                nstage = _v(arith.remui(_raw(nxt), _raw(_ci(NS))))
                stage = _v(arith.remui(_raw(kt), _raw(_ci(NS))))
            self.issue_dma(_min(nxt, _ci(KT - 1)), nstage)
            accs = self.compute(stage, list(for_op.inner_iter_args))
            _waitcnt_vm(inflight)
            gpu.barrier()
            scf.YieldOp([_raw(a) for a in accs])
        if inflight:
            # Drain the (clamped, never read) tail DMAs before any epilogue reuses the operand LDS.
            _waitcnt_vm(0)
        return list(for_op.results)

    def _read_frags(self, st, ks):
        g = self.g
        vt8 = T.vec(8, g.elem_type())
        hb = st + self.h_lane + self.pch8[ks]
        wb = st + self.w_lane + self.pch8[ks]
        bf = [vector.load_op(vt8, self.lds_e, [_lds_index(hb + _ci(tt * 32 * g.BK))]) for tt in range(g.TT)]
        af = [vector.load_op(vt8, self.lds_e, [_lds_index(wb + _ci(vt * 32 * g.BK))]) for vt in range(g.VT)]
        return af, bf

    def compute(self, stage, accs):
        """MFMAs of one K tile read from LDS ``stage``; ``accs`` is a flat list [vt * TT + tt].

        Fragments of K step ``ks + 1`` are read while the MFMAs of step ``ks`` issue (register double
        buffer); with ``SCHED`` the ds_reads are interleaved one per MFMA via sched_group_barrier.
        """
        g = self.g
        st = stage * _ci(g.STAGE_BYTES // 2)
        accs = list(accs)
        nfr = g.TT + g.VT
        nmf = g.TT * g.VT
        cur = self._read_frags(st, 0)
        for ks in range(g.KS):
            nxt = self._read_frags(st, ks + 1) if ks + 1 < g.KS else None
            af, bf = cur
            for vt in range(g.VT):
                for tt in range(g.TT):
                    accs[vt * g.TT + tt] = g.mfma(af[vt], bf[tt], accs[vt * g.TT + tt])
            if g.sched and nxt is not None:
                for _ in range(min(nfr, nmf)):
                    rocdl.sched_mfma(1)
                    rocdl.sched_dsrd(1)
                if nmf > nfr:
                    rocdl.sched_mfma(nmf - nfr)
                rocdl.sched_barrier(0)
            cur = nxt
        return accs


class _FwdMainLoop(_MainLoop):
    """Forward-only main loop variant: the K-step-0 fragments of the next K tile are read right after the
    per-tile barrier and carried through the loop, so they overlap the last MFMAs of the current tile
    instead of stalling the start of the next one.  The barrier moves before the last K step (all reads of
    the current stage are complete by then), which still protects the stage the next DMA overwrites."""

    def _mfma_step(self, accs, cur, overlap_reads, lo=0, hi=None):
        g = self.g
        af, bf = cur
        order = [(vt, tt) for vt in range(g.VT) for tt in range(g.TT)]
        order = order[lo:hi]
        for vt, tt in order:
            accs[vt * g.TT + tt] = g.mfma(af[vt], bf[tt], accs[vt * g.TT + tt])
        if g.sched and overlap_reads:
            nfr = g.TT + g.VT
            nmf = len(order)
            for _ in range(min(nfr, nmf)):
                rocdl.sched_mfma(1)
                rocdl.sched_dsrd(1)
            if nmf > nfr:
                rocdl.sched_mfma(nmf - nfr)
            rocdl.sched_barrier(0)

    xk_pre = 0

    def run_pipelined(self):
        g = self.g
        NS, KT = g.NS, g.KT
        inflight = (NS - 2) * (g.DMA_H + g.DMA_W)
        zero = _raw(arith.constant_vector(0.0, T.vec(16, T.f32)))
        for s_ in range(NS - 1):
            self.issue_dma(_ci(min(s_, KT - 1)), _ci(s_))
        _waitcnt_vm(inflight)
        gpu.barrier()
        af0, bf0 = self._read_frags(_ci(0), 0)
        nacc = g.VT * g.TT
        idx = lambda n: _raw(arith.constant(int(n), index=True))  # noqa: E731
        init = [zero] * nacc + [_raw(a) for a in af0] + [_raw(b) for b in bf0]
        for_op = scf.ForOp(idx(0), idx(KT), idx(1), init)
        with ir.InsertionPoint(for_op.body):
            args = list(for_op.inner_iter_args)
            accs = args[:nacc]
            cur = (args[nacc : nacc + g.VT], args[nacc + g.VT :])
            kt = _v(arith.index_cast(T.i32, _raw(for_op.induction_variable)))
            nxt = kt + _ci(NS - 1)
            nk = kt + _ci(1)
            if NS & (NS - 1) == 0:
                nstage, stage, stage1 = nxt & _ci(NS - 1), kt & _ci(NS - 1), nk & _ci(NS - 1)
            else:
                nstage = _v(arith.remui(_raw(nxt), _raw(_ci(NS))))
                stage = _v(arith.remui(_raw(kt), _raw(_ci(NS))))
                stage1 = _v(arith.remui(_raw(nk), _raw(_ci(NS))))
            self.issue_dma(_min(nxt, _ci(KT - 1)), nstage)
            st = stage * _ci(g.STAGE_BYTES // 2)
            for ks in range(g.KS - 1):
                nx = self._read_frags(st, ks + 1)
                self._mfma_step(accs, cur, True)
                cur = nx
            pre = self.xk_pre
            if pre:
                self._mfma_step(accs, cur, False, 0, pre)
                rocdl.sched_barrier(0)
            _waitcnt_vm(inflight)
            gpu.barrier()
            nx = self._read_frags(stage1 * _ci(g.STAGE_BYTES // 2), 0)
            self._mfma_step(accs, cur, True, pre, None)
            scf.YieldOp([_raw(a) for a in accs] + [_raw(a) for a in nx[0]] + [_raw(b) for b in nx[1]])
        if inflight:
            _waitcnt_vm(0)
        return list(for_op.results)[:nacc]


def _value_vocab_offsets(g):
    """Static vocab offset (relative to wn0 + 4 * (lane >> 5)) and acc index of every lane value."""
    out = []
    for vt in range(g.VT):
        for i in range(4):
            for j in range(4):
                out.append((vt, i * 4 + j, vt * 32 + i * 8 + j))
    return out


# ----------------------------------------------------------------------------------------------------
# Forward main loop
# ----------------------------------------------------------------------------------------------------
@functools.cache
def linear_cross_entropy_fwd_mainloop(
    N: int,
    K: int,
    topk: int,
    dtype: str = "bf16",
    HAS_BIAS: bool = False,
    HAS_SOFTCAP: bool = False,
    CAPTURE: str = "compare",
    **overrides,
):
    """Fused forward GEMM + online-softmax partials + target-logit capture.

    Launch: ``(hidden, weight, bias, labels_i32, target, pmax, psum, pwsum, cap_offsets, cap_entries,
    cap_cols, M, vocab_start, inv_t, softcap, inv_softcap)``.  Partials are ``[num_splits, M]`` fp32
    with ``num_splits = ceil(N / BLOCK_N)``; ``target`` [M, topk] fp32 must be zero-initialised.
    ``CAPTURE``: "compare" (labels_i32 [M, topk] global ids) or "bucket" (cap_* from
    ``bucket_target_labels``).
    """
    cfg = dict(FWD_CONFIG)
    cfg.update(overrides)
    g = _Geom(cfg, K, dtype)
    assert CAPTURE in ("compare", "bucket", "none")
    BM, BN, THREADS = g.BM, g.BN, g.THREADS
    num_splits_c = (N + BN - 1) // BN
    STAT_SLOTS = g.WAVES_N * 2
    Z_PITCH = BN + 4  # fp32 staging row pitch (bucket capture)
    HALF = g.WM  # token rows staged per pass (one wave row)
    stage_bytes = HALF * Z_PITCH * 4 if CAPTURE == "bucket" else 0
    stats_off = max(g.OPERAND_BYTES, stage_bytes)
    stats_off = (stats_off + 127) // 128 * 128
    STATS_BYTES = 3 * STAT_SLOTS * BM * 4
    allocator = SmemAllocator(None, arch=gcn_arch() or "gfx950", global_sym_name="lce_fwd_smem")
    allocator.ptr = stats_off + STATS_BYTES
    assert allocator.ptr <= 163840, allocator.ptr
    offs = _value_vocab_offsets(g)
    group, xcd_remap = cfg["GROUP"], cfg["XCD_REMAP"]
    XK_PREFETCH = bool(cfg.get("XK_PREFETCH", True))
    EPI_PK = bool(cfg.get("EPI_PK", True))
    XK_PRE = int(cfg.get("XK_PRE", 0))  # MFMAs of the last K step issued before the per-tile barrier
    FULL_N = N % BN == 0  # every vocab column of every tile is valid: no masking in the epilogue
    TREE_SEL = cfg.get("TREE_SEL", True) and (g.VT & (g.VT - 1)) == 0

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def lce_fwd_kernel(
        hidden: fx.Tensor,
        weight: fx.Tensor,
        bias: fx.Tensor,
        labels: fx.Tensor,
        target: fx.Tensor,
        pmax: fx.Tensor,
        psum: fx.Tensor,
        pwsum: fx.Tensor,
        cap_offsets: fx.Tensor,
        cap_entries: fx.Tensor,
        cap_cols: fx.Tensor,
        M: fx.Int32,
        vocab_start: fx.Int32,
        inv_t: fx.Float32,
        softcap: fx.Float32,
        inv_softcap: fx.Float32,
    ):
        Mv = _v(M)
        num_r = (Mv + _ci(BM - 1)) >> (BM.bit_length() - 1)
        row_t, col_t = _tile_coords(_bid(), num_r, _ci(num_splits_c), group, xcd_remap)
        row0 = row_t * _ci(BM)
        col0 = col_t * _ci(BN)
        smem = allocator.get_base()
        ml = _FwdMainLoop(g, smem, hidden, weight, row0, Mv - row0, col0, _ci(N) - col0)
        tid = _tid()
        lane = ml.lane
        hi4 = (lane >> 5) * _ci(4)
        lo = lane & _ci(31)

        ml.xk_pre = XK_PRE
        if const_expr(XK_PREFETCH):
            accs = ml.run_pipelined()
        else:
            accs = ml.run()

        # ---------------- epilogue ----------------
        # Work in the unscaled domain y (raw [+ bias], or tanh(raw / softcap)); the logit is z = y * zscale
        # with zscale > 0, so max / argmax commute with the scale and exp(z - m) = exp2(y * c2 - m_y * c2)
        # with c2 = zscale * log2(e) (one FMA + exp2 per value).
        inv_t_v = _v(inv_t)
        if const_expr(HAS_SOFTCAP):
            zscale = _v(softcap) * inv_t_v
        else:
            zscale = inv_t_v
        c2 = zscale * _cf(LOG2E)
        if const_expr(CAPTURE == "compare"):
            # Issue the label loads first so their latency hides behind the softmax math.
            t_rsrc = _rsrc(target, None, _i64(Mv) * _ci64(topk * 4))
            l_rsrc = _rsrc(labels, None, _i64(Mv) * _ci64(topk * 4))
            lab_base = _v(vocab_start) + col0 + ml.wn0 + hi4
            labs = []
            for tt in range_constexpr(g.TT):
                row_c = _min(row0 + ml.wm0 + _ci(tt * 32) + lo, Mv - _ci(1))
                labs.append([_v(_load(l_rsrc, row_c * _ci(topk) + _ci(q), T.i32)) for q in range(topk)])
        if const_expr(HAS_BIAS):
            b_rsrc = _rsrc(bias)  # host pads bias to a multiple of BLOCK_N
            bvals = {}
            for vt in range_constexpr(g.VT):
                for i in range_constexpr(4):
                    bv = _load(b_rsrc, col0 + ml.wn0 + hi4 + _ci(vt * 32 + i * 8), T.f32, vec=4)
                    for j in range_constexpr(4):
                        bvals[(vt, i * 4 + j)] = _ext(bv, j)
        if const_expr(not FULL_N):
            n_valid = _ci(N) - col0 - ml.wn0 - hi4  # value valid iff its static offset < n_valid
            valid = {}
            for vt, idx, off in offs:
                valid[(vt, idx)] = _ci(off) < n_valid
        neg_inf = _cf(_NEG_INF)
        stats_e = SmemPtr(smem, stats_off, T.f32, shape=(3 * STAT_SLOTS * BM,)).get()
        slot = ml.wave_n * _ci(2) + (lane >> 5)
        if const_expr(CAPTURE == "bucket"):
            zst = SmemPtr(smem, 0, T.f32, shape=(HALF * Z_PITCH,)).get()
        zs_all = []
        for tt in range_constexpr(g.TT):
            tok = ml.wm0 + _ci(tt * 32) + lo
            ys = {}
            for vt, idx, off in offs:
                raw = _ext(accs[vt * g.TT + tt], idx)
                if const_expr(HAS_BIAS):
                    raw = raw + bvals[(vt, idx)]
                if const_expr(HAS_SOFTCAP):
                    raw = _tanh(raw * _v(inv_softcap))
                ys[(vt, idx)] = raw
            if const_expr(FULL_N):
                cand = [ys[(vt, idx)] for vt, idx, off in offs]
            else:
                cand = [_sel(valid[(vt, idx)], ys[(vt, idx)], neg_inf) for vt, idx, off in offs]
            m_y = _max3_tree(cand)
            if const_expr(FULL_N):
                nm2 = _cf(0.0) - m_y * c2
            else:
                nm2 = _cf(0.0) - _sel(m_y == neg_inf, _cf(0.0), m_y) * c2
            if const_expr(EPI_PK):
                s, w = _pk_softmax_partials(
                    [ys[(vt, idx)] for vt, idx, off in offs],
                    c2,
                    nm2,
                    None if FULL_N else [valid[(vt, idx)] for vt, idx, off in offs],
                )
                w = w * zscale
            else:
                es = []
                for vt, idx, off in offs:
                    y = ys[(vt, idx)]
                    e = _exp2_hw(_v(fmath.fma(_raw(y), _raw(c2), _raw(nm2))))
                    if const_expr(not FULL_N):
                        e = _sel(valid[(vt, idx)], e, _cf(0.0))
                    es.append((e, y))
                s = _tree_reduce([e for e, _ in es], _fadd)
                w = _fma_dot(es, 4) * zscale
            m = m_y * zscale
            base = slot * _ci(BM) + tok
            for q, val in ((0, m), (1, s), (2, w)):
                _lds_store(val, stats_e, base + _ci(q * STAT_SLOTS * BM))
            if const_expr(CAPTURE == "compare"):
                row = row0 + tok
                for q in range_constexpr(topk):
                    lc = labs[tt][q] - lab_base
                    if const_expr(TREE_SEL):
                        # values ordered by k = vt * 16 + i * 4 + j  <->  offset vt * 32 + i * 8 + j
                        val, hit = _tree_select(ys, g.VT, lc)
                        val = val * zscale
                    else:
                        hit = None
                        val = _cf(0.0)
                        for vt, idx, off in offs:
                            h = lc == _ci(off)
                            val = _sel(h, ys[(vt, idx)], val)
                            hit = h if hit is None else _v(arith.ori(_raw(hit), _raw(h)))
                        val = val * zscale
                    _store(val, t_rsrc, row * _ci(topk) + _ci(q), mask=hit)
            if const_expr(CAPTURE == "bucket"):
                zs_all.append(ys)

        # ---------------- merge the 2 * WAVES_N per-token partials, write [num_splits, M] ----------------
        gpu.barrier()
        if tid < _ci(BM):
            M_ = neg_inf
            vals = []
            for sl in range_constexpr(STAT_SLOTS):
                b = _ci(sl * BM) + tid
                mm = _lds_load(stats_e, b)
                ss = _lds_load(stats_e, b + _ci(STAT_SLOTS * BM))
                ww = _lds_load(stats_e, b + _ci(2 * STAT_SLOTS * BM))
                vals.append((mm, ss, ww))
                M_ = _fmax(M_, mm)
            M_safe = _sel(M_ == neg_inf, _cf(0.0), M_)
            S_ = _cf(0.0)
            W_ = _cf(0.0)
            for mm, ss, ww in vals:
                c = _exp2((mm - M_safe) * _cf(LOG2E))
                S_ = S_ + ss * c
                W_ = W_ + ww * c
            pbase = _i64(col_t) * _i64(Mv) * _ci64(4)
            pbytes = _i64(Mv) * _ci64(4)
            row = row0 + tid
            for t_, val in ((pmax, M_), (psum, S_), (pwsum, W_)):
                _store(val, _rsrc(t_, pbase, pbytes), row)

        if const_expr(CAPTURE == "bucket"):
            t_rsrc = _rsrc(target, None, _i64(Mv) * _ci64(topk * 4))
            o_rsrc = _rsrc(cap_offsets)
            e_rsrc = _rsrc(cap_entries)
            c_rsrc = _rsrc(cap_cols)
            bucket = row_t * _ci(num_splits_c) + col_t
            beg = _v(_load(o_rsrc, bucket, T.i32))
            end = _v(_load(o_rsrc, bucket + _ci(1), T.i32))
            for half in range_constexpr(g.WAVES_M):
                if ml.wave_m == _ci(half):
                    for tt in range_constexpr(g.TT):
                        zs = zs_all[tt]
                        rowl = _ci(tt * 32) + lo
                        for vt in range_constexpr(g.VT):
                            for i in range_constexpr(4):
                                vec = vector.from_elements(
                                    T.vec(4, T.f32), [_raw(zs[(vt, i * 4 + j)]) for j in range(4)]
                                )
                                eoff = rowl * _ci(Z_PITCH) + ml.wn0 + hi4 + _ci(vt * 32 + i * 8)
                                vector.store(vec, zst, [_lds_index(eoff)], alignment=16)
                gpu.barrier()
                hrow0 = row0 + _ci(half * HALF)
                for e in range(_raw(beg + tid), _raw(end), THREADS):
                    e_i = _v(arith.index_cast(T.i32, _raw(e)))
                    flat = _v(_load(e_rsrc, e_i, T.i32))
                    col = _v(_load(c_rsrc, e_i, T.i32))
                    rl = _divu(flat, _ci(topk)) - hrow0
                    ok = _v(arith.andi(_raw(rl >= _ci(0)), _raw(rl < _ci(HALF))))
                    rlc = _max(_min(rl, _ci(HALF - 1)), _ci(0))
                    val = _lds_load(zst, rlc * _ci(Z_PITCH) + col) * zscale
                    _store(val, t_rsrc, flat, mask=ok)
                gpu.barrier()

    cache_tag = _cache_tag("fwd", N, K, topk, dtype, HAS_BIAS, HAS_SOFTCAP, CAPTURE, sorted(cfg.items()))

    @flyc.jit
    def launch(
        hidden: fx.Tensor,
        weight: fx.Tensor,
        bias: fx.Tensor,
        labels: fx.Tensor,
        target: fx.Tensor,
        pmax: fx.Tensor,
        psum: fx.Tensor,
        pwsum: fx.Tensor,
        cap_offsets: fx.Tensor,
        cap_entries: fx.Tensor,
        cap_cols: fx.Tensor,
        M: fx.Int32,
        vocab_start: fx.Int32,
        inv_t: fx.Float32,
        softcap: fx.Float32,
        inv_softcap: fx.Float32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008 (FlyDSL launcher idiom)
    ):
        _tag = cache_tag  # noqa: F841  (part of the FlyDSL disk-cache key)
        allocator.finalized = False
        ctx = CompilationContext.get_current()
        with ir.InsertionPoint(ctx.gpu_module_body):
            allocator.finalize()
        num_r = (M + BM - 1) // BM
        lce_fwd_kernel(
            hidden,
            weight,
            bias,
            labels,
            target,
            pmax,
            psum,
            pwsum,
            cap_offsets,
            cap_entries,
            cap_cols,
            M,
            vocab_start,
            inv_t,
            softcap,
            inv_softcap,
        ).launch(grid=(num_r * num_splits_c, 1, 1), block=(THREADS, 1, 1), stream=stream)

    if cfg.get("WAVES_PER_EU"):
        launch.compile_hints = _hints(cfg["WAVES_PER_EU"])
    runner = _Launcher(launch)
    runner_meta = dict(num_splits=num_splits_c, block_m=BM, block_n=BN)

    def run(
        hidden,
        weight,
        bias,
        labels,
        target,
        pmax,
        psum,
        pwsum,
        cap_offsets,
        cap_entries,
        cap_cols,
        vocab_start,
        inv_t,
        softcap,
        inv_softcap,
    ):
        runner(
            hidden,
            weight,
            bias,
            labels,
            target,
            pmax,
            psum,
            pwsum,
            cap_offsets,
            cap_entries,
            cap_cols,
            int(hidden.shape[0]),
            int(vocab_start),
            float(inv_t),
            float(softcap),
            float(inv_softcap),
        )

    run.meta = runner_meta
    return run


def bucket_target_labels(labels, vocab_start, vocab_size, block_m, block_n, num_splits):
    """Host glue (O(M * topk)): group flat label indices by (row tile, vocab tile) for the bucketed capture.

    Returns int32 ``offsets`` [num_row_tiles * num_splits + 1], ``entries`` [M * topk] (flat ``row * topk + k``)
    and ``cols`` [M * topk] (column inside the vocab tile).  Labels outside the local vocab sort past the
    last bucket and are never captured (their target logit stays 0).
    """
    num_tokens, topk = labels.shape
    num_buckets = (num_tokens + block_m - 1) // block_m * num_splits
    # int32 keys (num_buckets + 1 < 2**31 for any realistic shape): ~2x faster radix sort than int64.
    idt = torch.int32 if (num_buckets + 1) < 2**31 and num_tokens * topk < 2**31 else torch.int64
    local = labels.to(idt) - vocab_start
    valid = (local >= 0) & (local < vocab_size)
    rows = torch.arange(num_tokens, device=labels.device, dtype=idt).unsqueeze(1)
    key = (rows // block_m) * num_splits + local.clamp(0, vocab_size - 1) // block_n
    key = torch.where(valid, key, num_buckets).reshape(-1)
    sorted_key, entries = torch.sort(key)
    bucket_ids = torch.arange(num_buckets + 1, device=labels.device, dtype=idt)
    offsets = torch.searchsorted(sorted_key, bucket_ids, out_int32=True)
    cols = (local.reshape(-1).clamp(0, vocab_size - 1) % block_n).to(torch.int32)[entries]
    return offsets, entries.to(torch.int32), cols


# ----------------------------------------------------------------------------------------------------
# Backward: dlogits recompute for one vocab chunk
def _bwd_slow_epilogue(
    g,
    ml,
    accs,
    N,
    Mv,
    ld,
    row0,
    ccol0,
    col0,
    vocab_start,
    inv_t,
    softcap,
    inv_softcap,
    bias,
    labels,
    g_label,
    lse,
    mean_logits,
    g_sum,
    g_ent,
    dlogits,
    HAS_LOGPROBS_GRAD,
    HAS_ENTROPY_GRAD,
    dense,
    HAS_BIAS,
    HAS_SOFTCAP,
):
    """General dlogits epilogue (bias / softcap / partial tiles / label columns): per-value selects."""
    et = g.elem_type()
    lane = ml.lane
    hi4 = (lane >> 5) * _ci(4)
    lo = lane & _ci(31)
    offs = _value_vocab_offsets(g)
    n_valid = _ci(N) - col0 - ml.wn0 - hi4
    inv_t_v = inv_t
    if HAS_BIAS:
        b_rsrc = _rsrc(bias)
        bvals = {}
        for vt in range(g.VT):
            for i in range(4):
                bv = _load(b_rsrc, col0 + ml.wn0 + hi4 + _ci(vt * 32 + i * 8), T.f32, vec=4)
                for j in range(4):
                    bvals[(vt, i * 4 + j)] = _ext(bv, j)
    valid = {}
    for vt, idx, off in offs:
        valid[(vt, idx)] = _ci(off) < n_valid
    row_rsrc = _rsrc(lse, None, _i64(Mv) * _ci64(4))
    mean_rsrc = _rsrc(mean_logits, None, _i64(Mv) * _ci64(4))
    gs_rsrc = _rsrc(g_sum, None, _i64(Mv) * _ci64(4))
    ge_rsrc = _rsrc(g_ent, None, _i64(Mv) * _ci64(4))
    lab_rsrc = _rsrc(labels, None, _i64(Mv) * _ci64(4))
    gl_rsrc = _rsrc(g_label, None, _i64(Mv) * _ci64(4))
    dl_base = _i64(row0) * _i64(ld) * _ci64(2)
    dl_bytes = _i64(_min(Mv - row0, _ci(g.BM))) * _i64(ld) * _ci64(2)
    dl_rsrc = _rsrc(dlogits, dl_base, dl_bytes)
    lab_base = vocab_start + col0 + ml.wn0 + hi4
    sc_t = softcap * inv_t_v
    for tt in range(g.TT):
        tokl = ml.wm0 + _ci(tt * 32) + lo
        rc = _min(row0 + tokl, Mv - _ci(1))
        lse2 = _v(_load(row_rsrc, rc, T.f32)) * _cf(LOG2E)
        if HAS_LOGPROBS_GRAD:
            a = _cf(0.0) - _v(_load(gs_rsrc, rc, T.f32))
        else:
            a = _cf(0.0)
        if HAS_ENTROPY_GRAD:
            ge = _v(_load(ge_rsrc, rc, T.f32))
            a = a + ge * _v(_load(mean_rsrc, rc, T.f32))
            b = _cf(0.0) - ge
        if dense:
            lc = _v(_load(lab_rsrc, rc, T.i32)) - lab_base
            gl = _v(_load(gl_rsrc, rc, T.f32))
        for vt in range(g.VT):
            for i in range(4):
                outs = []
                for j in range(4):
                    idx = i * 4 + j
                    off = vt * 32 + i * 8 + j
                    raw = _ext(accs[vt * g.TT + tt], idx)
                    if HAS_BIAS:
                        raw = raw + bvals[(vt, idx)]
                    if HAS_SOFTCAP:
                        th = _tanh(raw * inv_softcap)
                        z = th * sc_t
                        scale = (_cf(1.0) - th * th) * inv_t_v
                    else:
                        z = raw * inv_t_v
                        scale = inv_t_v
                    p = _exp2(z * _cf(LOG2E) - lse2)
                    if HAS_ENTROPY_GRAD:
                        grad = p * (a + b * z)
                    else:
                        grad = p * a
                    if dense:
                        grad = grad + _sel(lc == _ci(off), gl, _cf(0.0))
                    d = _sel(valid[(vt, idx)], grad * scale, _cf(0.0))
                    outs.append(_raw(arith.truncf(et, _raw(d))))
                vec = vector.from_elements(T.vec(4, et), outs)
                eoff = tokl * ld + ccol0 + ml.wn0 + hi4 + _ci(vt * 32 + i * 8)
                _store(vec, dl_rsrc, eoff)


def _splat(x, n=16):
    return _mvector.broadcast(T.vec(n, T.f32), _raw(x))


def _bwd_epilogue(
    cfg,
    g,
    ml,
    accs,
    N,
    Mv,
    ld,
    row0,
    ccol0,
    col0,
    vocab_start,
    inv_t,
    softcap,
    inv_softcap,
    bias,
    labels,
    g_label,
    lse,
    mean_logits,
    g_sum,
    g_ent,
    dlogits,
    HAS_LOGPROBS_GRAD,
    HAS_ENTROPY_GRAD,
    dense,
    HAS_BIAS,
    HAS_SOFTCAP,
):
    """dlogits epilogue.  Without bias / softcap, a wave whose tile is fully in range and holds no label
    column takes a slim branch-free path: ``d = exp2(acc * c1 - lse2) * (A + B * acc)`` on packed fp32
    vectors with per-row ``A`` / ``B`` / ``lse2`` folded once per token sub-tile; every other wave
    (partial vocab tile, label column inside the wave's 64 columns, ~0.5 waves per CTA) runs the general
    per-value epilogue."""
    args = (
        g,
        ml,
        accs,
        N,
        Mv,
        ld,
        row0,
        ccol0,
        col0,
        vocab_start,
        inv_t,
        softcap,
        inv_softcap,
        bias,
        labels,
        g_label,
        lse,
        mean_logits,
        g_sum,
        g_ent,
        dlogits,
        HAS_LOGPROBS_GRAD,
        HAS_ENTROPY_GRAD,
        dense,
        HAS_BIAS,
        HAS_SOFTCAP,
    )
    if HAS_BIAS or HAS_SOFTCAP:
        _bwd_slow_epilogue(*args)
        return
    et = g.elem_type()
    lane = ml.lane
    hi4 = (lane >> 5) * _ci(4)
    lo = lane & _ci(31)
    nb = _i64(Mv) * _ci64(4)
    row_rsrc = _rsrc(lse, None, nb)
    mean_rsrc = _rsrc(mean_logits, None, nb)
    gs_rsrc = _rsrc(g_sum, None, nb)
    ge_rsrc = _rsrc(g_ent, None, nb)
    lab_rsrc = _rsrc(labels, None, nb)
    rcs, lses, gss, ges, means = [], [], [], [], []
    hit = None
    wave_lab0 = vocab_start + col0 + ml.wn0
    for tt in range(g.TT):
        tokl = ml.wm0 + _ci(tt * 32) + lo
        rc = _min(row0 + tokl, Mv - _ci(1))
        rcs.append(rc)
        lses.append(_v(_load(row_rsrc, rc, T.f32)))
        if HAS_LOGPROBS_GRAD:
            gss.append(_v(_load(gs_rsrc, rc, T.f32)))
        if HAS_ENTROPY_GRAD:
            ges.append(_v(_load(ge_rsrc, rc, T.f32)))
            means.append(_v(_load(mean_rsrc, rc, T.f32)))
        if dense:
            rel = _v(_load(lab_rsrc, rc, T.i32)) - wave_lab0
            h = _v(_marith.cmpi(_marith.CmpIPredicate.ult, _raw(rel), _raw(_ci(g.WN))))
            hit = h if hit is None else _v(_marith.ori(_raw(hit), _raw(h)))
    full = _v(_marith.cmpi(_marith.CmpIPredicate.sle, _raw(col0 + _ci(g.BN)), _raw(_ci(N))))
    cond = full
    if dense:
        bal = _v(rocdl.ballot(T.i64, _raw(hit)))
        nohit = _v(_marith.cmpi(_marith.CmpIPredicate.eq, _raw(bal), _raw(_ci64(0))))
        cond = _v(_marith.andi(_raw(full), _raw(nohit)))
    if_op = scf.IfOp(_raw(cond), [], has_else=True)
    with ir.InsertionPoint(if_op.then_block):
        dl_base = _i64(row0) * _i64(ld) * _ci64(2)
        dl_bytes = _i64(_min(Mv - row0, _ci(g.BM))) * _i64(ld) * _ci64(2)
        dl_rsrc = _rsrc(dlogits, dl_base, dl_bytes)
        c1 = _splat(inv_t * _cf(LOG2E))
        inv_t2 = inv_t * inv_t
        col_base = ccol0 + ml.wn0 + hi4
        store_lds = cfg.get("STORE_LDS", True)
        saux = cfg.get("STORE_AUX", 0)
        WN = g.WN
        CPR = WN // 8  # 16-byte chunks per wave row
        if store_lds:
            assert CPR == 8 and g.BM * g.BN * 2 <= g.OPERAND_BYTES
            # Wave-private [WM, WN] bf16 tile in the (idle) operand LDS; 16-byte chunks XOR-swizzled by
            # (row >> 1) & 7 so both the 8-byte fragment writes and the 16-byte row reads are conflict-free.
            wbase = ml.wave * _ci(g.WM * WN)
        for tt in range(g.TT):
            tokl = ml.wm0 + _ci(tt * 32) + lo
            nl = _splat(_cf(0.0) - lses[tt] * _cf(LOG2E))
            a = (_cf(0.0) - gss[tt]) if HAS_LOGPROBS_GRAD else _cf(0.0)
            if HAS_ENTROPY_GRAD:
                a = a + ges[tt] * means[tt]
                bv = _splat((_cf(0.0) - ges[tt]) * inv_t2)
            av = _splat(a * inv_t)
            row_off = tokl * ld + col_base
            if store_lds:
                lrow = _ci(tt * 32) + lo
                lsw = (lrow >> 1) & _ci(7)
                lrow_e = wbase + lrow * _ci(WN) + hi4
            for vt in range(g.VT):
                acc = _raw(accs[vt * g.TT + tt])
                t = _mvector.fma(acc, c1, nl)
                ps = [_raw(rocdl.exp2(T.f32, _raw(_ext(t, k)))) for k in range(16)]
                pv = _mvector.from_elements(T.vec(16, T.f32), ps)
                coef = _mvector.fma(acc, bv, av) if HAS_ENTROPY_GRAD else av
                d = _marith.mulf(pv, coef)
                dh = _marith.truncf(T.vec(16, et), d)
                for i in range(4):
                    piece = _mvector.extract_strided_slice(T.vec(4, et), dh, [i * 4], [4], [1])
                    if store_lds:
                        q = _ci(vt * 4 + i) ^ lsw
                        _mvector.store(piece, ml.lds_e, [_lds_index(lrow_e + q * _ci(8))])
                    else:
                        _store(piece, dl_rsrc, row_off + _ci(vt * 32 + i * 8), cache_modifier=saux)
        if store_lds:
            rsub = lane >> 3
            ch = lane & _ci(7)
            gcol = ccol0 + ml.wn0 + ch * _ci(8)
            vt8 = T.vec(8, et)
            for it in range(g.WM // 8):
                r = _ci(it * 8) + rsub
                pch = ch ^ ((r >> 1) & _ci(7))
                val = vector.load_op(vt8, ml.lds_e, [_lds_index(wbase + r * _ci(WN) + pch * _ci(8))])
                _store(val, dl_rsrc, (ml.wm0 + r) * ld + gcol, cache_modifier=saux)
        scf.YieldOp([])
    with ir.InsertionPoint(if_op.else_block):
        _bwd_slow_epilogue(*args)
        scf.YieldOp([])


# ----------------------------------------------------------------------------------------------------
@functools.cache
def linear_cross_entropy_bwd_dlogits(
    N: int,
    K: int,
    dtype: str = "bf16",
    HAS_LOGPROBS_GRAD: bool = True,
    HAS_ENTROPY_GRAD: bool = True,
    DENSE_LABEL: bool = True,
    HAS_BIAS: bool = False,
    HAS_SOFTCAP: bool = False,
    **overrides,
):
    """Recompute logits of one vocab chunk and write ``dlogits`` (``dtype``) of shape [M, ld].

    Launch: ``(hidden, weight, bias, labels_i32 [M], g_label [M], lse, mean_logits, g_sum, g_ent, dlogits,
    vocab_start, vocab_offset, chunk_cols, inv_t, softcap, inv_softcap)``; ``chunk_cols`` (multiple of
    BLOCK_N) is both the number of columns written and the row stride of ``dlogits``.  With
    ``DENSE_LABEL`` the one-hot ``+g`` term of the single label per row is added in the epilogue;
    otherwise it is left to ``linear_cross_entropy_bwd_label_scatter``.
    """
    cfg = dict(BWD_CONFIG)
    cfg.update(overrides)
    g = _Geom(cfg, K, dtype)
    BM, BN, THREADS = g.BM, g.BN, g.THREADS
    allocator = SmemAllocator(None, arch=gcn_arch() or "gfx950", global_sym_name="lce_bwd_smem")
    allocator.ptr = g.OPERAND_BYTES
    group, xcd_remap = cfg["GROUP"], cfg["XCD_REMAP"]
    dense = DENSE_LABEL and HAS_LOGPROBS_GRAD
    XK_PREFETCH = bool(cfg.get("XK_PREFETCH", False))
    XK_PRE = int(cfg.get("XK_PRE", 0))

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def lce_bwd_kernel(
        hidden: fx.Tensor,
        weight: fx.Tensor,
        bias: fx.Tensor,
        labels: fx.Tensor,
        g_label: fx.Tensor,
        lse: fx.Tensor,
        mean_logits: fx.Tensor,
        g_sum: fx.Tensor,
        g_ent: fx.Tensor,
        dlogits: fx.Tensor,
        M: fx.Int32,
        vocab_start: fx.Int32,
        vocab_offset: fx.Int32,
        chunk_cols: fx.Int32,
        inv_t: fx.Float32,
        softcap: fx.Float32,
        inv_softcap: fx.Float32,
    ):
        Mv = _v(M)
        ld = _v(chunk_cols)
        num_r = (Mv + _ci(BM - 1)) >> (BM.bit_length() - 1)
        num_c = ld >> (BN.bit_length() - 1)
        row_t, col_t = _tile_coords(_bid(), num_r, num_c, group, xcd_remap)
        row0 = row_t * _ci(BM)
        ccol0 = col_t * _ci(BN)  # column inside the chunk
        col0 = _v(vocab_offset) + ccol0  # local vocab id of the tile's first column
        smem = allocator.get_base()
        ml = _FwdMainLoop(g, smem, hidden, weight, row0, Mv - row0, col0, _ci(N) - col0)
        if const_expr(XK_PREFETCH):
            ml.xk_pre = XK_PRE
            accs = ml.run_pipelined()
        else:
            accs = ml.run()

        # ---------------- epilogue ----------------
        _bwd_epilogue(
            cfg,
            g,
            ml,
            accs,
            N,
            Mv,
            ld,
            row0,
            ccol0,
            col0,
            _v(vocab_start),
            _v(inv_t),
            _v(softcap),
            _v(inv_softcap),
            bias,
            labels,
            g_label,
            lse,
            mean_logits,
            g_sum,
            g_ent,
            dlogits,
            HAS_LOGPROBS_GRAD,
            HAS_ENTROPY_GRAD,
            dense,
            HAS_BIAS,
            HAS_SOFTCAP,
        )

    cache_tag = _cache_tag(
        "bwd", N, K, dtype, HAS_LOGPROBS_GRAD, HAS_ENTROPY_GRAD, DENSE_LABEL, HAS_BIAS, HAS_SOFTCAP, sorted(cfg.items())
    )

    @flyc.jit
    def launch(
        hidden: fx.Tensor,
        weight: fx.Tensor,
        bias: fx.Tensor,
        labels: fx.Tensor,
        g_label: fx.Tensor,
        lse: fx.Tensor,
        mean_logits: fx.Tensor,
        g_sum: fx.Tensor,
        g_ent: fx.Tensor,
        dlogits: fx.Tensor,
        M: fx.Int32,
        vocab_start: fx.Int32,
        vocab_offset: fx.Int32,
        chunk_cols: fx.Int32,
        inv_t: fx.Float32,
        softcap: fx.Float32,
        inv_softcap: fx.Float32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008 (FlyDSL launcher idiom)
    ):
        _tag = cache_tag  # noqa: F841  (part of the FlyDSL disk-cache key)
        allocator.finalized = False
        ctx = CompilationContext.get_current()
        with ir.InsertionPoint(ctx.gpu_module_body):
            allocator.finalize()
        num_r = (M + BM - 1) // BM
        num_c = chunk_cols // BN
        lce_bwd_kernel(
            hidden,
            weight,
            bias,
            labels,
            g_label,
            lse,
            mean_logits,
            g_sum,
            g_ent,
            dlogits,
            M,
            vocab_start,
            vocab_offset,
            chunk_cols,
            inv_t,
            softcap,
            inv_softcap,
        ).launch(grid=(num_r * num_c, 1, 1), block=(THREADS, 1, 1), stream=stream)

    if cfg.get("WAVES_PER_EU"):
        launch.compile_hints = _hints(cfg["WAVES_PER_EU"])
    runner = _Launcher(launch)

    def run(
        hidden,
        weight,
        bias,
        labels,
        g_label,
        lse,
        mean_logits,
        g_sum,
        g_ent,
        dlogits,
        vocab_start,
        vocab_offset,
        chunk_cols,
        inv_t,
        softcap,
        inv_softcap,
    ):
        assert chunk_cols % BN == 0
        runner(
            hidden,
            weight,
            bias,
            labels,
            g_label,
            lse,
            mean_logits,
            g_sum,
            g_ent,
            dlogits,
            int(hidden.shape[0]),
            int(vocab_start),
            int(vocab_offset),
            int(chunk_cols),
            float(inv_t),
            float(softcap),
            float(inv_softcap),
        )

    run.meta = dict(block_m=BM, block_n=BN)
    return run


# ----------------------------------------------------------------------------------------------------
# Small helper kernels (one thread per row)
# ----------------------------------------------------------------------------------------------------
_ROW_THREADS = 256


@functools.cache
def _merge_kernel(num_splits: int, topk: int, mode: str):
    """mode: "local_reduce" -> (max, sum, wsum) out; "finalize_local" -> lse/mean/entropy/logprobs out."""

    @flyc.kernel(known_block_size=[_ROW_THREADS, 1, 1])
    def merge_kernel(
        pmax: fx.Tensor,
        psum: fx.Tensor,
        pwsum: fx.Tensor,
        target: fx.Tensor,
        out0: fx.Tensor,
        out1: fx.Tensor,
        out2: fx.Tensor,
        out3: fx.Tensor,
        M: fx.Int32,
        row_stride: fx.Int32,
        split_stride: fx.Int32,
    ):
        Mv = _v(M)
        row = _bid() * _ci(_ROW_THREADS) + _tid()
        rc = _min(row, Mv - _ci(1))
        rs = _v(row_stride)
        ss = _v(split_stride)
        neg_inf = _cf(_NEG_INF)
        r_max = _rsrc(pmax)
        r_sum = _rsrc(psum)
        r_w = _rsrc(pwsum)
        base = rc * rs
        init = [_raw(neg_inf), _raw(_cf(0.0)), _raw(_cf(0.0))]
        for sp, st in range(0, num_splits, 1, init=init):
            m = _v(st[0])
            s = _v(st[1])
            w = _v(st[2])
            off = base + _v(arith.index_cast(T.i32, _raw(sp))) * ss
            pm = _v(_load(r_max, off, T.f32))
            ps = _v(_load(r_sum, off, T.f32))
            pw = _v(_load(r_w, off, T.f32))
            nm = _fmax(m, pm)
            nms = _sel(nm == neg_inf, _cf(0.0), nm)
            c1 = _exp2((m - nms) * _cf(LOG2E))
            c2 = _exp2((pm - nms) * _cf(LOG2E))
            res = yield [_raw(nm), _raw(s * c1 + ps * c2), _raw(w * c1 + pw * c2)]
        m = _v(res[0])
        s = _v(res[1])
        w = _v(res[2])
        nb = _i64(Mv) * _ci64(4)
        if const_expr(mode == "local_reduce"):
            _store(m, _rsrc(out0, None, nb), row)
            _store(s, _rsrc(out1, None, nb), row)
            _store(w, _rsrc(out2, None, nb), row)
        else:
            row_lse = m + _log2(s) * _cf(LN2)
            row_mean = w / s
            _store(row_lse, _rsrc(out2, None, nb), row)
            _store(row_mean, _rsrc(out3, None, nb), row)
            _store(row_lse - row_mean, _rsrc(out1, None, nb), row)
            tb = _i64(Mv) * _ci64(topk * 4)
            t_rsrc = _rsrc(target, None, tb)
            lp_rsrc = _rsrc(out0, None, tb)
            for q in range_constexpr(topk):
                tv = _v(_load(t_rsrc, rc * _ci(topk) + _ci(q), T.f32))
                _store(tv - row_lse, lp_rsrc, row * _ci(topk) + _ci(q))

    cache_tag = _cache_tag("merge", num_splits, topk, mode)

    @flyc.jit
    def launch(
        pmax: fx.Tensor,
        psum: fx.Tensor,
        pwsum: fx.Tensor,
        target: fx.Tensor,
        out0: fx.Tensor,
        out1: fx.Tensor,
        out2: fx.Tensor,
        out3: fx.Tensor,
        M: fx.Int32,
        row_stride: fx.Int32,
        split_stride: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008 (FlyDSL launcher idiom)
    ):
        _tag = cache_tag  # noqa: F841  (part of the FlyDSL disk-cache key)
        merge_kernel(pmax, psum, pwsum, target, out0, out1, out2, out3, M, row_stride, split_stride).launch(
            grid=((M + _ROW_THREADS - 1) // _ROW_THREADS, 1, 1), block=(_ROW_THREADS, 1, 1), stream=stream
        )

    return _Launcher(launch)


def linear_cross_entropy_fwd_local_reduce(num_splits: int):
    """Merge the vocabulary-split statistics produced on one rank.

    Returns ``kernel(partial_max, partial_sum, partial_weighted_sum, out_max, out_sum, out_weighted_sum)``
    with fp32 partials viewed as [M, num_splits] (any strides, e.g. a ``.T`` view of the [num_splits, M]
    buffers of the forward main loop) and [M] outputs.
    """
    return _LocalReduce(_merge_kernel(int(num_splits), 1, "local_reduce"), int(num_splits))


def _base(t):
    """Contiguous base tensor of a (possibly transposed) 2-D view, for raw-offset kernels."""
    if t.is_contiguous():
        return t
    if t.dim() == 2 and t.T.is_contiguous():
        return t.T
    return t.contiguous()


class _LocalReduce:
    def __init__(self, launcher, num_splits):
        self.launcher = launcher
        self.num_splits = num_splits

    def __call__(self, partial_max, partial_sum, partial_weighted_sum, out_max, out_sum, out_weighted_sum):
        m = int(partial_max.shape[0])
        assert partial_max.shape[1] == self.num_splits
        if not (partial_max.stride() == partial_sum.stride() == partial_weighted_sum.stride()):
            partial_max, partial_sum, partial_weighted_sum = (
                partial_max.contiguous(),
                partial_sum.contiguous(),
                partial_weighted_sum.contiguous(),
            )
        rs, ss = partial_max.stride()
        if not (partial_max.is_contiguous() or partial_max.T.is_contiguous()):
            partial_max, partial_sum, partial_weighted_sum = (
                partial_max.contiguous(),
                partial_sum.contiguous(),
                partial_weighted_sum.contiguous(),
            )
            rs, ss = partial_max.stride()
        self.launcher(
            _base(partial_max),
            _base(partial_sum),
            _base(partial_weighted_sum),
            out_max,
            out_max,
            out_sum,
            out_weighted_sum,
            out_max,
            m,
            rs,
            ss,
        )


def linear_cross_entropy_fwd_finalize_local(num_splits: int, topk: int):
    """Single-rank finalize: ``kernel(pmax, psum, pwsum, target, logprobs, entropy, lse, mean)`` with
    partials as [M, num_splits] views (any strides)."""
    launcher = _merge_kernel(int(num_splits), int(topk), "finalize_local")

    def kernel(partial_max, partial_sum, partial_weighted_sum, target, logprobs, entropy, lse, mean_logits):
        m = int(partial_max.shape[0])
        rs, ss = partial_max.stride()
        launcher(
            _base(partial_max),
            _base(partial_sum),
            _base(partial_weighted_sum),
            target,
            logprobs,
            entropy,
            lse,
            mean_logits,
            m,
            rs,
            ss,
        )

    return kernel


# ----------------------------------------------------------------------------------------------------
# Tensor-parallel pack / finalize
# ----------------------------------------------------------------------------------------------------
@functools.cache
def _tp_prepare_launcher(topk: int):
    @flyc.kernel(known_block_size=[_ROW_THREADS, 1, 1])
    def prepare_kernel(
        local_max: fx.Tensor,
        global_max: fx.Tensor,
        local_sum: fx.Tensor,
        local_wsum: fx.Tensor,
        target: fx.Tensor,
        reduced: fx.Tensor,
        M: fx.Int32,
    ):
        Mv = _v(M)
        row = _bid() * _ci(_ROW_THREADS) + _tid()
        rc = _min(row, Mv - _ci(1))
        nb = _i64(Mv) * _ci64(4)
        lm = _v(_load(_rsrc(local_max, None, nb), rc, T.f32))
        gm = _v(_load(_rsrc(global_max, None, nb), rc, T.f32))
        ls = _v(_load(_rsrc(local_sum, None, nb), rc, T.f32))
        lw = _v(_load(_rsrc(local_wsum, None, nb), rc, T.f32))
        gms = _sel(gm == _cf(_NEG_INF), _cf(0.0), gm)
        scale = _exp2((lm - gms) * _cf(LOG2E))
        r_rsrc = _rsrc(reduced, None, _i64(Mv) * _ci64((topk + 2) * 4))
        t_rsrc = _rsrc(target, None, _i64(Mv) * _ci64(topk * 4))
        rb = row * _ci(topk + 2)
        _store(ls * scale, r_rsrc, rb)
        _store(lw * scale, r_rsrc, rb + _ci(1))
        for q in range_constexpr(topk):
            _store(_v(_load(t_rsrc, rc * _ci(topk) + _ci(q), T.f32)), r_rsrc, rb + _ci(q + 2))

    cache_tag = _cache_tag("tp_prepare", topk)

    @flyc.jit
    def launch(
        local_max: fx.Tensor,
        global_max: fx.Tensor,
        local_sum: fx.Tensor,
        local_wsum: fx.Tensor,
        target: fx.Tensor,
        reduced: fx.Tensor,
        M: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008 (FlyDSL launcher idiom)
    ):
        _tag = cache_tag  # noqa: F841  (part of the FlyDSL disk-cache key)
        prepare_kernel(local_max, global_max, local_sum, local_wsum, target, reduced, M).launch(
            grid=((M + _ROW_THREADS - 1) // _ROW_THREADS, 1, 1), block=(_ROW_THREADS, 1, 1), stream=stream
        )

    return _Launcher(launch)


def linear_cross_entropy_fwd_prepare_reduce(topk: int):
    """``kernel(local_max, global_max, local_sum, local_wsum, target, reduced[M, topk + 2])``."""
    launcher = _tp_prepare_launcher(int(topk))

    def kernel(local_max, global_max, local_sum, local_wsum, target, reduced):
        launcher(local_max, global_max, local_sum, local_wsum, target, reduced, int(local_max.shape[0]))

    return kernel


@functools.cache
def _tp_finalize_launcher(topk: int):
    @flyc.kernel(known_block_size=[_ROW_THREADS, 1, 1])
    def finalize_kernel(
        global_max: fx.Tensor,
        reduced: fx.Tensor,
        logprobs: fx.Tensor,
        entropy: fx.Tensor,
        lse: fx.Tensor,
        mean_logits: fx.Tensor,
        M: fx.Int32,
    ):
        Mv = _v(M)
        row = _bid() * _ci(_ROW_THREADS) + _tid()
        rc = _min(row, Mv - _ci(1))
        nb = _i64(Mv) * _ci64(4)
        gm = _v(_load(_rsrc(global_max, None, nb), rc, T.f32))
        r_rsrc = _rsrc(reduced, None, _i64(Mv) * _ci64((topk + 2) * 4))
        rb = rc * _ci(topk + 2)
        s = _v(_load(r_rsrc, rb, T.f32))
        w = _v(_load(r_rsrc, rb + _ci(1), T.f32))
        row_lse = gm + _log2(s) * _cf(LN2)
        row_mean = w / s
        _store(row_lse, _rsrc(lse, None, nb), row)
        _store(row_mean, _rsrc(mean_logits, None, nb), row)
        _store(row_lse - row_mean, _rsrc(entropy, None, nb), row)
        lp_rsrc = _rsrc(logprobs, None, _i64(Mv) * _ci64(topk * 4))
        for q in range_constexpr(topk):
            _store(_v(_load(r_rsrc, rb + _ci(q + 2), T.f32)) - row_lse, lp_rsrc, row * _ci(topk) + _ci(q))

    cache_tag = _cache_tag("tp_finalize", topk)

    @flyc.jit
    def launch(
        global_max: fx.Tensor,
        reduced: fx.Tensor,
        logprobs: fx.Tensor,
        entropy: fx.Tensor,
        lse: fx.Tensor,
        mean_logits: fx.Tensor,
        M: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008 (FlyDSL launcher idiom)
    ):
        _tag = cache_tag  # noqa: F841  (part of the FlyDSL disk-cache key)
        finalize_kernel(global_max, reduced, logprobs, entropy, lse, mean_logits, M).launch(
            grid=((M + _ROW_THREADS - 1) // _ROW_THREADS, 1, 1), block=(_ROW_THREADS, 1, 1), stream=stream
        )

    return _Launcher(launch)


def linear_cross_entropy_fwd_finalize(topk: int):
    """``kernel(global_max, reduced, logprobs, entropy, lse, mean_logits)`` from TP-reduced statistics."""
    launcher = _tp_finalize_launcher(int(topk))

    def kernel(global_max, reduced, logprobs, entropy, lse, mean_logits):
        launcher(global_max, reduced, logprobs, entropy, lse, mean_logits, int(global_max.shape[0]))

    return kernel


# ----------------------------------------------------------------------------------------------------
# Backward helpers
# ----------------------------------------------------------------------------------------------------
@functools.cache
def _label_scatter_launcher(topk: int, num_ptrs: int, dtype: str):
    @flyc.kernel(known_block_size=[_ROW_THREADS, 1, 1])
    def scatter_kernel(
        sorted_labels: fx.Tensor,
        sorted_grads: fx.Tensor,
        chunk_ptr: fx.Tensor,
        dlogits: fx.Tensor,
        M: fx.Int32,
        chunk_idx: fx.Int32,
        vocab_offset: fx.Int32,
        chunk_cols: fx.Int32,
    ):
        et = T.bf16 if dtype == "bf16" else T.f16
        Mv = _v(M)
        row = _bid() * _ci(_ROW_THREADS) + _tid()
        ok = row < Mv
        rc = _min(row, Mv - _ci(1))
        p_rsrc = _rsrc(chunk_ptr)
        pb = rc * _ci(num_ptrs) + _v(chunk_idx)
        beg = _v(_load(p_rsrc, pb, T.i32))
        end = _sel(ok, _v(_load(p_rsrc, pb + _ci(1), T.i32)), beg)
        l_rsrc = _rsrc(sorted_labels)
        g_rsrc = _rsrc(sorted_grads)
        ld = _v(chunk_cols)
        d_rsrc = _rsrc(dlogits, _i64(rc) * _i64(ld) * _ci64(2), _i64(ld) * _ci64(2))
        lb = rc * _ci(topk)
        for pos in range(_raw(beg), _raw(end), 1):
            p_i = _v(arith.index_cast(T.i32, _raw(pos)))
            col = _v(_load(l_rsrc, lb + p_i, T.i32)) - _v(vocab_offset)
            gv = _v(_load(g_rsrc, lb + p_i, T.f32))
            old = _v(arith.extf(T.f32, _raw(_load(d_rsrc, col, et))))
            _store(_v(arith.truncf(et, _raw(old + gv))), d_rsrc, col)

    cache_tag = _cache_tag("scatter", topk, num_ptrs, dtype)

    @flyc.jit
    def launch(
        sorted_labels: fx.Tensor,
        sorted_grads: fx.Tensor,
        chunk_ptr: fx.Tensor,
        dlogits: fx.Tensor,
        M: fx.Int32,
        chunk_idx: fx.Int32,
        vocab_offset: fx.Int32,
        chunk_cols: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008 (FlyDSL launcher idiom)
    ):
        _tag = cache_tag  # noqa: F841  (part of the FlyDSL disk-cache key)
        scatter_kernel(sorted_labels, sorted_grads, chunk_ptr, dlogits, M, chunk_idx, vocab_offset, chunk_cols).launch(
            grid=((M + _ROW_THREADS - 1) // _ROW_THREADS, 1, 1), block=(_ROW_THREADS, 1, 1), stream=stream
        )

    return _Launcher(launch)


def linear_cross_entropy_bwd_label_scatter(topk: int, num_ptrs: int, dtype: str = "bf16"):
    """Add the one-hot label term into a dlogits chunk.

    ``kernel(sorted_labels_i32 [M, topk] local ids, sorted_grads [M, topk] fp32 (already multiplied by the
    dlogit scale), chunk_ptr [M, num_ptrs] i32, chunk_idx, vocab_offset, dlogits [M, chunk_cols])``.  One
    thread per row walks its labels inside the chunk serially, so duplicate labels accumulate without
    atomics.
    """
    launcher = _label_scatter_launcher(int(topk), int(num_ptrs), dtype)

    def kernel(sorted_labels, sorted_grads, chunk_ptr, chunk_idx, vocab_offset, dlogits):
        launcher(
            sorted_labels,
            sorted_grads,
            chunk_ptr,
            dlogits,
            int(dlogits.shape[0]),
            int(chunk_idx),
            int(vocab_offset),
            int(dlogits.shape[1]),
        )

    return kernel


_TC_TILE = 64


@functools.cache
def _transpose_cast_launcher(dtype: str):
    PITCH = _TC_TILE + 1
    allocator = SmemAllocator(None, arch=gcn_arch() or "gfx950", global_sym_name="lce_tc_smem")
    allocator.ptr = _TC_TILE * PITCH * 4

    @flyc.kernel(known_block_size=[256, 1, 1])
    def tc_kernel(src: fx.Tensor, dst: fx.Tensor, R: fx.Int32, C: fx.Int32):
        # src [R, C] fp32 row-major -> dst [C, R] (dtype) row-major.
        et = T.bf16 if dtype == "bf16" else T.f16
        Rv = _v(R)
        Cv = _v(C)
        nct = (Cv + _ci(_TC_TILE - 1)) >> 6
        bid = _bid()
        rt = _divu(bid, nct)
        ct = bid - rt * nct
        r0 = rt * _ci(_TC_TILE)
        c0 = ct * _ci(_TC_TILE)
        tid = _tid()
        tc = tid & _ci(63)
        tr = tid >> 6
        smem = allocator.get_base()
        tile = SmemPtr(smem, 0, T.f32, shape=(_TC_TILE * PITCH,)).get()
        s_rsrc = _rsrc(src, _i64(r0) * _i64(Cv) * _ci64(4), _i64(_min(Rv - r0, _ci(_TC_TILE))) * _i64(Cv) * _ci64(4))
        cc = _min(c0 + tc, Cv - _ci(1))
        for i in range_constexpr(_TC_TILE // 4):
            r = tr + _ci(i * 4)
            val = _v(_load(s_rsrc, r * Cv + cc, T.f32))
            _lds_store(val, tile, r * _ci(PITCH) + tc)
        gpu.barrier()
        d_rsrc = _rsrc(dst, _i64(c0) * _i64(Rv) * _ci64(2), _i64(_min(Cv - c0, _ci(_TC_TILE))) * _i64(Rv) * _ci64(2))
        ok = (r0 + tc) < Rv
        for i in range_constexpr(_TC_TILE // 4):
            c = tr + _ci(i * 4)
            val = _lds_load(tile, tc * _ci(PITCH) + c)
            _store(_v(arith.truncf(et, _raw(val))), d_rsrc, c * Rv + r0 + tc, mask=ok)

    cache_tag = _cache_tag("transpose_cast", dtype)

    @flyc.jit
    def launch(src: fx.Tensor, dst: fx.Tensor, R: fx.Int32, C: fx.Int32, stream: fx.Stream = fx.Stream(None)):  # noqa: B008 (FlyDSL launcher idiom)
        _tag = cache_tag  # noqa: F841  (part of the FlyDSL disk-cache key)
        allocator.finalized = False
        ctx = CompilationContext.get_current()
        with ir.InsertionPoint(ctx.gpu_module_body):
            allocator.finalize()
        tc_kernel(src, dst, R, C).launch(
            grid=(((R + _TC_TILE - 1) // _TC_TILE) * ((C + _TC_TILE - 1) // _TC_TILE), 1, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    return _Launcher(launch)


def transpose_cast(src: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Return ``src.T.to(dtype)`` (contiguous) for a contiguous 2-D fp32 ``src``."""
    assert src.is_contiguous() and src.dtype == torch.float32 and src.dim() == 2
    rows, cols = src.shape
    out = torch.empty((cols, rows), dtype=dtype, device=src.device)
    _transpose_cast_launcher("bf16" if dtype == torch.bfloat16 else "f16")(src, out, rows, cols)
    return out
