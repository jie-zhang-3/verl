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
import functools

import tilelang
import tilelang.language as T


def _on_rocm() -> bool:
    try:
        import torch

        return torch.version.hip is not None
    except Exception:  # pragma: no cover - torch is always present in practice
        return False


# The "sm90" kernels are also the path taken on AMD CDNA3 (gfx942 reports capability (9, 4)).
# On ROCm, 16 waves per 128x128 tile (1024 threads), K-packed MFMA operands (k_pack=2) and a
# wider rasterization panel roughly double the GEMM throughput of these kernels. CUDA keeps the
# original Hopper configuration.
_ROCM = _on_rocm()
_SM90_NUM_THREADS = 1024 if _ROCM else 256
_SM90_K_PACK = 2 if _ROCM else 1
_SM90_SWIZZLE_PANEL = 16 if _ROCM else 8
# Forward mainloop (one 128-wide vocab tile per CTA, ~1000 vocab tiles): 8 waves per tile and a
# 24-row rasterization panel measured best on MI300A (gfx942, 228 CUs).
_SM90_FWD_NUM_THREADS = 512 if _ROCM else 256
_SM90_FWD_SWIZZLE_PANEL = 24 if _ROCM else 8
_SM90_FWD_NUM_STAGES = 3


@functools.lru_cache(maxsize=None)
def _rocm_gcn_arch() -> str:
    if not _ROCM:
        return ""
    try:
        import torch

        return torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
    except Exception:  # pragma: no cover - no visible device
        return ""


def _sm90_fwd_defaults() -> tuple:
    """(num_stages, swizzle_panel) for the sm90 forward mainloop, resolved lazily per arch.

    gfx950 (MI350X: 256 CUs, 8 XCDs, 160 KB LDS): the 128x128x64 forward GEMM is LDS-bandwidth
    bound inside a CTA, so throughput comes from CTA-level latency hiding. A single-buffered K
    loop (32 KB LDS, 77 VGPRs) fits 3 CTAs (24 waves) per CU, while the 3-stage pipeline (96 KB
    LDS) fits only one. Measured mainloop at M=65536, V=129280, H=5120: 247 ms (3 stages, panel
    24) -> ~126 ms (1 stage, panel 64). The 64-tile panel is a multiple of the 8 XCDs.
    """
    if _rocm_gcn_arch() == "gfx950":
        return 1, 64
    return _SM90_FWD_NUM_STAGES, _SM90_FWD_SWIZZLE_PANEL


_SM90_FWD_ROCM_PREFETCH_BLOCK_K = 64
_SM90_FWD_ROCM_PREFETCH_BLOCK_N = 256


def sm90_fwd_rocm_prefetch_vocab_tile(hidden_size: int) -> int:
    """Vocab tile of ``linear_cross_entropy_fwd_mainloop_sm90_rocm_prefetch`` if it applies, else 0.

    Used by the wrapper to size the forward partials (one per vocab tile). Only gfx950 takes the
    register-prefetch forward; other GPUs keep ``linear_cross_entropy_fwd_mainloop_sm90``.
    """
    if _rocm_gcn_arch() == "gfx950" and hidden_size % _SM90_FWD_ROCM_PREFETCH_BLOCK_K == 0:
        return _SM90_FWD_ROCM_PREFETCH_BLOCK_N
    return 0


# gfx950 dlogits recompute (``linear_cross_entropy_bwd_dlogits_sm90_rocm_prefetch``): 256x256x64 tile,
# hand-written HIP K loop (``geak_dl_kloop``: LDS DMA double buffer, v_mfma_f32_32x32x16_bf16) on
# 8 waves in a 2x4 grid (128x64 per wave, 237 VGPRs incl. AGPRs, no scratch), a branch-free
# epilogue (exp2, per-row folded constants, native bf16 conversion) stored straight from the
# accumulator fragment, and column-major rasterization in panels of 16 row tiles. Measured per
# 7168-wide chunk at M=65536, H=5120 on MI350X: 5.17 ms (~930 TF/s) vs 5.93 ms (~810 TF/s) for the
# T.gemm (16x16x32 MFMA) K loop below. The 32x32 K loop alone is 5.66 ms with the old epilogue
# (expf + branchy label compare + software bf16 rounding cost ~0.4 ms). Per-wave 64x128 (5.20 ms),
# 16 waves of 64x64 (5.42 ms), BLOCK_K=32 (2 CTAs/CU do not fit the VGPRs: 6.5-6.8 ms), panels
# 8/12/20/24/32/64 and row order (5.25-5.65 ms) were slower.
_SM90_BWD_ROCM_PREFETCH_KWARGS = {
    "BLOCK_M": 256,
    "BLOCK_N": 256,
    "BLOCK_K": 64,
    "num_threads": 512,
    "gemm_policy": "Square",
    "lds_epilogue": False,
    "swizzle_panel": 16,
    "swizzle_order": "column",
    "hip_kloop": True,
    "kloop_waves_n": 4,
    "fast_epilogue": True,
}
# Softcap (tanh epilogue) keeps the T.gemm K loop at 16 waves of 64x64, whose epilogue hides the
# tanh better (6.17 ms vs 6.26-6.45 ms with the HIP K loop).
_SM90_BWD_ROCM_PREFETCH_SOFTCAP_KWARGS = {
    "num_threads": 1024,
    "swizzle_panel": 32,
    "hip_kloop": False,
    "fast_epilogue": False,
}


def sm90_bwd_rocm_prefetch_kwargs(hidden_size: int):
    """Launch kwargs of ``linear_cross_entropy_bwd_dlogits_sm90_rocm_prefetch`` if it applies, else None.

    Only gfx950 takes the register-prefetch dlogits kernel (dense epilogue only); other GPUs keep
    ``linear_cross_entropy_bwd_dlogits_sm90``.
    """
    if _rocm_gcn_arch() == "gfx950" and hidden_size % _SM90_BWD_ROCM_PREFETCH_KWARGS["BLOCK_K"] == 0:
        return dict(_SM90_BWD_ROCM_PREFETCH_KWARGS)
    return None


def _sm90_dlogits_swizzle_panel(num_vocab_tiles: int) -> int:
    """Rasterization panel (in vocab tiles) for the dlogits kernel.

    gfx942 dispatches consecutive workgroups round-robin over its XCDs (6 on MI300A, 8 on
    MI300X), each with a private L2. A panel that is a multiple of the XCD count pins every XCD
    to a fixed subset of the chunk's vocab tiles, so each XCD's L2 only streams 1/#XCD of the
    weight chunk. Measured on MI300A (M=65536, H=5120): chunk 6144 (48 tiles) 13.7 -> 12.5 ms
    with panel 48; chunk 4096 (32 tiles) 9.05 -> 8.73 ms with panel 24.
    """
    if not _ROCM:
        return _SM90_SWIZZLE_PANEL
    if num_vocab_tiles % 24 == 0 and num_vocab_tiles <= 48:
        return num_vocab_tiles
    if 36 <= num_vocab_tiles < 48:
        # e.g. chunk 5760 (45 tiles): panel 42 measured 11.9-12.0 ms vs 12.2-12.3 ms with 24;
        # panels that are not a multiple of 6 (40, 44, 45) are 10% slower.
        return num_vocab_tiles // 6 * 6
    return 24


@tilelang.jit
def linear_cross_entropy_fwd_target_logits(
    N: int,
    K: int,
    topk: int,
    dtype=T.bfloat16,
    num_threads=128,
    HAS_BIAS: bool = False,
    HAS_SOFTCAP: bool = False,
):
    """Compute selected logits without carrying labels through every vocab tile."""
    M = T.dynamic("M")
    bias_size = N if HAS_BIAS else 1

    @T.prim_func
    def linear_cross_entropy_fwd_target_logits_kernel(
        hidden: T.Tensor([M, K], dtype),
        weight: T.Tensor([N, K], dtype),
        labels: T.Tensor([M, topk], T.int64),
        bias: T.Tensor([bias_size], T.float32),
        inv_temperature: T.float32,
        inv_softcap: T.float32,
        softcap: T.float32,
        vocab_start: T.int32,
        target_logits: T.Tensor([M, topk], T.float32),
    ):
        with T.Kernel(M, topk, threads=num_threads) as (row, label_idx):
            partial = T.alloc_fragment([num_threads], T.float32)
            result = T.alloc_fragment([1], T.float32)
            local_label = T.alloc_var(
                T.int64,
                init=labels[row, label_idx] - vocab_start,
            )
            T.clear(partial)
            for k_block in T.Serial(T.ceildiv(K, num_threads)):
                for lane in T.Parallel(num_threads):
                    k = k_block * num_threads + lane
                    if (local_label >= 0) & (local_label < N) & (k < K):
                        partial[lane] += T.cast(hidden[row, k], T.float32) * T.cast(weight[local_label, k], T.float32)
            T.reduce_sum(partial, result)
            if T.get_thread_binding() == 0:
                if (local_label >= 0) & (local_label < N):
                    raw_logit = result[0] + bias[local_label] if HAS_BIAS else result[0]
                    if HAS_SOFTCAP:
                        target_logits[row, label_idx] = T.tanh(raw_logit * inv_softcap) * (softcap * inv_temperature)
                    else:
                        target_logits[row, label_idx] = raw_logit * inv_temperature
                else:
                    target_logits[row, label_idx] = 0.0

    return linear_cross_entropy_fwd_target_logits_kernel


@tilelang.jit
def linear_cross_entropy_fwd_target_logits_wave(
    N: int,
    K: int,
    topk: int,
    dtype=T.bfloat16,
    num_threads=256,
    VEC=8,
    LPW=2,
    PERSISTENT_CTAS=0,
    HAS_BIAS: bool = False,
    HAS_SOFTCAP: bool = False,
):
    """Batched selected-logit gather-dot (requires ``K % VEC == 0``).

    One CTA per hidden row. The hidden row is loaded once into registers (each lane owns the
    same strided ``VEC``-wide K chunks for every label), and each 64-lane wavefront computes
    ``LPW`` label dots per iteration (interleaved 16-byte weight loads for memory-level
    parallelism) followed by wave-wide shuffle reductions, instead of one 128-thread CTA per
    (row, label). Accumulation is fp32. The kernel is bound by the random weight-row gather
    (~86 GB at M=65536, topk=129, H=5120): 49 ms -> ~13.7 ms on MI350X.
    """
    M = T.dynamic("M")
    bias_size = N if HAS_BIAS else 1
    WAVE = 64
    num_waves = num_threads // WAVE
    CHUNK = WAVE * VEC
    num_chunks = (K + CHUNK - 1) // CHUNK
    label_iters = (topk + num_waves * LPW - 1) // (num_waves * LPW)
    k_exact = K % CHUNK == 0

    @T.prim_func
    def linear_cross_entropy_fwd_target_logits_wave_kernel(
        hidden: T.Tensor([M, K], dtype),
        weight: T.Tensor([N, K], dtype),
        labels: T.Tensor([M, topk], T.int64),
        bias: T.Tensor([bias_size], T.float32),
        inv_temperature: T.float32,
        inv_softcap: T.float32,
        softcap: T.float32,
        vocab_start: T.int32,
        target_logits: T.Tensor([M, topk], T.float32),
    ):
        with T.Kernel(PERSISTENT_CTAS if PERSISTENT_CTAS > 0 else M, threads=num_threads) as bx:
            tx = T.get_thread_binding()
            lane = tx % WAVE
            wid = tx // WAVE
            h_loc = T.alloc_local([num_chunks * VEC], dtype)
            lab = T.alloc_local([LPW], T.int64)
            accs = T.alloc_local([LPW], T.float32)
            wl = T.alloc_local([LPW, VEC], dtype)
            for row_iter in T.serial(T.ceildiv(M, PERSISTENT_CTAS) if PERSISTENT_CTAS > 0 else 1):
                row = row_iter * PERSISTENT_CTAS + bx if PERSISTENT_CTAS > 0 else bx
                if row < M:
                    for c in T.unroll(num_chunks):
                        k0 = (c * WAVE + lane) * VEC
                        if k_exact or k0 < K:
                            for v in T.vectorized(VEC):
                                h_loc[c * VEC + v] = hidden[row, k0 + v]
                        else:
                            for v in T.vectorized(VEC):
                                h_loc[c * VEC + v] = T.cast(0.0, dtype)
                    for it in T.serial(label_iters):
                        for u in T.unroll(LPW):
                            idx = (it * LPW + u) * num_waves + wid
                            ll = T.if_then_else(idx < topk, labels[row, T.min(idx, topk - 1)] - vocab_start, T.int64(-1))
                            lab[u] = T.if_then_else((ll >= 0) & (ll < N), ll, T.int64(0))
                            accs[u] = 0.0
                        for c in T.unroll(num_chunks):
                            k0 = (c * WAVE + lane) * VEC
                            if k_exact or k0 < K:
                                for u in T.unroll(LPW):
                                    for v in T.vectorized(VEC):
                                        wl[u, v] = weight[lab[u], k0 + v]
                                for u in T.unroll(LPW):
                                    for v in T.unroll(VEC):
                                        accs[u] += T.cast(h_loc[c * VEC + v], T.float32) * T.cast(wl[u, v], T.float32)
                        for u in T.unroll(LPW):
                            accs[u] += T.shfl_xor(accs[u], 32, 64)
                            accs[u] += T.shfl_xor(accs[u], 16, 64)
                            accs[u] += T.shfl_xor(accs[u], 8, 64)
                            accs[u] += T.shfl_xor(accs[u], 4, 64)
                            accs[u] += T.shfl_xor(accs[u], 2, 64)
                            accs[u] += T.shfl_xor(accs[u], 1, 64)
                            idx = (it * LPW + u) * num_waves + wid
                            if (lane == 0) & (idx < topk):
                                local_label = labels[row, idx] - vocab_start
                                if (local_label >= 0) & (local_label < N):
                                    raw_logit = accs[u] + bias[lab[u]] if HAS_BIAS else accs[u]
                                    if HAS_SOFTCAP:
                                        target_logits[row, idx] = T.tanh(raw_logit * inv_softcap) * (softcap * inv_temperature)
                                    else:
                                        target_logits[row, idx] = raw_logit * inv_temperature
                                else:
                                    target_logits[row, idx] = 0.0

    return linear_cross_entropy_fwd_target_logits_wave_kernel


@tilelang.jit
def linear_cross_entropy_fwd_mainloop_sm100(
    N: int,
    K: int,
    dtype=T.bfloat16,
    BLOCK_M=128,
    BLOCK_N=256,
    BLOCK_K=64,
    VOCAB_PER_CTA=512,
    num_threads=256,
    num_stages=5,
    HAS_BIAS: bool = False,
    HAS_SOFTCAP: bool = False,
):
    """Blackwell SM100 2-CTA warp-specialized TMA + tcgen05 forward mainloop."""
    assert VOCAB_PER_CTA % BLOCK_N == 0
    M = T.dynamic("M")
    num_splits = (N + VOCAB_PER_CTA - 1) // VOCAB_PER_CTA
    num_vocab_tiles = VOCAB_PER_CTA // BLOCK_N
    k_iters = (K + BLOCK_K - 1) // BLOCK_K
    bias_size = N if HAS_BIAS else 1

    @T.prim_func
    def linear_cross_entropy_fwd_mainloop_sm100_kernel(
        hidden: T.Tensor([M, K], dtype),
        weight: T.Tensor([N, K], dtype),
        bias: T.Tensor([bias_size], T.float32),
        inv_temperature: T.float32,
        inv_softcap: T.float32,
        softcap: T.float32,
        partial_max: T.Tensor([M, num_splits], T.float32),
        partial_sum: T.Tensor([M, num_splits], T.float32),
        partial_weighted_sum: T.Tensor([M, num_splits], T.float32),
    ):
        with T.ClusterKernel(
            T.ceildiv(M, BLOCK_M * 2) * 2,
            num_splits,
            threads=num_threads,
            cluster_dims=2,
        ) as (bx, by):
            hidden_shared = T.alloc_shared([num_stages, BLOCK_M, BLOCK_K], dtype)
            weight_shared = T.alloc_shared([num_stages, BLOCK_N // 2, BLOCK_K], dtype)
            logits_tmem = T.alloc_tmem([BLOCK_M, BLOCK_N], T.float32)
            buf = T.alloc_fragment([BLOCK_M, BLOCK_N], T.float32)
            if HAS_BIAS:
                bias_shared = T.alloc_shared([BLOCK_N], T.float32)

            local_max = T.alloc_fragment([BLOCK_M], T.float32)
            tile_max = T.alloc_fragment([BLOCK_M], T.float32)
            new_max = T.alloc_fragment([BLOCK_M], T.float32)
            local_sum = T.alloc_fragment([BLOCK_M], T.float32)
            tile_sum = T.alloc_fragment([BLOCK_M], T.float32)
            local_weighted_sum = T.alloc_fragment([BLOCK_M], T.float32)
            tile_weighted_sum = T.alloc_fragment([BLOCK_M], T.float32)

            loaded = T.alloc_cluster_barrier([32 * 2] * num_stages)
            consumed = T.alloc_cluster_barrier([1] * num_stages)
            tmem_full = T.alloc_barrier([1])
            if num_vocab_tiles > 1:
                tmem_empty = T.alloc_cluster_barrier([num_threads * 2])

            tx = T.get_thread_binding()
            cta_id = T.block_rank_in_cluster()
            T.assume(cta_id < 2)
            T.use_swizzle(16)

            T.fill(local_max, -T.infinity(T.float32))
            T.clear(local_sum)
            T.clear(local_weighted_sum)

            for vocab_tile in T.Serial(num_vocab_tiles):
                vocab_offset = by * VOCAB_PER_CTA + vocab_tile * BLOCK_N
                weight_cta_offset = vocab_offset + cta_id * (BLOCK_N // 2)

                if tx < 32:
                    for k_tile in T.Serial(k_iters):
                        step = vocab_tile * k_iters + k_tile
                        stage = step % num_stages
                        parity = (step // num_stages) & 1
                        T.mbarrier_wait_parity(consumed[stage], parity ^ 1)
                        T.tma_copy(
                            hidden[
                                bx * BLOCK_M : (bx + 1) * BLOCK_M,
                                k_tile * BLOCK_K : (k_tile + 1) * BLOCK_K,
                            ],
                            hidden_shared[stage, :, :],
                            barrier=loaded[stage],
                        )
                        T.tma_copy(
                            weight[
                                weight_cta_offset : weight_cta_offset + (BLOCK_N // 2),
                                k_tile * BLOCK_K : (k_tile + 1) * BLOCK_K,
                            ],
                            weight_shared[stage, :, :],
                            barrier=loaded[stage],
                        )
                        T.mbarrier_arrive(loaded[stage], 0)
                elif cta_id == 0 and tx < 64:
                    if num_vocab_tiles > 1 and vocab_tile > 0:
                        T.mbarrier_wait_parity(tmem_empty, (vocab_tile - 1) & 1)
                    for k_tile in T.Serial(k_iters):
                        step = vocab_tile * k_iters + k_tile
                        stage = step % num_stages
                        parity = (step // num_stages) & 1
                        T.mbarrier_wait_parity(loaded[stage], parity)
                        T.tcgen05_gemm(
                            hidden_shared[stage, :, :],
                            weight_shared[stage, :, :],
                            logits_tmem,
                            transpose_B=True,
                            mbar=consumed[stage],
                            clear_accum=k_tile == 0,
                            use_2cta=True,
                        )
                    T.tcgen05_mma_arrive(tmem_full, arrive_2cta=True)

                T.mbarrier_wait_parity(tmem_full, vocab_tile & 1)

                if HAS_BIAS:
                    for j in T.Parallel(BLOCK_N):
                        bias_shared[j] = T.if_then_else(vocab_offset + j < N, bias[vocab_offset + j], 0.0)

                T.copy(logits_tmem, buf)
                for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                    raw_logit = buf[i, j] + bias_shared[j] if HAS_BIAS else buf[i, j]
                    scaled = (
                        T.tanh(raw_logit * inv_softcap) * (softcap * inv_temperature)
                        if HAS_SOFTCAP
                        else raw_logit * inv_temperature
                    )
                    buf[i, j] = T.if_then_else(
                        (bx * BLOCK_M + i < M) & (vocab_offset + j < N),
                        scaled,
                        -T.infinity(T.float32),
                    )
                T.reduce_max(buf, tile_max, dim=-1)
                for i in T.Parallel(BLOCK_M):
                    new_max[i] = T.max(local_max[i], tile_max[i])
                for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                    buf[i, j] = T.if_then_else(
                        (bx * BLOCK_M + i < M) & (vocab_offset + j < N),
                        T.exp(buf[i, j] - new_max[i]),
                        0.0,
                    )
                T.reduce_sum(buf, tile_sum, dim=-1)

                T.copy(logits_tmem, buf)
                if num_vocab_tiles > 1 and vocab_tile + 1 < num_vocab_tiles:
                    T.mbarrier_arrive(tmem_empty, 0)
                for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                    is_valid = (bx * BLOCK_M + i < M) & (vocab_offset + j < N)
                    raw_logit = buf[i, j] + bias_shared[j] if HAS_BIAS else buf[i, j]
                    scaled = (
                        T.tanh(raw_logit * inv_softcap) * (softcap * inv_temperature)
                        if HAS_SOFTCAP
                        else raw_logit * inv_temperature
                    )
                    buf[i, j] = T.if_then_else(
                        is_valid,
                        scaled * T.exp(scaled - new_max[i]),
                        0.0,
                    )
                T.reduce_sum(buf, tile_weighted_sum, dim=-1)

                for i in T.Parallel(BLOCK_M):
                    rescale = T.exp(local_max[i] - new_max[i])
                    local_sum[i] = local_sum[i] * rescale + tile_sum[i]
                    local_weighted_sum[i] = local_weighted_sum[i] * rescale + tile_weighted_sum[i]
                    local_max[i] = new_max[i]

            for i in T.Parallel(BLOCK_M):
                if bx * BLOCK_M + i < M:
                    partial_max[bx * BLOCK_M + i, by] = local_max[i]
                    partial_sum[bx * BLOCK_M + i, by] = local_sum[i]
                    partial_weighted_sum[bx * BLOCK_M + i, by] = local_weighted_sum[i]

    return linear_cross_entropy_fwd_mainloop_sm100_kernel


@tilelang.jit
def linear_cross_entropy_fwd_mainloop_sm90(
    N: int,
    K: int,
    dtype=T.bfloat16,
    BLOCK_M=128,
    BLOCK_N=128,
    BLOCK_K=64,
    VOCAB_PER_CTA=128,
    num_threads=_SM90_FWD_NUM_THREADS,
    num_stages=None,
    HAS_BIAS: bool = False,
    HAS_SOFTCAP: bool = False,
    swizzle_panel=None,
    k_pack=_SM90_K_PACK,
):
    """Hopper SM90 warp-specialized TMA + WGMMA forward mainloop (single vocab tile per CTA)."""
    assert VOCAB_PER_CTA == BLOCK_N
    default_stages, default_panel = _sm90_fwd_defaults()
    num_stages = default_stages if num_stages is None else num_stages
    swizzle_panel = default_panel if swizzle_panel is None else swizzle_panel
    M = T.dynamic("M")
    num_splits = (N + BLOCK_N - 1) // BLOCK_N
    bias_size = N if HAS_BIAS else 1

    @T.prim_func
    def linear_cross_entropy_fwd_mainloop_sm90_kernel(
        hidden: T.Tensor([M, K], dtype),
        weight: T.Tensor([N, K], dtype),
        bias: T.Tensor([bias_size], T.float32),
        inv_temperature: T.float32,
        inv_softcap: T.float32,
        softcap: T.float32,
        partial_max: T.Tensor([M, num_splits], T.float32),
        partial_sum: T.Tensor([M, num_splits], T.float32),
        partial_weighted_sum: T.Tensor([M, num_splits], T.float32),
    ):
        with T.Kernel(T.ceildiv(M, BLOCK_M), num_splits, threads=num_threads) as (bx, by):
            hidden_shared = T.alloc_shared([BLOCK_M, BLOCK_K], dtype)
            weight_shared = T.alloc_shared([BLOCK_N, BLOCK_K], dtype)
            logits = T.alloc_fragment([BLOCK_M, BLOCK_N], T.float32)
            probs = T.alloc_fragment([BLOCK_M, BLOCK_N], T.float32)
            if HAS_BIAS:
                bias_shared = T.alloc_shared([BLOCK_N], T.float32)

            tile_max = T.alloc_fragment([BLOCK_M], T.float32)
            tile_sum = T.alloc_fragment([BLOCK_M], T.float32)
            tile_weighted_sum = T.alloc_fragment([BLOCK_M], T.float32)

            T.use_swizzle(swizzle_panel)
            vocab_offset = by * BLOCK_N
            T.clear(logits)

            for k_tile in T.Pipelined(T.ceildiv(K, BLOCK_K), num_stages=num_stages):
                T.copy(hidden[bx * BLOCK_M, k_tile * BLOCK_K], hidden_shared)
                T.copy(weight[vocab_offset, k_tile * BLOCK_K], weight_shared)
                T.gemm(hidden_shared, weight_shared, logits, transpose_B=True, k_pack=k_pack)

            if HAS_BIAS:
                for j in T.Parallel(BLOCK_N):
                    bias_shared[j] = T.if_then_else(vocab_offset + j < N, bias[vocab_offset + j], 0.0)

            for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                raw_logit = logits[i, j] + bias_shared[j] if HAS_BIAS else logits[i, j]
                scaled = (
                    T.tanh(raw_logit * inv_softcap) * (softcap * inv_temperature)
                    if HAS_SOFTCAP
                    else raw_logit * inv_temperature
                )
                logits[i, j] = T.if_then_else(
                    (bx * BLOCK_M + i < M) & (vocab_offset + j < N),
                    scaled,
                    -T.infinity(T.float32),
                )

            T.reduce_max(logits, tile_max, dim=-1)

            for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                is_valid = (bx * BLOCK_M + i < M) & (vocab_offset + j < N)
                probs[i, j] = T.if_then_else(
                    is_valid,
                    T.exp(logits[i, j] - tile_max[i]),
                    0.0,
                )
                logits[i, j] = T.if_then_else(
                    is_valid,
                    logits[i, j] * probs[i, j],
                    0.0,
                )

            T.reduce_sum(probs, tile_sum, dim=-1)
            T.reduce_sum(logits, tile_weighted_sum, dim=-1)
            for i in T.Parallel(BLOCK_M):
                if bx * BLOCK_M + i < M:
                    partial_max[bx * BLOCK_M + i, by] = tile_max[i]
                    partial_sum[bx * BLOCK_M + i, by] = tile_sum[i]
                    partial_weighted_sum[bx * BLOCK_M + i, by] = tile_weighted_sum[i]

    return linear_cross_entropy_fwd_mainloop_sm90_kernel


# TileLang emits 16-byte register<->memory copies as ``*(uint4*)dst = *(uint4*)src``. HIP's uint4
# is a struct, so clang lowers the copy to a memcpy, and a register staging buffer that lives
# across K iterations is then never promoted out of scratch memory (80 B/lane of scratch traffic
# in the forward mainloop). Inside the kernel that uses a register prefetch, uint4 is remapped to a
# native clang vector type, which SROA keeps in VGPRs. The kernel must not use make_uint4.
_ROCM_VECTOR_COPY_PRELUDE = """
#include <hip/hip_runtime.h>
#include <tl_templates/hip/common.h>
#include <tl_templates/hip/gemm.h>
#include <tl_templates/hip/copy.h>
#include <tl_templates/hip/reduce.h>
#include <tl_templates/hip/ldsm.h>
#include <tl_templates/hip/threadblock_swizzle.h>
#include <tl_templates/hip/debug.h>
typedef unsigned int geak_native_uint4 __attribute__((ext_vector_type(4)));
#define uint4 geak_native_uint4
"""


# gfx950 forward K loop, hand-written in HIP and called from the TileLang kernel below. T.gemm on
# gfx950 only emits v_mfma_f32_16x16x32_bf16 and stages operands through VGPRs (global -> VGPR ->
# ds_write). This loop instead:
#   * fills LDS with global_load_lds_dwordx4 (global -> LDS DMA, no staging VGPRs), double-buffered
#     with one s_barrier per 64-wide K tile; the DMA of tile k+2 is in flight under tile k+1's MFMAs;
#   * uses v_mfma_f32_32x32x16_bf16 on a 4x2 wave grid (each of the 8 waves owns a 64x128 sub-tile
#     = 2x4 32x32 blocks), so every k16 step reads 6 ds_read_b128 per 8 MFMAs (FullRow 16x16: 18
#     reads per 32 MFMAs of half the size);
#   * keeps LDS rows 128 B wide with the 16-B chunk c of row r stored at c ^ (r & 7) ^ ((r >> 3) & 1),
#     so the ds_read_b128 operand fetches are bank-conflict free for 8- and 16-lane phases;
#   * double-buffers the MFMA operand fragments in registers and interleaves 1 MFMA : 2 ds_read :
#     1 DMA with sched_group_barrier.
# Rows past M / N are clamped (their logits are masked by the epilogue). Requires K % 64 == 0.
# The accumulator layout is described by ``_rocm_fwd_kloop_acc_layout``.
_ROCM_FWD_KLOOP_PRELUDE = r"""
typedef __bf16 geak_bf16x8 __attribute__((ext_vector_type(8)));
typedef float geak_f32x16 __attribute__((ext_vector_type(16)));
#define GEAK_AS3(p) ((__attribute__((address_space(3))) void*)(p))
#define GEAK_AS1(p) ((__attribute__((address_space(1))) void*)(p))

__device__ __forceinline__ int geak_lds_swizzle(int r) { return (r & 7) ^ ((r >> 3) & 1); }

template <int N_>
__device__ __forceinline__ void geak_wait_vmcnt() {
  // gfx9 s_waitcnt: vmcnt[3:0] | expcnt[6:4] | lgkmcnt[11:8] | vmcnt_hi[15:14]
  __builtin_amdgcn_s_waitcnt((N_ & 15) | (7 << 4) | (15 << 8) | ((N_ >> 4) << 14));
}

// 256x256x64 CTA tile, NW waves as (NW / WN) x WN, STAGES LDS stages of A[256][64] | B[256][64].
// acc_out[(t * TN + j) * 16 + q] = sum_k hidden[row, k] * weight[col, k] with
//   row = wm * RM + t * 32 + (lane & 31),  col = wn * RN + j * 32 + 8 * (q / 4) + 4 * (lane / 32) + q % 4.
template <int K, int STAGES, int WN, int NW, int DS_PER_MFMA>
__device__ __forceinline__ void geak_fwd_mma(const void* hidden_v, const void* weight_v, void* smem_v,
                                             geak_f32x16* c, int M, int N, int bx, int by) {
  constexpr int BM = 256, BN = 256, BK = 64, KT = K / BK;
  constexpr int RB = BK * 2, NI = BM / 8 / NW;  // DMA instructions per operand, per wave and K tile
  constexpr int ABYTES = BM * RB, STAGE = (BM + BN) * RB, NSUB = BK / 16, IPT = 2 * NI;
  constexpr int WM = NW / WN, TM = BM / WM / 32, TN = BN / WN / 32, NB = TM * TN;
  static_assert(K % BK == 0 && STAGES >= 2 && NI >= 1, "unsupported geak_fwd_kloop config");
  const __bf16* hidden = (const __bf16*)hidden_v + (long)bx * BM * K;
  const __bf16* weight = (const __bf16*)weight_v + (long)by * BN * K;
  const int mlim = M - 1 - bx * BM, nlim = N - 1 - by * BN;
  char* smem = (char*)smem_v;
  const int lane = threadIdx.x & 63;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
  const int wm = wave / WN, wn = wave % WN;
  // DMA instruction i of this wave writes LDS rows (i * NW + wave) * 8 + lane / 8, chunk lane % 8.
  int aoff[NI], boff[NI];
#pragma unroll
  for (int i = 0; i < NI; ++i) {
    const int r = (i * NW + wave) * 8 + (lane >> 3);
    const int c = (lane & 7) ^ geak_lds_swizzle(r);
    aoff[i] = min(r, mlim) * K + c * 8;
    boff[i] = min(r, nlim) * K + c * 8;
  }
  const int dma_off = wave * 1024;
  // Operand fetch for k16 step s: row 32 * blk + (lane & 31), logical chunk 2 * s + lane / 32.
  const int y = (lane >> 5) ^ geak_lds_swizzle(lane & 31);
  const int rd_row = (lane & 31) * RB;
#pragma unroll
  for (int j = 0; j < NB; ++j) c[j] = (geak_f32x16){};

  auto dma = [&](int kt, int st) {
    char* base = smem + st * STAGE + dma_off;
    const __bf16* ha = hidden + kt * BK;
    const __bf16* wb = weight + kt * BK;
#pragma unroll
    for (int i = 0; i < NI; ++i)
      __builtin_amdgcn_global_load_lds(GEAK_AS1(ha + aoff[i]), GEAK_AS3(base + i * NW * 1024), 16, 0, 0);
#pragma unroll
    for (int i = 0; i < NI; ++i)
      __builtin_amdgcn_global_load_lds(GEAK_AS1(wb + boff[i]), GEAK_AS3(base + ABYTES + i * NW * 1024), 16, 0, 0);
  };
  auto rd = [&](int st, int s, geak_bf16x8* a, geak_bf16x8* b) {
    const char* base = smem + st * STAGE + rd_row + (((2 * s) ^ y) << 4);
#pragma unroll
    for (int t = 0; t < TM; ++t) a[t] = *(const geak_bf16x8*)(base + (wm * TM + t) * 32 * RB);
#pragma unroll
    for (int j = 0; j < TN; ++j) b[j] = *(const geak_bf16x8*)(base + ABYTES + (wn * TN + j) * 32 * RB);
  };
  auto mm = [&](const geak_bf16x8* a, const geak_bf16x8* b) {
#pragma unroll
    for (int t = 0; t < TM; ++t)
#pragma unroll
      for (int j = 0; j < TN; ++j)
        c[t * TN + j] = __builtin_amdgcn_mfma_f32_32x32x16_bf16(b[j], a[t], c[t * TN + j], 0, 0, 0);
  };

  geak_bf16x8 fa[2][TM], fb[2][TN];
  // Prologue: every stage gets a K tile (tiles past the end are clamped duplicates, never read).
#pragma unroll
  for (int t = 0; t < STAGES; ++t) dma(t < KT ? t : KT - 1, t);
  geak_wait_vmcnt<(STAGES - 1) * IPT>();
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
  rd(0, 0, fa[0], fb[0]);
  int st = 0;
  for (int kt = 0; kt < KT - 1; ++kt) {
#pragma unroll
    for (int s = 0; s < NSUB; ++s) {
      if (s < NSUB - 1) {
        rd(st, s + 1, fa[(s + 1) & 1], fb[(s + 1) & 1]);
      } else {
        // Tile kt + 1 has landed for this wave, and this wave's reads of stage st are done.
        geak_wait_vmcnt<(STAGES - 2) * IPT>();
        __builtin_amdgcn_s_waitcnt(0xc07f);  // lgkmcnt(0)
        __builtin_amdgcn_s_barrier();
        asm volatile("" ::: "memory");
        const int nst = (st + 1 == STAGES) ? 0 : st + 1;
        rd(nst, 0, fa[0], fb[0]);
        dma(min(kt + STAGES, KT - 1), st);  // stage st is free once every wave passed the barrier
        st = nst;
      }
      mm(fa[s & 1], fb[s & 1]);
#pragma unroll
      for (int g = 0; g < NB; ++g) {
        __builtin_amdgcn_sched_group_barrier(0x008, 1, 0);            // 1 MFMA
        __builtin_amdgcn_sched_group_barrier(0x100, DS_PER_MFMA, 0);  // ds_read
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);            // VMEM (LDS DMA)
      }
    }
  }
#pragma unroll
  for (int s = 0; s < NSUB; ++s) {
    if (s < NSUB - 1) rd(st, s + 1, fa[(s + 1) & 1], fb[(s + 1) & 1]);
    mm(fa[s & 1], fb[s & 1]);
  }
}

template <int K, int STAGES, int WN, int NW, int DS_PER_MFMA>
__device__ __forceinline__ void geak_fwd_kloop(const void* hidden_v, const void* weight_v, void* smem_v,
                                               float* acc_out, int M, int N, int bx, int by) {
  constexpr int NB = 256 * 256 / 32 / 32 / NW;
  geak_f32x16 c[NB];
  geak_fwd_mma<K, STAGES, WN, NW, DS_PER_MFMA>(hidden_v, weight_v, smem_v, c, M, N, bx, by);
#pragma unroll
  for (int j = 0; j < NB; ++j)
#pragma unroll
    for (int q = 0; q < 16; ++q) acc_out[j * 16 + q] = c[j][q];
}
"""


# gfx950 forward epilogue in HIP (``geak_fwd_tile`` = ``geak_fwd_mma`` K loop + epilogue), reading the
# MFMA accumulator vectors directly: no [BLOCK_M, BLOCK_N] probs fragment, no VGPR spill (227 VGPRs).
#   * bias (straight from global), softcap, temperature and the vocab-tail mask are applied on the fly;
#     only the last vocab tile takes the masked path, and the plain-temperature path reduces the raw
#     accumulator and scales per row;
#   * per row (one row per lane per 32-row block, split between lanes l and l^32): max, then sum(p)
#     and sum(x * p) with p = exp(x - max), combined over the WN waves of a row through a small LDS
#     buffer (rescaled by exp(m_i - m)) and stored as the vocab-tile partials;
#   * target capture (bucketed labels, any topk): the scaled tile is staged through LDS 128 rows at
#     a time; each thread's first bucket entry is loaded before the K loop.
# Measured at M=65536, V=129280, H=5120 on MI350X: 93.2 -> 86.7 ms (no capture), 96.4 -> 88.6 ms
# (topk=129 capture).
_ROCM_FWD_EPILOGUE_PRELUDE = r"""
// Scaled logit of accumulator element (t, j, q): bias, softcap, temperature, vocab-tail mask.
template <int TN, bool HAS_BIAS, bool HAS_SOFTCAP, bool MASK>
__device__ __forceinline__ float geak_fwd_val(const geak_f32x16* c, const float* bias, float post, float inv_softcap,
                                              int N, int col0, int t, int j, int q) {
  const int col = col0 + j * 32 + 8 * (q >> 2) + (q & 3);
  float x = c[t * TN + j][q];
  if (HAS_BIAS) x += MASK ? (col < N ? bias[col] : 0.f) : bias[col];
  x = HAS_SOFTCAP ? tanhf(x * inv_softcap) * post : x * post;
  if (MASK) x = (col < N) ? x : -INFINITY;
  return x;
}

// Target-logit capture (labels bucketed per CTA by the wrapper): the scaled tile is staged through
// LDS 128 rows at a time and every bucket entry (flat row * topk + k) reads its logit back.
template <int WN, int NW, bool HAS_BIAS, bool HAS_SOFTCAP, bool MASK>
__device__ __forceinline__ void geak_fwd_capture(const geak_f32x16* c, float* cap, const float* bias, float post,
                                                 float inv_softcap, int N, int col0, int wm, int wn, int lane,
                                                 const int* cap_entries, const int* cap_cols, int cb, int ce, int f0,
                                                 int c0, float* target_logits, int topk, int bx) {
  constexpr int BM = 256, BN = 256, WM = NW / WN, RM = BM / WM, RN = BN / WN, TM = RM / 32, TN = RN / 32;
  constexpr int CR = 128, CS = BN + 4, NT = NW * 64;
  if (ce <= cb) return;
  const int tid = threadIdx.x;
  const int r0 = f0 / topk - bx * BM;
  __syncthreads();  // every wave is done reading the operand LDS that cap aliases
#pragma unroll
  for (int p = 0; p < BM / CR; ++p) {
#pragma unroll
    for (int t = 0; t < TM; ++t) {
      const int row = wm * RM + t * 32 + (lane & 31);
      if ((wm * RM + t * 32) / CR == p) {
        float* dst = cap + (row % CR) * CS + wn * RN + 4 * (lane >> 5);
#pragma unroll
        for (int j = 0; j < TN; ++j)
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            float4 v;
            v.x = geak_fwd_val<TN, HAS_BIAS, HAS_SOFTCAP, MASK>(c, bias, post, inv_softcap, N, col0, t, j, 4 * g + 0);
            v.y = geak_fwd_val<TN, HAS_BIAS, HAS_SOFTCAP, MASK>(c, bias, post, inv_softcap, N, col0, t, j, 4 * g + 1);
            v.z = geak_fwd_val<TN, HAS_BIAS, HAS_SOFTCAP, MASK>(c, bias, post, inv_softcap, N, col0, t, j, 4 * g + 2);
            v.w = geak_fwd_val<TN, HAS_BIAS, HAS_SOFTCAP, MASK>(c, bias, post, inv_softcap, N, col0, t, j, 4 * g + 3);
            *(float4*)(dst + j * 32 + 8 * g) = v;
          }
      }
    }
    __syncthreads();
    if (f0 >= 0 && r0 / CR == p) target_logits[f0] = cap[(r0 % CR) * CS + c0];
    for (int idx = cb + NT + tid; idx < ce; idx += NT) {  // rare: more than NT labels in one tile
      const int f = cap_entries[idx];
      const int r = f / topk - bx * BM;
      if (r / CR == p) target_logits[f] = cap[(r % CR) * CS + cap_cols[idx]];
    }
    __syncthreads();
  }
}

template <int WN, int NW, bool HAS_BIAS, bool HAS_SOFTCAP, bool MASK>
__device__ __forceinline__ void geak_fwd_epi_rows(const geak_f32x16* c, float* red, const float* bias, float post,
                                                  float inv_softcap, int N, int col0, int wm, int wn, int lane) {
  constexpr int BM = 256, BN = 256, WM = NW / WN, RM = BM / WM, TM = RM / 32, TN = BN / WN / 32;
  constexpr float LOG2E = 1.4426950408889634f;
  // Plain temperature (post > 0): reduce the raw accumulator and apply the scale per row instead
  // of per element (max(post * c) = post * max(c), sum(post * c * p) = post * sum(c * p)).
  constexpr bool RAW = !HAS_BIAS && !HAS_SOFTCAP && !MASK;
  auto val = [&](int t, int j, int q) -> float {
    if (RAW) return c[t * TN + j][q];
    return geak_fwd_val<TN, HAS_BIAS, HAS_SOFTCAP, MASK>(c, bias, post, inv_softcap, N, col0, t, j, q);
  };
  const float k2 = RAW ? post * LOG2E : LOG2E;
#pragma unroll
  for (int t = 0; t < TM; ++t) {
    float m = -INFINITY;
#pragma unroll
    for (int j = 0; j < TN; ++j)
#pragma unroll
      for (int q = 0; q < 16; ++q) m = fmaxf(m, val(t, j, q));
    m = fmaxf(m, __shfl_xor(m, 32, 64));
    const float ms = (MASK && m == -INFINITY) ? 0.f : m * k2;
    float s0 = 0.f, s1 = 0.f, w0 = 0.f, w1 = 0.f;
#pragma unroll
    for (int j = 0; j < TN; ++j)
#pragma unroll
      for (int q = 0; q < 16; q += 2) {
        const float x0 = val(t, j, q), x1 = val(t, j, q + 1);
        const float p0 = __builtin_amdgcn_exp2f(__builtin_fmaf(x0, k2, -ms));
        const float p1 = __builtin_amdgcn_exp2f(__builtin_fmaf(x1, k2, -ms));
        s0 += p0;
        s1 += p1;
        if (MASK) {
          w0 += (x0 == -INFINITY) ? 0.f : x0 * p0;
          w1 += (x1 == -INFINITY) ? 0.f : x1 * p1;
        } else {
          w0 = __builtin_fmaf(x0, p0, w0);
          w1 = __builtin_fmaf(x1, p1, w1);
        }
      }
    float s = s0 + s1, w = w0 + w1;
    s += __shfl_xor(s, 32, 64);
    w += __shfl_xor(w, 32, 64);
    if (RAW) {
      m *= post;
      w *= post;
    }
    if (lane < 32) {
      const int r = wm * RM + t * 32 + lane;
      red[(0 * WN + wn) * BM + r] = m;
      red[(1 * WN + wn) * BM + r] = s;
      red[(2 * WN + wn) * BM + r] = w;
    }
  }
}

// Combines the WN per-wave (max, sum, weighted sum) triples of every row and stores the partials.
template <int WN>
__device__ __forceinline__ void geak_fwd_store_partials(const float* red, float* pmax, float* psum, float* pwsum,
                                                        int M, int num_splits, int bx, int by) {
  constexpr int BM = 256;
  const int r = threadIdx.x;
  if (r < BM && bx * BM + r < M) {
    float m = red[r];
#pragma unroll
    for (int i = 1; i < WN; ++i) m = fmaxf(m, red[i * BM + r]);
    float s = 0.f, w = 0.f;
#pragma unroll
    for (int i = 0; i < WN; ++i) {
      const float mi = red[i * BM + r];
      const float f = (mi == -INFINITY) ? 0.f : __expf(mi - m);
      s = __builtin_fmaf(red[(WN + i) * BM + r], f, s);
      w = __builtin_fmaf(red[(2 * WN + i) * BM + r], f, w);
    }
    const long o = (long)(bx * BM + r) * num_splits + by;
    pmax[o] = m;
    psum[o] = s;
    pwsum[o] = w;
  }
}

// K loop + epilogue with the accumulator kept as MFMA vectors (no copy into a float array).
template <int K, int STAGES, int WN, int NW, int DS_PER_MFMA, bool HAS_BIAS, bool HAS_SOFTCAP, bool CAPTURE>
__device__ __forceinline__ void geak_fwd_tile(const void* hidden_v, const void* weight_v, void* smem_v, void* red_v,
                                              const float* bias, float inv_temp, float inv_softcap, float softcap,
                                              float* pmax, float* psum, float* pwsum, int M, int N, int num_splits,
                                              int bx, int by, const int* cap_offsets, const int* cap_entries,
                                              const int* cap_cols, float* target_logits, int topk) {
  constexpr int BN = 256, NB = 256 * 256 / 32 / 32 / NW;
  // Capture: this CTA's first label entry per thread, loaded before the K loop (latency hidden).
  int cb = 0, ce = 0, f0 = -1, c0 = 0;
  if (CAPTURE) {
    const int bucket = bx * num_splits + by;
    cb = cap_offsets[bucket];
    ce = cap_offsets[bucket + 1];
    if (cb + (int)threadIdx.x < ce) {
      f0 = cap_entries[cb + threadIdx.x];
      c0 = cap_cols[cb + threadIdx.x];
    }
  }
  geak_f32x16 c[NB];
  geak_fwd_mma<K, STAGES, WN, NW, DS_PER_MFMA>(hidden_v, weight_v, smem_v, c, M, N, bx, by);
  float* red = (float*)red_v;
  const int lane = threadIdx.x & 63;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
  const int wm = wave / WN, wn = wave % WN;
  const int col0 = by * BN + wn * (BN / WN) + 4 * (lane >> 5);
  const float post = HAS_SOFTCAP ? softcap * inv_temp : inv_temp;
  if (CAPTURE) {
    float* cap = (float*)smem_v;
    if (by * BN + BN <= N)
      geak_fwd_capture<WN, NW, HAS_BIAS, HAS_SOFTCAP, false>(c, cap, bias, post, inv_softcap, N, col0, wm, wn, lane,
                                                             cap_entries, cap_cols, cb, ce, f0, c0, target_logits,
                                                             topk, bx);
    else
      geak_fwd_capture<WN, NW, HAS_BIAS, HAS_SOFTCAP, true>(c, cap, bias, post, inv_softcap, N, col0, wm, wn, lane,
                                                            cap_entries, cap_cols, cb, ce, f0, c0, target_logits,
                                                            topk, bx);
  }
  if (by * BN + BN <= N)
    geak_fwd_epi_rows<WN, NW, HAS_BIAS, HAS_SOFTCAP, false>(c, red, bias, post, inv_softcap, N, col0, wm, wn, lane);
  else
    geak_fwd_epi_rows<WN, NW, HAS_BIAS, HAS_SOFTCAP, true>(c, red, bias, post, inv_softcap, N, col0, wm, wn, lane);
  __syncthreads();
  geak_fwd_store_partials<WN>(red, pmax, psum, pwsum, M, num_splits, bx, by);
}
"""


def _rocm_fwd_kloop_acc_layout(block_m: int, block_n: int, num_threads: int, waves_n: int):
    """TileLang fragment layout of the ``geak_fwd_kloop`` accumulator (32x32x16 MFMA blocks)."""
    num_waves = num_threads // 64
    rows_per_wave = block_m // (num_waves // waves_n)
    cols_per_wave = block_n // waves_n
    blocks_n = cols_per_wave // 32

    def forward(i, j):
        wm, wn = i // rows_per_wave, j // cols_per_wave
        t, jj, v = (i % rows_per_wave) // 32, (j % cols_per_wave) // 32, j % 32
        thread = (wm * waves_n + wn) * 64 + (i % 32) + 32 * ((v // 4) % 2)
        index = (t * blocks_n + jj) * 16 + (v // 8) * 4 + v % 4
        return thread, index

    return T.Fragment([block_m, block_n], forward_fn=forward)


@tilelang.jit(pass_configs={"tl.disable_thread_storage_sync": True})
def linear_cross_entropy_fwd_mainloop_sm90_rocm_prefetch(
    N: int,
    K: int,
    dtype=T.bfloat16,
    BLOCK_M=256,
    BLOCK_N=256,
    BLOCK_K=64,
    num_threads=512,
    HAS_BIAS: bool = False,
    HAS_SOFTCAP: bool = False,
    swizzle_panel=64,
    k_pack=2,
    policy=int(T.GemmWarpPolicy.FullRow),
    hip_kloop=True,
    kloop_waves_n=2,
    kloop_stages=2,
    kloop_ds_per_mfma=2,
    hip_epilogue=True,
    topk: int = 1,
    CAPTURE_TARGETS: bool = False,
    CAPTURE_ROWS: int = 64,
    CAPTURE_PAD: int = 4,
):
    """ROCm (gfx950) forward mainloop: one BLOCK_N-wide vocab tile per CTA, register-staged K prefetch.

    With ``hip_kloop`` (the default for the 256x256x64 / 512-thread config), the K loop is the
    hand-written ``geak_fwd_kloop`` (LDS DMA double buffer + 32x32x16 MFMA, see
    ``_ROCM_FWD_KLOOP_PRELUDE``): ~94 ms vs ~107 ms for the T.gemm loop below at M=65536,
    V=129280, H=5120 on MI350X. The epilogue is unchanged; only the accumulator layout differs.

    TileLang lowers global->shared copies on HIP to a synchronous load + ds_write, and its
    ``__syncthreads`` waits for every outstanding global load (``s_waitcnt vmcnt(0)``), so neither
    ``T.Pipelined`` stages nor a plain register prefetch overlap a CTA's loads with its MFMAs. Here
    automatic barrier insertion is disabled and the K loop is synchronized by hand:

        s_barrier                       (all waves done reading LDS tile k-1)
        regs -> LDS                     (waits only for the loads of tile k)
        __syncthreads                   (no global load is in flight at this point)
        issue global loads of tile k+1 into registers
        MFMAs on LDS tile k             (the loads complete underneath)

    Requires ``K % BLOCK_K == 0``. Rows past M and N are clamped rather than predicated (their
    logits are masked to -inf), keeping the loads unconditional. With 256x256 tiles each CTA uses
    64 KB of LDS and 8 waves (FullRow: 32x256 per wave). Measured at M=65536, V=129280, H=5120 on
    MI350X: 107-110 ms (~800 TF/s) vs 126 ms for the 128x128 single-stage ``T.Pipelined`` kernel.
    """
    assert K % BLOCK_K == 0
    M = T.dynamic("M")
    num_splits = (N + BLOCK_N - 1) // BLOCK_N
    k_iters = K // BLOCK_K
    bias_size = N if HAS_BIAS else 1
    gemm_policy = T.GemmWarpPolicy(policy)
    use_hip_kloop = bool(hip_kloop) and (BLOCK_M, BLOCK_N, BLOCK_K, num_threads) == (256, 256, 64, 512)
    # With ``hip_epilogue`` the whole tile (K loop, scaling, target capture and row reduction) is one
    # HIP call (``geak_fwd_tile``): the accumulator never leaves the MFMA vectors, so there is no
    # [BLOCK_M, BLOCK_N] probs fragment and no spill.
    use_hip_tile = use_hip_kloop and bool(hip_epilogue)
    prelude = _ROCM_VECTOR_COPY_PRELUDE + (_ROCM_FWD_KLOOP_PRELUDE if use_hip_kloop else "")
    if use_hip_tile:
        prelude += _ROCM_FWD_EPILOGUE_PRELUDE
    # LDS rows (BLOCK_K bf16 = 128 B each) past the operand stages: the row-reduction scratch
    # (3 x waves_n x BLOCK_M fp32); the capture stages 128 rows of fp32 logits (row stride
    # BLOCK_N + 4) over the operand stages.
    red_row0 = kloop_stages * (BLOCK_M + BLOCK_N)
    red_rows = (3 * kloop_waves_n * BLOCK_M * 4 + BLOCK_K * 2 - 1) // (BLOCK_K * 2)
    if CAPTURE_TARGETS:
        red_rows = max(red_rows, (128 * (BLOCK_N + 4) * 4 + BLOCK_K * 2 - 1) // (BLOCK_K * 2) - red_row0)
    tile_call = (
        f"geak_fwd_tile<{K}, {kloop_stages}, {kloop_waves_n}, {num_threads // 64}, {kloop_ds_per_mfma}, "
        f"{str(HAS_BIAS).lower()}, {str(HAS_SOFTCAP).lower()}, {str(bool(CAPTURE_TARGETS)).lower()}>"
    )
    # Fused target-logit capture (topk > 1): the wrapper buckets the (row, label) pairs by
    # (row tile, vocab tile); ``capture_offsets[bx * num_splits + by]`` delimits this CTA's
    # ``capture_entries`` (flat ``row * topk + k`` indices). The scaled logits tile is staged
    # through LDS ``CAPTURE_ROWS`` rows at a time and each entry is read back and stored.
    num_buckets = T.dynamic("num_buckets")
    num_entries = T.dynamic("num_entries")
    assert BLOCK_M % CAPTURE_ROWS == 0
    kloop_call = f"geak_fwd_kloop<{K}, {kloop_stages}, {kloop_waves_n}, {num_threads // 64}, {kloop_ds_per_mfma}>"

    @T.prim_func
    def linear_cross_entropy_fwd_mainloop_sm90_rocm_prefetch_kernel(
        hidden: T.Tensor([M, K], dtype),
        weight: T.Tensor([N, K], dtype),
        bias: T.Tensor([bias_size], T.float32),
        inv_temperature: T.float32,
        inv_softcap: T.float32,
        softcap: T.float32,
        partial_max: T.Tensor([M, num_splits], T.float32),
        partial_sum: T.Tensor([M, num_splits], T.float32),
        partial_weighted_sum: T.Tensor([M, num_splits], T.float32),
        labels: T.Tensor([M, topk], T.int64),
        capture_offsets: T.Tensor([num_buckets], T.int32),
        capture_entries: T.Tensor([num_entries], T.int32),
        capture_cols: T.Tensor([num_entries], T.int32),
        vocab_start: T.int32,
        target_logits: T.Tensor([M, topk], T.float32),
    ):
        with T.Kernel(T.ceildiv(M, BLOCK_M), num_splits, threads=num_threads, prelude=prelude) as (bx, by):
            if use_hip_tile:
                operands = T.alloc_shared([kloop_stages * (BLOCK_M + BLOCK_N) + red_rows, BLOCK_K], dtype)
                T.use_swizzle(swizzle_panel)
                T.call_extern(
                    "handle",
                    tile_call,
                    T.address_of(hidden[0, 0]),
                    T.address_of(weight[0, 0]),
                    T.address_of(operands[0, 0]),
                    T.address_of(operands[red_row0, 0]),
                    T.address_of(bias[0]),
                    inv_temperature,
                    inv_softcap,
                    softcap,
                    T.address_of(partial_max[0, 0]),
                    T.address_of(partial_sum[0, 0]),
                    T.address_of(partial_weighted_sum[0, 0]),
                    M,
                    N,
                    num_splits,
                    bx,
                    by,
                    T.address_of(capture_offsets[0]),
                    T.address_of(capture_entries[0]),
                    T.address_of(capture_cols[0]),
                    T.address_of(target_logits[0, 0]),
                    topk,
                )
            else:
                if use_hip_kloop:
                    operands = T.alloc_shared([kloop_stages * (BLOCK_M + BLOCK_N), BLOCK_K], dtype)
                else:
                    hidden_shared = T.alloc_shared([BLOCK_M, BLOCK_K], dtype)
                    weight_shared = T.alloc_shared([BLOCK_N, BLOCK_K], dtype)
                    hidden_reg = T.alloc_fragment([BLOCK_M, BLOCK_K], dtype)
                    weight_reg = T.alloc_fragment([BLOCK_N, BLOCK_K], dtype)
                logits = T.alloc_fragment([BLOCK_M, BLOCK_N], T.float32)
                probs = T.alloc_fragment([BLOCK_M, BLOCK_N], T.float32)
                if HAS_BIAS:
                    bias_shared = T.alloc_shared([BLOCK_N], T.float32)

                tile_max = T.alloc_fragment([BLOCK_M], T.float32)
                tile_sum = T.alloc_fragment([BLOCK_M], T.float32)
                tile_weighted_sum = T.alloc_fragment([BLOCK_M], T.float32)

                T.use_swizzle(swizzle_panel)
                vocab_offset = by * BLOCK_N
                if use_hip_kloop:
                    acc_layout = _rocm_fwd_kloop_acc_layout(BLOCK_M, BLOCK_N, num_threads, kloop_waves_n)
                    T.annotate_layout({logits: acc_layout, probs: acc_layout})
                    # Writes every accumulator element of this thread (zero-initialised inside).
                    T.call_extern(
                        "handle",
                        kloop_call,
                        T.address_of(hidden[0, 0]),
                        T.address_of(weight[0, 0]),
                        T.address_of(operands[0, 0]),
                        T.address_of(logits[0, 0]),
                        M,
                        N,
                        bx,
                        by,
                    )
                else:
                    T.clear(logits)
                    for i, k in T.Parallel(BLOCK_M, BLOCK_K):
                        hidden_reg[i, k] = hidden[T.min(bx * BLOCK_M + i, M - 1), k]
                    for j, k in T.Parallel(BLOCK_N, BLOCK_K):
                        weight_reg[j, k] = weight[T.min(vocab_offset + j, N - 1), k]
                    for k_tile in T.Serial(k_iters):
                        # Every wave is done reading the previous K tile out of LDS (s_barrier only: the
                        # prefetched global loads stay in flight until the ds_writes below consume them).
                        T.call_extern("handle", "tl::wave_barrier")
                        T.copy(hidden_reg, hidden_shared)
                        T.copy(weight_reg, weight_shared)
                        # This K tile's ds_writes are visible to every wave. No global load is in flight
                        # here, so the full __syncthreads costs nothing extra.
                        T.sync_threads()
                        # Issue the next K tile's global loads; they complete under this tile's MFMAs.
                        next_k = T.min(k_tile + 1, k_iters - 1)
                        for i, k in T.Parallel(BLOCK_M, BLOCK_K):
                            hidden_reg[i, k] = hidden[T.min(bx * BLOCK_M + i, M - 1), next_k * BLOCK_K + k]
                        for j, k in T.Parallel(BLOCK_N, BLOCK_K):
                            weight_reg[j, k] = weight[T.min(vocab_offset + j, N - 1), next_k * BLOCK_K + k]
                        # Keep the scheduler from sinking those loads below the MFMAs.
                        T.call_extern("handle", "__builtin_amdgcn_sched_barrier", 0)
                        T.gemm(hidden_shared, weight_shared, logits, transpose_B=True, k_pack=k_pack, policy=gemm_policy)
                # The reduction workspace aliases the operand tiles.
                T.sync_threads()

                if CAPTURE_TARGETS:
                    # Issue this CTA's target-label loads early; they land under the scaling pass.
                    cap_tx = T.get_thread_binding()
                    cap_begin = capture_offsets[bx * num_splits + by]
                    cap_end = capture_offsets[bx * num_splits + by + 1]
                    cap_flat0 = T.alloc_var(T.int32, init=-1)
                    cap_row0 = T.alloc_var(T.int32, init=0)
                    cap_col0 = T.alloc_var(T.int32, init=0)
                    if cap_begin + cap_tx < cap_end:
                        cap_flat0 = capture_entries[cap_begin + cap_tx]
                        cap_row0 = cap_flat0 // topk - bx * BLOCK_M
                        cap_col0 = (
                            T.cast(labels[cap_flat0 // topk, cap_flat0 % topk] - vocab_start, T.int32) - vocab_offset
                        )

                if HAS_BIAS:
                    for j in T.Parallel(BLOCK_N):
                        bias_shared[j] = T.if_then_else(vocab_offset + j < N, bias[vocab_offset + j], 0.0)
                    T.sync_threads()

                for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                    raw_logit = logits[i, j] + bias_shared[j] if HAS_BIAS else logits[i, j]
                    scaled = (
                        T.tanh(raw_logit * inv_softcap) * (softcap * inv_temperature)
                        if HAS_SOFTCAP
                        else raw_logit * inv_temperature
                    )
                    logits[i, j] = T.if_then_else(
                        (bx * BLOCK_M + i < M) & (vocab_offset + j < N),
                        scaled,
                        -T.infinity(T.float32),
                    )

                if CAPTURE_TARGETS:
                    capture_shared = T.alloc_shared([CAPTURE_ROWS, BLOCK_N + CAPTURE_PAD], T.float32)
                    if cap_end > cap_begin:
                        if HAS_BIAS:
                            # capture_shared may alias bias_shared, still being read by the scaling pass.
                            T.sync_threads()
                        for cap_pass in T.serial(BLOCK_M // CAPTURE_ROWS):
                            for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                                if i // CAPTURE_ROWS == cap_pass:
                                    capture_shared[i % CAPTURE_ROWS, j] = logits[i, j]
                            T.sync_threads()
                            # First num_threads entries: prefetched above, one per thread.
                            if (cap_flat0 >= 0) & (cap_row0 // CAPTURE_ROWS == cap_pass):
                                target_logits[cap_flat0 // topk, cap_flat0 % topk] = capture_shared[
                                    cap_row0 % CAPTURE_ROWS, cap_col0
                                ]
                            # Rare overflow (more than num_threads labels in one tile).
                            for cap_iter in T.serial(T.ceildiv(cap_end - cap_begin, num_threads) - 1):
                                cap_idx = cap_begin + (cap_iter + 1) * num_threads + cap_tx
                                if cap_idx < cap_end:
                                    cap_flat = capture_entries[cap_idx]
                                    cap_row = cap_flat // topk
                                    cap_k = cap_flat % topk
                                    cap_local_row = cap_row - bx * BLOCK_M
                                    if cap_local_row // CAPTURE_ROWS == cap_pass:
                                        cap_col = T.cast(labels[cap_row, cap_k] - vocab_start, T.int32) - vocab_offset
                                        target_logits[cap_row, cap_k] = capture_shared[cap_local_row % CAPTURE_ROWS, cap_col]
                            T.sync_threads()

                T.reduce_max(logits, tile_max, dim=-1)
                T.sync_threads()

                for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                    is_valid = (bx * BLOCK_M + i < M) & (vocab_offset + j < N)
                    probs[i, j] = T.if_then_else(
                        is_valid,
                        T.exp(logits[i, j] - tile_max[i]),
                        0.0,
                    )
                    logits[i, j] = T.if_then_else(
                        is_valid,
                        logits[i, j] * probs[i, j],
                        0.0,
                    )

                T.reduce_sum(probs, tile_sum, dim=-1)
                T.sync_threads()
                T.reduce_sum(logits, tile_weighted_sum, dim=-1)
                for i in T.Parallel(BLOCK_M):
                    if bx * BLOCK_M + i < M:
                        partial_max[bx * BLOCK_M + i, by] = tile_max[i]
                        partial_sum[bx * BLOCK_M + i, by] = tile_sum[i]
                        partial_weighted_sum[bx * BLOCK_M + i, by] = tile_weighted_sum[i]

    return linear_cross_entropy_fwd_mainloop_sm90_rocm_prefetch_kernel


@tilelang.jit
def linear_cross_entropy_fwd_mainloop(
    N: int,
    K: int,
    dtype=T.bfloat16,
    BLOCK_M=64,
    BLOCK_N=128,
    BLOCK_K=64,
    VOCAB_PER_CTA=512,
    num_threads=128,
    num_stages=2,
    min_blocks_per_sm=1,
    HAS_BIAS: bool = False,
    HAS_SOFTCAP: bool = False,
):
    """Compute rank-local logits and online softmax statistics (generic CUDA fallback).

    Args:
        N: Local vocabulary size.
        K: Hidden size.
    """
    assert VOCAB_PER_CTA % BLOCK_N == 0
    M = T.dynamic("M")
    num_splits = (N + VOCAB_PER_CTA - 1) // VOCAB_PER_CTA
    num_vocab_tiles = VOCAB_PER_CTA // BLOCK_N
    bias_size = N if HAS_BIAS else 1

    @T.prim_func
    def linear_cross_entropy_fwd_mainloop_kernel(
        hidden: T.Tensor([M, K], dtype),
        weight: T.Tensor([N, K], dtype),
        bias: T.Tensor([bias_size], T.float32),
        inv_temperature: T.float32,
        inv_softcap: T.float32,
        softcap: T.float32,
        partial_max: T.Tensor([M, num_splits], T.float32),
        partial_sum: T.Tensor([M, num_splits], T.float32),
        partial_weighted_sum: T.Tensor([M, num_splits], T.float32),
    ):
        with T.Kernel(T.ceildiv(M, BLOCK_M), num_splits, threads=num_threads) as (bx, by):
            T.annotate_min_blocks_per_sm(min_blocks_per_sm)
            hidden_shared = T.alloc_shared([BLOCK_M, BLOCK_K], dtype)
            weight_shared = T.alloc_shared([BLOCK_N, BLOCK_K], dtype)
            logits = T.alloc_fragment([BLOCK_M, BLOCK_N], T.float32)
            probs = T.alloc_fragment([BLOCK_M, BLOCK_N], T.float32)
            if HAS_BIAS:
                bias_shared = T.alloc_shared([BLOCK_N], T.float32)

            local_max = T.alloc_fragment([BLOCK_M], T.float32)
            tile_max = T.alloc_fragment([BLOCK_M], T.float32)
            new_max = T.alloc_fragment([BLOCK_M], T.float32)
            local_sum = T.alloc_fragment([BLOCK_M], T.float32)
            tile_sum = T.alloc_fragment([BLOCK_M], T.float32)
            local_weighted_sum = T.alloc_fragment([BLOCK_M], T.float32)
            tile_weighted_sum = T.alloc_fragment([BLOCK_M], T.float32)

            T.fill(local_max, -T.infinity(T.float32))
            T.clear(local_sum)
            T.clear(local_weighted_sum)

            for vocab_tile in T.Serial(num_vocab_tiles):
                vocab_offset = by * VOCAB_PER_CTA + vocab_tile * BLOCK_N
                T.clear(logits)

                for k_tile in T.Pipelined(
                    T.ceildiv(K, BLOCK_K),
                    num_stages=num_stages,
                ):
                    for i, k in T.Parallel(BLOCK_M, BLOCK_K):
                        hidden_shared[i, k] = T.if_then_else(
                            (bx * BLOCK_M + i < M) & (k_tile * BLOCK_K + k < K),
                            hidden[bx * BLOCK_M + i, k_tile * BLOCK_K + k],
                            0,
                        )
                    for j, k in T.Parallel(BLOCK_N, BLOCK_K):
                        weight_shared[j, k] = T.if_then_else(
                            (vocab_offset + j < N) & (k_tile * BLOCK_K + k < K),
                            weight[vocab_offset + j, k_tile * BLOCK_K + k],
                            0,
                        )
                    T.gemm(
                        hidden_shared,
                        weight_shared,
                        logits,
                        transpose_B=True,
                    )

                if HAS_BIAS:
                    for j in T.Parallel(BLOCK_N):
                        bias_shared[j] = T.if_then_else(vocab_offset + j < N, bias[vocab_offset + j], 0.0)

                for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                    raw_logit = logits[i, j] + bias_shared[j] if HAS_BIAS else logits[i, j]
                    scaled = (
                        T.tanh(raw_logit * inv_softcap) * (softcap * inv_temperature)
                        if HAS_SOFTCAP
                        else raw_logit * inv_temperature
                    )
                    logits[i, j] = T.if_then_else(
                        (bx * BLOCK_M + i < M) & (vocab_offset + j < N),
                        scaled,
                        -T.infinity(T.float32),
                    )

                T.reduce_max(logits, tile_max, dim=-1)
                for i in T.Parallel(BLOCK_M):
                    new_max[i] = T.max(local_max[i], tile_max[i])

                for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                    is_valid = (bx * BLOCK_M + i < M) & (vocab_offset + j < N)
                    probs[i, j] = T.if_then_else(
                        is_valid,
                        T.exp(logits[i, j] - new_max[i]),
                        0.0,
                    )
                    logits[i, j] = T.if_then_else(
                        is_valid,
                        logits[i, j] * probs[i, j],
                        0.0,
                    )

                T.reduce_sum(probs, tile_sum, dim=-1)
                T.reduce_sum(logits, tile_weighted_sum, dim=-1)
                for i in T.Parallel(BLOCK_M):
                    rescale = T.exp(local_max[i] - new_max[i])
                    local_sum[i] = local_sum[i] * rescale + tile_sum[i]
                    local_weighted_sum[i] = local_weighted_sum[i] * rescale + tile_weighted_sum[i]
                    local_max[i] = new_max[i]

            for i in T.Parallel(BLOCK_M):
                if bx * BLOCK_M + i < M:
                    partial_max[bx * BLOCK_M + i, by] = local_max[i]
                    partial_sum[bx * BLOCK_M + i, by] = local_sum[i]
                    partial_weighted_sum[bx * BLOCK_M + i, by] = local_weighted_sum[i]

    return linear_cross_entropy_fwd_mainloop_kernel


@tilelang.jit
def linear_cross_entropy_fwd_local_reduce(
    num_splits: int,
    BLOCK_M=32,
    BLOCK_S=32,
    num_threads=128,
):
    """Merge the vocabulary-split statistics produced on one rank."""
    M = T.dynamic("M")
    split_layout = T.Fragment(
        (BLOCK_M, BLOCK_S),
        forward_thread_fn=lambda i, j: (i % (num_threads // 32)) * 32 + j,
    )

    @T.prim_func
    def linear_cross_entropy_fwd_local_reduce_kernel(
        partial_max: T.Tensor([M, num_splits], T.float32),
        partial_sum: T.Tensor([M, num_splits], T.float32),
        partial_weighted_sum: T.Tensor([M, num_splits], T.float32),
        local_max: T.Tensor([M], T.float32),
        local_sum: T.Tensor([M], T.float32),
        local_weighted_sum: T.Tensor([M], T.float32),
    ):
        with T.Kernel(T.ceildiv(M, BLOCK_M), threads=num_threads) as bx:
            rank_max = T.alloc_fragment([BLOCK_M], T.float32)
            rank_sum = T.alloc_fragment([BLOCK_M], T.float32)
            rank_weighted_sum = T.alloc_fragment([BLOCK_M], T.float32)
            split_max_values = T.alloc_fragment([BLOCK_M, BLOCK_S], T.float32)
            split_sum_values = T.alloc_fragment([BLOCK_M, BLOCK_S], T.float32)
            split_weighted_sum_values = T.alloc_fragment([BLOCK_M, BLOCK_S], T.float32)
            split_max = T.alloc_fragment([BLOCK_M], T.float32)
            split_sum = T.alloc_fragment([BLOCK_M], T.float32)
            split_weighted_sum = T.alloc_fragment([BLOCK_M], T.float32)
            new_max = T.alloc_fragment([BLOCK_M], T.float32)
            T.annotate_layout(
                {
                    split_max_values: split_layout,
                    split_sum_values: split_layout,
                    split_weighted_sum_values: split_layout,
                }
            )

            T.fill(rank_max, -T.infinity(T.float32))
            T.clear(rank_sum)
            T.clear(rank_weighted_sum)

            for split_block in T.Serial(T.ceildiv(num_splits, BLOCK_S)):
                for i, j in T.Parallel(
                    BLOCK_M,
                    BLOCK_S,
                    loop_layout=split_layout,
                ):
                    row = bx * BLOCK_M + i
                    split = split_block * BLOCK_S + j
                    is_valid = (row < M) & (split < num_splits)
                    split_max_values[i, j] = T.if_then_else(
                        is_valid,
                        partial_max[row, split],
                        -T.infinity(T.float32),
                    )
                    split_sum_values[i, j] = T.if_then_else(
                        is_valid,
                        partial_sum[row, split],
                        0.0,
                    )
                    split_weighted_sum_values[i, j] = T.if_then_else(
                        is_valid,
                        partial_weighted_sum[row, split],
                        0.0,
                    )

                T.reduce_max(split_max_values, split_max, dim=-1)
                for i in T.Parallel(BLOCK_M):
                    new_max[i] = T.max(rank_max[i], split_max[i])

                for i, j in T.Parallel(
                    BLOCK_M,
                    BLOCK_S,
                    loop_layout=split_layout,
                ):
                    coefficient = T.exp(split_max_values[i, j] - new_max[i])
                    split_sum_values[i, j] *= coefficient
                    split_weighted_sum_values[i, j] *= coefficient

                T.reduce_sum(split_sum_values, split_sum, dim=-1)
                T.reduce_sum(
                    split_weighted_sum_values,
                    split_weighted_sum,
                    dim=-1,
                )
                for i in T.Parallel(BLOCK_M):
                    rank_rescale = T.exp(rank_max[i] - new_max[i])
                    rank_sum[i] = rank_sum[i] * rank_rescale + split_sum[i]
                    rank_weighted_sum[i] = rank_weighted_sum[i] * rank_rescale + split_weighted_sum[i]
                    rank_max[i] = new_max[i]

            for i in T.Parallel(BLOCK_M):
                if bx * BLOCK_M + i < M:
                    row = bx * BLOCK_M + i
                    local_max[row] = rank_max[i]
                    local_sum[row] = rank_sum[i]
                    local_weighted_sum[row] = rank_weighted_sum[i]

    return linear_cross_entropy_fwd_local_reduce_kernel


@tilelang.jit
def linear_cross_entropy_fwd_finalize_local(
    num_splits: int,
    topk: int,
    BLOCK_M=32,
    BLOCK_S=32,
    num_threads=128,
):
    """Merge rank-local statistics and produce single-device outputs."""
    M = T.dynamic("M")
    split_layout = T.Fragment(
        (BLOCK_M, BLOCK_S),
        forward_thread_fn=lambda i, j: (i % (num_threads // 32)) * 32 + j,
    )

    @T.prim_func
    def linear_cross_entropy_fwd_finalize_local_kernel(
        partial_max: T.Tensor([M, num_splits], T.float32),
        partial_sum: T.Tensor([M, num_splits], T.float32),
        partial_weighted_sum: T.Tensor([M, num_splits], T.float32),
        target_logits: T.Tensor([M, topk], T.float32),
        logprobs: T.Tensor([M, topk], T.float32),
        entropy: T.Tensor([M], T.float32),
        lse: T.Tensor([M], T.float32),
        mean_logits: T.Tensor([M], T.float32),
    ):
        with T.Kernel(T.ceildiv(M, BLOCK_M), threads=num_threads) as bx:
            rank_max = T.alloc_fragment([BLOCK_M], T.float32)
            rank_sum = T.alloc_fragment([BLOCK_M], T.float32)
            rank_weighted_sum = T.alloc_fragment([BLOCK_M], T.float32)
            split_max_values = T.alloc_fragment(
                [BLOCK_M, BLOCK_S],
                T.float32,
            )
            split_sum_values = T.alloc_fragment(
                [BLOCK_M, BLOCK_S],
                T.float32,
            )
            split_weighted_sum_values = T.alloc_fragment(
                [BLOCK_M, BLOCK_S],
                T.float32,
            )
            split_max = T.alloc_fragment([BLOCK_M], T.float32)
            split_sum = T.alloc_fragment([BLOCK_M], T.float32)
            split_weighted_sum = T.alloc_fragment([BLOCK_M], T.float32)
            new_max = T.alloc_fragment([BLOCK_M], T.float32)
            T.annotate_layout(
                {
                    split_max_values: split_layout,
                    split_sum_values: split_layout,
                    split_weighted_sum_values: split_layout,
                }
            )

            T.fill(rank_max, -T.infinity(T.float32))
            T.clear(rank_sum)
            T.clear(rank_weighted_sum)

            for split_block in T.Serial(T.ceildiv(num_splits, BLOCK_S)):
                for i, j in T.Parallel(
                    BLOCK_M,
                    BLOCK_S,
                    loop_layout=split_layout,
                ):
                    row = bx * BLOCK_M + i
                    split = split_block * BLOCK_S + j
                    is_valid = (row < M) & (split < num_splits)
                    split_max_values[i, j] = T.if_then_else(
                        is_valid,
                        partial_max[row, split],
                        -T.infinity(T.float32),
                    )
                    split_sum_values[i, j] = T.if_then_else(
                        is_valid,
                        partial_sum[row, split],
                        0.0,
                    )
                    split_weighted_sum_values[i, j] = T.if_then_else(
                        is_valid,
                        partial_weighted_sum[row, split],
                        0.0,
                    )

                T.reduce_max(split_max_values, split_max, dim=-1)
                for i in T.Parallel(BLOCK_M):
                    new_max[i] = T.max(rank_max[i], split_max[i])

                for i, j in T.Parallel(
                    BLOCK_M,
                    BLOCK_S,
                    loop_layout=split_layout,
                ):
                    coefficient = T.exp(split_max_values[i, j] - new_max[i])
                    split_sum_values[i, j] *= coefficient
                    split_weighted_sum_values[i, j] *= coefficient

                T.reduce_sum(split_sum_values, split_sum, dim=-1)
                T.reduce_sum(
                    split_weighted_sum_values,
                    split_weighted_sum,
                    dim=-1,
                )
                for i in T.Parallel(BLOCK_M):
                    rank_rescale = T.exp(rank_max[i] - new_max[i])
                    rank_sum[i] = rank_sum[i] * rank_rescale + split_sum[i]
                    rank_weighted_sum[i] = rank_weighted_sum[i] * rank_rescale + split_weighted_sum[i]
                    rank_max[i] = new_max[i]

            for i in T.Parallel(BLOCK_M):
                row = bx * BLOCK_M + i
                if row < M:
                    row_lse = rank_max[i] + T.log(rank_sum[i])
                    row_mean = rank_weighted_sum[i] / rank_sum[i]
                    lse[row] = row_lse
                    mean_logits[row] = row_mean
                    entropy[row] = row_lse - row_mean

            for i, label_idx in T.Parallel(BLOCK_M, topk):
                row = bx * BLOCK_M + i
                if row < M:
                    logprobs[row, label_idx] = target_logits[row, label_idx] - rank_max[i] - T.log(rank_sum[i])

    return linear_cross_entropy_fwd_finalize_local_kernel


@tilelang.jit
def linear_cross_entropy_fwd_prepare_reduce(
    topk: int,
    BLOCK_M=128,
    num_threads=128,
):
    """Rescale rank-local statistics to the TP-global maximum and pack them."""
    M = T.dynamic("M")

    @T.prim_func
    def linear_cross_entropy_fwd_prepare_reduce_kernel(
        local_max: T.Tensor([M], T.float32),
        global_max: T.Tensor([M], T.float32),
        local_sum: T.Tensor([M], T.float32),
        local_weighted_sum: T.Tensor([M], T.float32),
        target_logits: T.Tensor([M, topk], T.float32),
        reduced: T.Tensor([M, topk + 2], T.float32),
    ):
        with T.Kernel(T.ceildiv(M, BLOCK_M), threads=num_threads) as bx:
            for i in T.Parallel(BLOCK_M):
                if bx * BLOCK_M + i < M:
                    row = bx * BLOCK_M + i
                    scale = T.exp(local_max[row] - global_max[row])
                    reduced[row, 0] = local_sum[row] * scale
                    reduced[row, 1] = local_weighted_sum[row] * scale

            for i, label_idx in T.Parallel(BLOCK_M, topk):
                if bx * BLOCK_M + i < M:
                    row = bx * BLOCK_M + i
                    reduced[row, label_idx + 2] = target_logits[row, label_idx]

    return linear_cross_entropy_fwd_prepare_reduce_kernel


@tilelang.jit
def linear_cross_entropy_fwd_finalize(
    topk: int,
    BLOCK_M=128,
    num_threads=128,
):
    """Produce logprobs and entropy from TP-global reduced statistics."""
    M = T.dynamic("M")

    @T.prim_func
    def linear_cross_entropy_fwd_finalize_kernel(
        global_max: T.Tensor([M], T.float32),
        reduced: T.Tensor([M, topk + 2], T.float32),
        logprobs: T.Tensor([M, topk], T.float32),
        entropy: T.Tensor([M], T.float32),
        lse: T.Tensor([M], T.float32),
        mean_logits: T.Tensor([M], T.float32),
    ):
        with T.Kernel(T.ceildiv(M, BLOCK_M), threads=num_threads) as bx:
            for i in T.Parallel(BLOCK_M):
                if bx * BLOCK_M + i < M:
                    row = bx * BLOCK_M + i
                    row_lse = global_max[row] + T.log(reduced[row, 0])
                    row_mean = reduced[row, 1] / reduced[row, 0]
                    lse[row] = row_lse
                    mean_logits[row] = row_mean
                    entropy[row] = row_lse - row_mean

            for i, label_idx in T.Parallel(BLOCK_M, topk):
                if bx * BLOCK_M + i < M:
                    row = bx * BLOCK_M + i
                    row_lse = global_max[row] + T.log(reduced[row, 0])
                    logprobs[row, label_idx] = reduced[row, label_idx + 2] - row_lse

    return linear_cross_entropy_fwd_finalize_kernel


@tilelang.jit
def linear_cross_entropy_bwd_dlogits_sm100(
    N: int,
    K: int,
    topk: int,
    VOCAB_CHUNK: int,
    HAS_LOGPROBS_GRAD: bool,
    HAS_ENTROPY_GRAD: bool,
    dtype=T.bfloat16,
    BLOCK_M=128,
    BLOCK_N=256,
    BLOCK_K=64,
    num_threads=256,
    num_stages=4,
    HAS_BIAS: bool = False,
    HAS_SOFTCAP: bool = False,
):
    """Blackwell SM100 warp-specialized TMA + tcgen05 backward dlogits kernel."""
    assert VOCAB_CHUNK % BLOCK_N == 0
    M = T.dynamic("M")
    k_iters = (K + BLOCK_K - 1) // BLOCK_K
    lanes_per_row = num_threads // BLOCK_M
    topk_iters = (topk + lanes_per_row - 1) // lanes_per_row
    use_small_k = topk <= 8
    bias_size = N if HAS_BIAS else 1

    @T.prim_func
    def linear_cross_entropy_bwd_dlogits_sm100_kernel(
        hidden: T.Tensor([M, K], dtype),
        weight: T.Tensor([N, K], dtype),
        labels: T.Tensor([M, topk], T.int64),
        bias: T.Tensor([bias_size], T.float32),
        lse: T.Tensor([M], T.float32),
        mean_logits: T.Tensor([M], T.float32),
        grad_logprobs: T.Tensor([M, topk], T.float32),
        grad_logprobs_sum: T.Tensor([M], T.float32),
        grad_entropy: T.Tensor([M], T.float32),
        inv_temperature: T.float32,
        inv_softcap: T.float32,
        softcap: T.float32,
        vocab_start: T.int32,
        vocab_offset: T.int32,
        dlogits: T.Tensor([M, VOCAB_CHUNK], dtype),
    ):
        with T.Kernel(
            T.ceildiv(M, BLOCK_M),
            VOCAB_CHUNK // BLOCK_N,
            threads=num_threads,
        ) as (bx, by):
            hidden_shared = T.alloc_shared([num_stages, BLOCK_M, BLOCK_K], dtype)
            weight_shared = T.alloc_shared([num_stages, BLOCK_N, BLOCK_K], dtype)
            logits_tmem = T.alloc_tmem([BLOCK_M, BLOCK_N], T.float32)
            buf = T.alloc_fragment([BLOCK_M, BLOCK_N], T.float32)

            if not use_small_k and HAS_LOGPROBS_GRAD:
                dlogits_fp32_s = T.alloc_shared([BLOCK_M, BLOCK_N], T.float32)
            dlogits_s = T.alloc_shared([BLOCK_M, BLOCK_N], dtype)

            lse_s = T.alloc_shared([BLOCK_M], T.float32)
            mean_s = T.alloc_shared([BLOCK_M], T.float32)
            grad_ent_s = T.alloc_shared([BLOCK_M], T.float32)
            grad_lp_sum_s = T.alloc_shared([BLOCK_M], T.float32)
            if HAS_BIAS:
                bias_s = T.alloc_shared([BLOCK_N], T.float32)
            if use_small_k and HAS_LOGPROBS_GRAD:
                label_col_s = T.alloc_shared([BLOCK_M, topk], T.int64)
                grad_lp_s = T.alloc_shared([BLOCK_M, topk], T.float32)

            loaded = T.alloc_barrier([32] * num_stages)
            consumed = T.alloc_barrier([1] * num_stages)
            tmem_full = T.alloc_barrier([1])

            tx = T.get_thread_binding()
            T.use_swizzle(8)

            local_vocab_offset = vocab_offset + by * BLOCK_N
            tile_global_vocab = vocab_start + local_vocab_offset

            if tx < 32:
                for k_tile in T.Serial(k_iters):
                    stage = k_tile % num_stages
                    parity = (k_tile // num_stages) & 1
                    T.mbarrier_wait_parity(consumed[stage], parity ^ 1)
                    T.tma_copy(
                        hidden[
                            bx * BLOCK_M : (bx + 1) * BLOCK_M,
                            k_tile * BLOCK_K : (k_tile + 1) * BLOCK_K,
                        ],
                        hidden_shared[stage, :, :],
                        barrier=loaded[stage],
                    )
                    T.tma_copy(
                        weight[
                            local_vocab_offset : local_vocab_offset + BLOCK_N,
                            k_tile * BLOCK_K : (k_tile + 1) * BLOCK_K,
                        ],
                        weight_shared[stage, :, :],
                        barrier=loaded[stage],
                    )
                    T.mbarrier_arrive(loaded[stage])
            elif tx < 64:
                for k_tile in T.Serial(k_iters):
                    stage = k_tile % num_stages
                    parity = (k_tile // num_stages) & 1
                    T.mbarrier_wait_parity(loaded[stage], parity)
                    T.tcgen05_gemm(
                        hidden_shared[stage, :, :],
                        weight_shared[stage, :, :],
                        logits_tmem,
                        transpose_B=True,
                        mbar=consumed[stage],
                        clear_accum=k_tile == 0,
                    )
                T.tcgen05_mma_arrive(tmem_full)

            # Epilogue shared buffers alias input shared tiles; populate strictly after MMA completion.
            T.mbarrier_wait_parity(tmem_full, 0)

            for i in T.Parallel(BLOCK_M):
                row = bx * BLOCK_M + i
                lse_s[i] = T.if_then_else(row < M, lse[row], 0.0)
                if HAS_LOGPROBS_GRAD:
                    grad_lp_sum_s[i] = T.if_then_else(row < M, grad_logprobs_sum[row], 0.0)
                else:
                    grad_lp_sum_s[i] = 0.0
                if HAS_ENTROPY_GRAD:
                    mean_s[i] = T.if_then_else(row < M, mean_logits[row], 0.0)
                    grad_ent_s[i] = T.if_then_else(row < M, grad_entropy[row], 0.0)
                else:
                    mean_s[i] = 0.0
                    grad_ent_s[i] = 0.0

            if HAS_BIAS:
                for j in T.Parallel(BLOCK_N):
                    bias_s[j] = T.if_then_else(local_vocab_offset + j < N, bias[local_vocab_offset + j], 0.0)

            if use_small_k and HAS_LOGPROBS_GRAD:
                for i, idx in T.Parallel(BLOCK_M, topk):
                    row = bx * BLOCK_M + i
                    label_col_s[i, idx] = T.if_then_else(row < M, labels[row, idx] - tile_global_vocab, -1)
                    grad_lp_s[i, idx] = T.if_then_else(row < M, grad_logprobs[row, idx], 0.0)

            T.copy(logits_tmem, buf)

            if use_small_k or not HAS_LOGPROBS_GRAD:
                for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                    row = bx * BLOCK_M + i
                    local_vocab_id = local_vocab_offset + j
                    is_valid = (row < M) & (local_vocab_id < N)
                    raw_logit = buf[i, j] + bias_s[j] if HAS_BIAS else buf[i, j]
                    if HAS_SOFTCAP:
                        tanh_val = T.alloc_var(T.float32, init=T.tanh(raw_logit * inv_softcap))
                        logit = tanh_val * (softcap * inv_temperature)
                        dlogit_scale = (1.0 - tanh_val * tanh_val) * inv_temperature
                    else:
                        logit = raw_logit * inv_temperature
                        dlogit_scale = inv_temperature
                    prob = T.if_then_else(is_valid, T.exp(logit - lse_s[i]), 0.0)
                    grad = T.alloc_var(T.float32, init=-grad_lp_sum_s[i] * prob)
                    if HAS_ENTROPY_GRAD:
                        grad -= grad_ent_s[i] * prob * (logit - mean_s[i])
                    if use_small_k and HAS_LOGPROBS_GRAD:
                        for idx in T.unroll(topk):
                            if j == label_col_s[i, idx]:
                                grad += grad_lp_s[i, idx]
                    dlogits_s[i, j] = T.if_then_else(
                        is_valid,
                        T.cast(grad * dlogit_scale, dtype),
                        T.cast(0.0, dtype),
                    )
            else:
                for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                    row = bx * BLOCK_M + i
                    local_vocab_id = local_vocab_offset + j
                    is_valid = (row < M) & (local_vocab_id < N)
                    raw_logit = buf[i, j] + bias_s[j] if HAS_BIAS else buf[i, j]
                    if HAS_SOFTCAP:
                        tanh_val = T.alloc_var(T.float32, init=T.tanh(raw_logit * inv_softcap))
                        logit = tanh_val * (softcap * inv_temperature)
                        buf[i, j] = 1.0 - tanh_val * tanh_val
                    else:
                        logit = raw_logit * inv_temperature
                    prob = T.if_then_else(is_valid, T.exp(logit - lse_s[i]), 0.0)
                    grad = -grad_lp_sum_s[i] * prob
                    if HAS_ENTROPY_GRAD:
                        grad -= grad_ent_s[i] * prob * (logit - mean_s[i])
                    dlogits_fp32_s[i, j] = T.if_then_else(is_valid, grad, 0.0)

                for kt in T.Serial(topk_iters):
                    for i, lane in T.Parallel(BLOCK_M, lanes_per_row):
                        row = bx * BLOCK_M + i
                        idx = kt * lanes_per_row + lane
                        if (row < M) & (idx < topk):
                            col = labels[row, idx] - tile_global_vocab
                            if (col >= 0) & (col < BLOCK_N) & (local_vocab_offset + col < N):
                                T.atomic_add(dlogits_fp32_s[i, col], grad_logprobs[row, idx])

                for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                    row = bx * BLOCK_M + i
                    local_vocab_id = local_vocab_offset + j
                    is_valid = (row < M) & (local_vocab_id < N)
                    dlogit_scale = buf[i, j] * inv_temperature if HAS_SOFTCAP else inv_temperature
                    dlogits_s[i, j] = T.if_then_else(
                        is_valid,
                        T.cast(dlogits_fp32_s[i, j] * dlogit_scale, dtype),
                        T.cast(0.0, dtype),
                    )

            T.copy(dlogits_s, dlogits[bx * BLOCK_M, by * BLOCK_N])

    return linear_cross_entropy_bwd_dlogits_sm100_kernel


@tilelang.jit
def linear_cross_entropy_bwd_dlogits_sm90(
    N: int,
    K: int,
    topk: int,
    VOCAB_CHUNK: int,
    HAS_LOGPROBS_GRAD: bool,
    HAS_ENTROPY_GRAD: bool,
    dtype=T.bfloat16,
    BLOCK_M=128,
    BLOCK_N=128,
    BLOCK_K=64,
    num_threads=_SM90_NUM_THREADS,
    num_stages=3,
    HAS_BIAS: bool = False,
    HAS_SOFTCAP: bool = False,
    swizzle_panel=None,
    swizzle_order="row",
    k_pack=_SM90_K_PACK,
    gemm_policy=None,
    skip_oob_tiles=True,
    SPARSE_LABELS: bool = False,
):
    """Hopper SM90 TMA + WGMMA backward dlogits kernel.

    With ``SPARSE_LABELS`` (large topk, no softcap) the epilogue writes only the dense
    ``-(sum g) * p - g_ent * p * (logit - mean)`` term; the per-label ``+g`` one-hot term is added
    afterwards by ``linear_cross_entropy_bwd_label_scatter`` so the tile epilogue cost no longer
    depends on topk.
    """
    if gemm_policy is None:
        gemm_policy = T.GemmWarpPolicy.Square
    elif isinstance(gemm_policy, str):
        gemm_policy = getattr(T.GemmWarpPolicy, gemm_policy)
    assert VOCAB_CHUNK % BLOCK_N == 0
    if swizzle_panel is None:
        swizzle_panel = _sm90_dlogits_swizzle_panel(VOCAB_CHUNK // BLOCK_N)
    M = T.dynamic("M")
    lanes_per_row = num_threads // BLOCK_M
    topk_iters = (topk + lanes_per_row - 1) // lanes_per_row
    assert not (SPARSE_LABELS and HAS_SOFTCAP), "sparse label scatter needs a constant dlogit scale"
    # The sparse-label path uses the dense (small-topk) epilogue without the per-label compare.
    use_small_k = topk <= 8 or SPARSE_LABELS
    label_compare = HAS_LOGPROBS_GRAD and not SPARSE_LABELS
    bias_size = N if HAS_BIAS else 1

    @T.prim_func
    def linear_cross_entropy_bwd_dlogits_sm90_kernel(
        hidden: T.Tensor([M, K], dtype),
        weight: T.Tensor([N, K], dtype),
        labels: T.Tensor([M, topk], T.int64),
        bias: T.Tensor([bias_size], T.float32),
        lse: T.Tensor([M], T.float32),
        mean_logits: T.Tensor([M], T.float32),
        grad_logprobs: T.Tensor([M, topk], T.float32),
        grad_logprobs_sum: T.Tensor([M], T.float32),
        grad_entropy: T.Tensor([M], T.float32),
        inv_temperature: T.float32,
        inv_softcap: T.float32,
        softcap: T.float32,
        vocab_start: T.int32,
        vocab_offset: T.int32,
        dlogits: T.Tensor([M, VOCAB_CHUNK], dtype),
    ):
        with T.Kernel(
            T.ceildiv(M, BLOCK_M),
            VOCAB_CHUNK // BLOCK_N,
            threads=num_threads,
        ) as (bx, by):
            hidden_shared = T.alloc_shared([BLOCK_M, BLOCK_K], dtype)
            weight_shared = T.alloc_shared([BLOCK_N, BLOCK_K], dtype)
            buf = T.alloc_fragment([BLOCK_M, BLOCK_N], T.float32)

            if not use_small_k and HAS_LOGPROBS_GRAD:
                dlogits_fp32_s = T.alloc_shared([BLOCK_M, BLOCK_N], T.float32)
            dlogits_s = T.alloc_shared([BLOCK_M, BLOCK_N], dtype)

            # Per-row scalars are staged in LDS only on the large-topk path. On the small-topk
            # path they are read straight from global memory inside the epilogue so the kernel's
            # LDS footprint stays at 32 KB (GEMM tiles / dlogits_s aliased), which lets two
            # workgroups share a 64 KB gfx942 CU instead of one.
            if not use_small_k and HAS_LOGPROBS_GRAD:
                lse_s = T.alloc_shared([BLOCK_M], T.float32)
                mean_s = T.alloc_shared([BLOCK_M], T.float32)
                grad_ent_s = T.alloc_shared([BLOCK_M], T.float32)
                grad_lp_sum_s = T.alloc_shared([BLOCK_M], T.float32)
            if HAS_BIAS:
                bias_s = T.alloc_shared([BLOCK_N], T.float32)

            T.use_swizzle(swizzle_panel, order=swizzle_order)
            local_vocab_offset = vocab_offset + by * BLOCK_N
            tile_global_vocab = vocab_start + local_vocab_offset
            # Tiles lying entirely past the vocabulary (the padded tail of the last vocab chunk)
            # skip the GEMM: their dlogits columns are masked to zero below and are never read by
            # the dH/dW GEMMs, which only consume the valid columns.
            if skip_oob_tiles:
                num_k_tiles = T.if_then_else(local_vocab_offset < N, T.ceildiv(K, BLOCK_K), 0)
            else:
                num_k_tiles = T.ceildiv(K, BLOCK_K)

            T.clear(buf)
            for k_tile in T.Pipelined(num_k_tiles, num_stages=num_stages):
                T.copy(hidden[bx * BLOCK_M, k_tile * BLOCK_K], hidden_shared)
                T.copy(weight[local_vocab_offset, k_tile * BLOCK_K], weight_shared)
                T.gemm(hidden_shared, weight_shared, buf, transpose_B=True, policy=gemm_policy, k_pack=k_pack)

            if not use_small_k and HAS_LOGPROBS_GRAD:
                for i in T.Parallel(BLOCK_M):
                    row = bx * BLOCK_M + i
                    lse_s[i] = T.if_then_else(row < M, lse[row], 0.0)
                    grad_lp_sum_s[i] = T.if_then_else(row < M, grad_logprobs_sum[row], 0.0)
                    if HAS_ENTROPY_GRAD:
                        mean_s[i] = T.if_then_else(row < M, mean_logits[row], 0.0)
                        grad_ent_s[i] = T.if_then_else(row < M, grad_entropy[row], 0.0)
                    else:
                        mean_s[i] = 0.0
                        grad_ent_s[i] = 0.0

            if HAS_BIAS:
                for j in T.Parallel(BLOCK_N):
                    bias_s[j] = T.if_then_else(local_vocab_offset + j < N, bias[local_vocab_offset + j], 0.0)

            if use_small_k or not HAS_LOGPROBS_GRAD:
                for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                    row = bx * BLOCK_M + i
                    local_vocab_id = local_vocab_offset + j
                    is_valid = (row < M) & (local_vocab_id < N)
                    raw_logit = buf[i, j] + bias_s[j] if HAS_BIAS else buf[i, j]
                    if HAS_SOFTCAP:
                        tanh_val = T.alloc_var(T.float32, init=T.tanh(raw_logit * inv_softcap))
                        logit = tanh_val * (softcap * inv_temperature)
                        dlogit_scale = (1.0 - tanh_val * tanh_val) * inv_temperature
                    else:
                        logit = raw_logit * inv_temperature
                        dlogit_scale = inv_temperature
                    row_ok = row < M
                    lse_v = T.if_then_else(row_ok, lse[row], 0.0)
                    if HAS_LOGPROBS_GRAD:
                        grad_lp_sum_v = T.if_then_else(row_ok, grad_logprobs_sum[row], 0.0)
                    else:
                        grad_lp_sum_v = 0.0
                    prob = T.if_then_else(is_valid, T.exp(logit - lse_v), 0.0)
                    grad = T.alloc_var(T.float32, init=-grad_lp_sum_v * prob)
                    if HAS_ENTROPY_GRAD:
                        grad_ent_v = T.if_then_else(row_ok, grad_entropy[row], 0.0)
                        mean_v = T.if_then_else(row_ok, mean_logits[row], 0.0)
                        grad -= grad_ent_v * prob * (logit - mean_v)
                    if use_small_k and label_compare:
                        for idx in T.unroll(topk):
                            if row_ok:
                                if j == labels[row, idx] - tile_global_vocab:
                                    grad += grad_logprobs[row, idx]
                    dlogits_s[i, j] = T.if_then_else(
                        is_valid,
                        T.cast(grad * dlogit_scale, dtype),
                        T.cast(0.0, dtype),
                    )
            else:
                for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                    row = bx * BLOCK_M + i
                    local_vocab_id = local_vocab_offset + j
                    is_valid = (row < M) & (local_vocab_id < N)
                    raw_logit = buf[i, j] + bias_s[j] if HAS_BIAS else buf[i, j]
                    if HAS_SOFTCAP:
                        tanh_val = T.alloc_var(T.float32, init=T.tanh(raw_logit * inv_softcap))
                        logit = tanh_val * (softcap * inv_temperature)
                        buf[i, j] = 1.0 - tanh_val * tanh_val
                    else:
                        logit = raw_logit * inv_temperature
                    prob = T.if_then_else(is_valid, T.exp(logit - lse_s[i]), 0.0)
                    grad = -grad_lp_sum_s[i] * prob
                    if HAS_ENTROPY_GRAD:
                        grad -= grad_ent_s[i] * prob * (logit - mean_s[i])
                    dlogits_fp32_s[i, j] = T.if_then_else(is_valid, grad, 0.0)

                for kt in T.Serial(topk_iters):
                    for i, lane in T.Parallel(BLOCK_M, lanes_per_row):
                        row = bx * BLOCK_M + i
                        idx = kt * lanes_per_row + lane
                        if (row < M) & (idx < topk):
                            col = labels[row, idx] - tile_global_vocab
                            if (col >= 0) & (col < BLOCK_N) & (local_vocab_offset + col < N):
                                T.atomic_add(dlogits_fp32_s[i, col], grad_logprobs[row, idx])

                for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                    row = bx * BLOCK_M + i
                    local_vocab_id = local_vocab_offset + j
                    is_valid = (row < M) & (local_vocab_id < N)
                    dlogit_scale = buf[i, j] * inv_temperature if HAS_SOFTCAP else inv_temperature
                    dlogits_s[i, j] = T.if_then_else(
                        is_valid,
                        T.cast(dlogits_fp32_s[i, j] * dlogit_scale, dtype),
                        T.cast(0.0, dtype),
                    )

            T.copy(dlogits_s, dlogits[bx * BLOCK_M, by * BLOCK_N])

    return linear_cross_entropy_bwd_dlogits_sm90_kernel

# The dlogits epilogue's vectorized bf16 select also emits make_uint4 (HIP_vector_type); map it onto
# the native vector type that uint4 is remapped to.
_ROCM_VECTOR_COPY_PRELUDE_DLOGITS = (
    _ROCM_VECTOR_COPY_PRELUDE
    + "#define make_uint4(a, b, c, d) geak_native_uint4{(unsigned int)(a), (unsigned int)(b), (unsigned int)(c), (unsigned int)(d)}\n"
)


# gfx950 dlogits K loop: ``geak_fwd_kloop`` generalised to BLOCK_K 32 or 64 (same accumulator
# layout, ``_rocm_fwd_kloop_acc_layout``). With BLOCK_K=32 the two LDS stages take 64 KB, so two
# 512-thread CTAs (229 VGPRs, 2 waves/SIMD each) share a CU and one CTA's epilogue (exp + dlogits
# store) runs under the other's MFMAs. Rows are BK * 2 bytes; the 16-B chunk c of row r is stored at
# c ^ swz(r) (BK=64: (r & 7) ^ ((r >> 3) & 1), BK=32: (r >> 2) & 3), conflict-free for ds_read_b128.
_ROCM_DLOGITS_KLOOP_PRELUDE = r"""
typedef __bf16 geak_dl_bf16x8 __attribute__((ext_vector_type(8)));
typedef float geak_dl_f32x16 __attribute__((ext_vector_type(16)));
#define GEAK_DL_AS3(p) ((__attribute__((address_space(3))) void*)(p))
#define GEAK_DL_AS1(p) ((__attribute__((address_space(1))) void*)(p))

// Native float -> bf16 (v_cvt_pk_bf16_f32 on gfx950, round-to-nearest-even like hip_bfloat16's
// software conversion, which costs ~6 VALU ops per element).
__device__ __forceinline__ hip_bfloat16 geak_dl_f2bf(float x) {
  hip_bfloat16 r;
  r.data = __builtin_bit_cast(unsigned short, (__bf16)x);
  return r;
}

template <int BK>
__device__ __forceinline__ int geak_dl_swizzle(int r) {
  if constexpr (BK == 64) return (r & 7) ^ ((r >> 3) & 1);
  else return (r >> 2) & 3;
}

template <int N_>
__device__ __forceinline__ void geak_dl_wait_vmcnt() {
  __builtin_amdgcn_s_waitcnt((N_ & 15) | (7 << 4) | (15 << 8) | ((N_ >> 4) << 14));
}

template <int K, int BK, int STAGES, int WN, int NW, int DS_PER_MFMA>
__device__ __forceinline__ void geak_dl_kloop(const void* hidden_v, const void* weight_v, void* smem_v,
                                              float* acc_out, int M, int N, int bx, int by) {
  constexpr int BM = 256, BN = 256, KT = K / BK;
  constexpr int RB = BK * 2, CPR = RB / 16, RPI = 64 / CPR;  // chunks per row, rows per DMA instr
  constexpr int NI = BM / RPI / NW;
  constexpr int ABYTES = BM * RB, STAGE = (BM + BN) * RB, NSUB = BK / 16, IPT = 2 * NI;
  constexpr int WM = NW / WN, TM = BM / WM / 32, TN = BN / WN / 32, NB = TM * TN;
  static_assert(K % BK == 0 && STAGES >= 2 && NI >= 1 && (BK == 32 || BK == 64), "unsupported geak_dl_kloop config");
  const __bf16* hidden = (const __bf16*)hidden_v + (long)bx * BM * K;
  const __bf16* weight = (const __bf16*)weight_v + (long)by * BN * K;
  const int mlim = M - 1 - bx * BM, nlim = N - 1 - by * BN;
  char* smem = (char*)smem_v;
  const int lane = threadIdx.x & 63;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
  const int wm = wave / WN, wn = wave % WN;
  int aoff[NI], boff[NI];
#pragma unroll
  for (int i = 0; i < NI; ++i) {
    const int r = (i * NW + wave) * RPI + lane / CPR;
    const int c = (lane % CPR) ^ geak_dl_swizzle<BK>(r);
    aoff[i] = min(r, mlim) * K + c * 8;
    boff[i] = min(r, nlim) * K + c * 8;
  }
  const int dma_off = wave * 1024;
  const int y = (lane >> 5) ^ geak_dl_swizzle<BK>(lane & 31);
  const int rd_row = (lane & 31) * RB;
  geak_dl_f32x16 c[NB];
#pragma unroll
  for (int j = 0; j < NB; ++j) c[j] = (geak_dl_f32x16){};

  auto dma = [&](int kt, int st) {
    char* base = smem + st * STAGE + dma_off;
    const __bf16* ha = hidden + kt * BK;
    const __bf16* wb = weight + kt * BK;
#pragma unroll
    for (int i = 0; i < NI; ++i)
      __builtin_amdgcn_global_load_lds(GEAK_DL_AS1(ha + aoff[i]), GEAK_DL_AS3(base + i * NW * 1024), 16, 0, 0);
#pragma unroll
    for (int i = 0; i < NI; ++i)
      __builtin_amdgcn_global_load_lds(GEAK_DL_AS1(wb + boff[i]), GEAK_DL_AS3(base + ABYTES + i * NW * 1024), 16, 0, 0);
  };
  auto rd = [&](int st, int s, geak_dl_bf16x8* a, geak_dl_bf16x8* b) {
    const char* base = smem + st * STAGE + rd_row + (((2 * s) ^ y) << 4);
#pragma unroll
    for (int t = 0; t < TM; ++t) a[t] = *(const geak_dl_bf16x8*)(base + (wm * TM + t) * 32 * RB);
#pragma unroll
    for (int j = 0; j < TN; ++j) b[j] = *(const geak_dl_bf16x8*)(base + ABYTES + (wn * TN + j) * 32 * RB);
  };
  auto mm = [&](const geak_dl_bf16x8* a, const geak_dl_bf16x8* b) {
#pragma unroll
    for (int t = 0; t < TM; ++t)
#pragma unroll
      for (int j = 0; j < TN; ++j)
        c[t * TN + j] = __builtin_amdgcn_mfma_f32_32x32x16_bf16(b[j], a[t], c[t * TN + j], 0, 0, 0);
  };

  geak_dl_bf16x8 fa[2][TM], fb[2][TN];
#pragma unroll
  for (int t = 0; t < STAGES; ++t) dma(t < KT ? t : KT - 1, t);
  geak_dl_wait_vmcnt<(STAGES - 1) * IPT>();
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
  rd(0, 0, fa[0], fb[0]);
  int st = 0;
  for (int kt = 0; kt < KT - 1; ++kt) {
#pragma unroll
    for (int s = 0; s < NSUB; ++s) {
      if (s < NSUB - 1) {
        rd(st, s + 1, fa[(s + 1) & 1], fb[(s + 1) & 1]);
      } else {
        geak_dl_wait_vmcnt<(STAGES - 2) * IPT>();
        __builtin_amdgcn_s_waitcnt(0xc07f);  // lgkmcnt(0)
        __builtin_amdgcn_s_barrier();
        asm volatile("" ::: "memory");
        const int nst = (st + 1 == STAGES) ? 0 : st + 1;
        rd(nst, 0, fa[(s + 1) & 1], fb[(s + 1) & 1]);
        dma(min(kt + STAGES, KT - 1), st);
        st = nst;
      }
      mm(fa[s & 1], fb[s & 1]);
#pragma unroll
      for (int g = 0; g < NB; ++g) {
        __builtin_amdgcn_sched_group_barrier(0x008, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, DS_PER_MFMA, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
      }
    }
  }
#pragma unroll
  for (int s = 0; s < NSUB; ++s) {
    if (s < NSUB - 1) rd(st, s + 1, fa[(s + 1) & 1], fb[(s + 1) & 1]);
    mm(fa[s & 1], fb[s & 1]);
  }
#pragma unroll
  for (int j = 0; j < NB; ++j)
#pragma unroll
    for (int q = 0; q < 16; ++q) acc_out[j * 16 + q] = c[j][q];
}
"""


@tilelang.jit(pass_configs={"tl.disable_thread_storage_sync": True})
def linear_cross_entropy_bwd_dlogits_sm90_rocm_prefetch(
    N: int,
    K: int,
    topk: int,
    VOCAB_CHUNK: int,
    HAS_LOGPROBS_GRAD: bool,
    HAS_ENTROPY_GRAD: bool,
    dtype=T.bfloat16,
    BLOCK_M=256,
    BLOCK_N=128,
    BLOCK_K=64,
    num_threads=1024,
    HAS_BIAS: bool = False,
    HAS_SOFTCAP: bool = False,
    swizzle_panel=None,
    swizzle_order="row",
    k_pack=2,
    gemm_policy=None,
    SPARSE_LABELS: bool = False,
    lds_epilogue: bool = True,
    double_buffer: bool = False,
    mfma_prio: int = 0,
    hip_kloop: bool = False,
    kloop_waves_n: int = 2,
    kloop_stages: int = 2,
    kloop_ds_per_mfma: int = 2,
    fast_epilogue: bool = False,
):
    """ROCm (gfx950) dlogits recompute with the register-staged K prefetch of
    ``linear_cross_entropy_fwd_mainloop_sm90_rocm_prefetch``.

    Same semantics as ``linear_cross_entropy_bwd_dlogits_sm90`` restricted to the dense epilogue
    (topk <= 8 label compare, SPARSE_LABELS, or no logprobs grad). Requires ``K % BLOCK_K == 0``.
    Rows past M and vocab rows past N are clamped instead of predicated (their dlogits are masked
    to zero), so the global loads stay unconditional.
    """
    if HAS_SOFTCAP and hip_kloop and num_threads == _SM90_BWD_ROCM_PREFETCH_KWARGS["num_threads"]:
        num_threads = _SM90_BWD_ROCM_PREFETCH_SOFTCAP_KWARGS["num_threads"]
        swizzle_panel = _SM90_BWD_ROCM_PREFETCH_SOFTCAP_KWARGS["swizzle_panel"]
        hip_kloop = _SM90_BWD_ROCM_PREFETCH_SOFTCAP_KWARGS["hip_kloop"]
        fast_epilogue = _SM90_BWD_ROCM_PREFETCH_SOFTCAP_KWARGS["fast_epilogue"]
    if gemm_policy is None:
        gemm_policy = T.GemmWarpPolicy.FullRow
    elif isinstance(gemm_policy, str):
        gemm_policy = getattr(T.GemmWarpPolicy, gemm_policy)
    elif isinstance(gemm_policy, int):
        gemm_policy = T.GemmWarpPolicy(gemm_policy)
    assert VOCAB_CHUNK % BLOCK_N == 0
    assert K % BLOCK_K == 0
    assert not (SPARSE_LABELS and HAS_SOFTCAP), "sparse label scatter needs a constant dlogit scale"
    assert topk <= 8 or SPARSE_LABELS or not HAS_LOGPROBS_GRAD, "dense epilogue only"
    assert not double_buffer or (K // BLOCK_K) % 2 == 0
    if swizzle_panel is None:
        swizzle_panel = _sm90_dlogits_swizzle_panel(VOCAB_CHUNK // BLOCK_N)
    M = T.dynamic("M")
    k_iters = K // BLOCK_K
    label_compare = HAS_LOGPROBS_GRAD and not SPARSE_LABELS
    bias_size = N if HAS_BIAS else 1
    # With ``hip_kloop`` the K loop is the forward's hand-written ``geak_fwd_kloop`` (LDS DMA double
    # buffer + v_mfma_f32_32x32x16_bf16); the weight operand starts at this chunk's first vocab row.
    use_hip_kloop = bool(hip_kloop) and (BLOCK_M, BLOCK_N) == (256, 256) and BLOCK_K in (32, 64)
    prelude = _ROCM_VECTOR_COPY_PRELUDE_DLOGITS + (_ROCM_DLOGITS_KLOOP_PRELUDE if use_hip_kloop else "")
    # Branch-free epilogue with exp2 (v_exp_f32), per-row folded constants and native bf16 conversion.
    fast_epi = bool(fast_epilogue) and use_hip_kloop and not lds_epilogue
    LOG2E = 1.4426950408889634
    kloop_call = (
        f"geak_dl_kloop<{K}, {BLOCK_K}, {kloop_stages}, {kloop_waves_n}, {num_threads // 64}, {kloop_ds_per_mfma}>"
    )

    @T.prim_func
    def linear_cross_entropy_bwd_dlogits_sm90_rocm_prefetch_kernel(
        hidden: T.Tensor([M, K], dtype),
        weight: T.Tensor([N, K], dtype),
        labels: T.Tensor([M, topk], T.int64),
        bias: T.Tensor([bias_size], T.float32),
        lse: T.Tensor([M], T.float32),
        mean_logits: T.Tensor([M], T.float32),
        grad_logprobs: T.Tensor([M, topk], T.float32),
        grad_logprobs_sum: T.Tensor([M], T.float32),
        grad_entropy: T.Tensor([M], T.float32),
        inv_temperature: T.float32,
        inv_softcap: T.float32,
        softcap: T.float32,
        vocab_start: T.int32,
        vocab_offset: T.int32,
        dlogits: T.Tensor([M, VOCAB_CHUNK], dtype),
    ):
        with T.Kernel(
            T.ceildiv(M, BLOCK_M),
            VOCAB_CHUNK // BLOCK_N,
            threads=num_threads,
            prelude=prelude,
        ) as (bx, by):
            if use_hip_kloop:
                operands = T.alloc_shared([kloop_stages * (BLOCK_M + BLOCK_N), BLOCK_K], dtype)
            else:
                hidden_shared = T.alloc_shared([BLOCK_M, BLOCK_K], dtype)
                weight_shared = T.alloc_shared([BLOCK_N, BLOCK_K], dtype)
                hidden_reg = T.alloc_fragment([BLOCK_M, BLOCK_K], dtype)
                weight_reg = T.alloc_fragment([BLOCK_N, BLOCK_K], dtype)
            if double_buffer and not use_hip_kloop:
                hidden_shared_1 = T.alloc_shared([BLOCK_M, BLOCK_K], dtype)
                weight_shared_1 = T.alloc_shared([BLOCK_N, BLOCK_K], dtype)
            buf = T.alloc_fragment([BLOCK_M, BLOCK_N], T.float32)
            if lds_epilogue:
                dlogits_s = T.alloc_shared([BLOCK_M, BLOCK_N], dtype)
            else:
                dlogits_f = T.alloc_fragment([BLOCK_M, BLOCK_N], dtype)
            if HAS_BIAS:
                bias_s = T.alloc_shared([BLOCK_N], T.float32)

            T.use_swizzle(swizzle_panel, order=swizzle_order)
            local_vocab_offset = vocab_offset + by * BLOCK_N
            tile_global_vocab = vocab_start + local_vocab_offset

            if use_hip_kloop:
                acc_layout = _rocm_fwd_kloop_acc_layout(BLOCK_M, BLOCK_N, num_threads, kloop_waves_n)
                T.annotate_layout({buf: acc_layout})
                # Writes every accumulator element of this thread (zero-initialised inside). Weight
                # rows past N are clamped to N - 1 inside the loop (their dlogits are masked below).
                T.call_extern(
                    "handle",
                    kloop_call,
                    T.address_of(hidden[0, 0]),
                    T.address_of(weight[vocab_offset, 0]),
                    T.address_of(operands[0, 0]),
                    T.address_of(buf[0, 0]),
                    M,
                    N - vocab_offset,
                    bx,
                    by,
                )
            else:
                T.clear(buf)
                for i, k in T.Parallel(BLOCK_M, BLOCK_K):
                    hidden_reg[i, k] = hidden[T.min(bx * BLOCK_M + i, M - 1), k]
                for j, k in T.Parallel(BLOCK_N, BLOCK_K):
                    weight_reg[j, k] = weight[T.max(T.min(local_vocab_offset + j, N - 1), 0), k]
            if use_hip_kloop:
                pass
            elif double_buffer:
                # Two LDS stages, one barrier per K tile: tile k's MFMAs read one stage while the
                # registers holding tile k+1 are written to the other; the global loads of tile k+2
                # are issued right after the barrier and complete underneath tile k+1's MFMAs.
                T.copy(hidden_reg, hidden_shared)
                T.copy(weight_reg, weight_shared)
                T.sync_threads()
                for i, k in T.Parallel(BLOCK_M, BLOCK_K):
                    hidden_reg[i, k] = hidden[T.min(bx * BLOCK_M + i, M - 1), T.min(1, k_iters - 1) * BLOCK_K + k]
                for j, k in T.Parallel(BLOCK_N, BLOCK_K):
                    weight_reg[j, k] = weight[T.max(T.min(local_vocab_offset + j, N - 1), 0), T.min(1, k_iters - 1) * BLOCK_K + k]
                T.call_extern("handle", "__builtin_amdgcn_sched_barrier", 0)
                for k_pair in T.Serial(k_iters // 2):
                    T.gemm(hidden_shared, weight_shared, buf, transpose_B=True, policy=gemm_policy, k_pack=k_pack)
                    T.copy(hidden_reg, hidden_shared_1)
                    T.copy(weight_reg, weight_shared_1)
                    T.sync_threads()
                    next_k0 = T.min(k_pair * 2 + 2, k_iters - 1)
                    for i, k in T.Parallel(BLOCK_M, BLOCK_K):
                        hidden_reg[i, k] = hidden[T.min(bx * BLOCK_M + i, M - 1), next_k0 * BLOCK_K + k]
                    for j, k in T.Parallel(BLOCK_N, BLOCK_K):
                        weight_reg[j, k] = weight[T.max(T.min(local_vocab_offset + j, N - 1), 0), next_k0 * BLOCK_K + k]
                    T.call_extern("handle", "__builtin_amdgcn_sched_barrier", 0)
                    T.gemm(hidden_shared_1, weight_shared_1, buf, transpose_B=True, policy=gemm_policy, k_pack=k_pack)
                    T.copy(hidden_reg, hidden_shared)
                    T.copy(weight_reg, weight_shared)
                    T.sync_threads()
                    next_k1 = T.min(k_pair * 2 + 3, k_iters - 1)
                    for i, k in T.Parallel(BLOCK_M, BLOCK_K):
                        hidden_reg[i, k] = hidden[T.min(bx * BLOCK_M + i, M - 1), next_k1 * BLOCK_K + k]
                    for j, k in T.Parallel(BLOCK_N, BLOCK_K):
                        weight_reg[j, k] = weight[T.max(T.min(local_vocab_offset + j, N - 1), 0), next_k1 * BLOCK_K + k]
                    T.call_extern("handle", "__builtin_amdgcn_sched_barrier", 0)
            else:
                for k_tile in T.Serial(k_iters):
                    T.call_extern("handle", "tl::wave_barrier")
                    T.copy(hidden_reg, hidden_shared)
                    T.copy(weight_reg, weight_shared)
                    T.sync_threads()
                    next_k = T.min(k_tile + 1, k_iters - 1)
                    for i, k in T.Parallel(BLOCK_M, BLOCK_K):
                        hidden_reg[i, k] = hidden[T.min(bx * BLOCK_M + i, M - 1), next_k * BLOCK_K + k]
                    for j, k in T.Parallel(BLOCK_N, BLOCK_K):
                        weight_reg[j, k] = weight[T.max(T.min(local_vocab_offset + j, N - 1), 0), next_k * BLOCK_K + k]
                    T.call_extern("handle", "__builtin_amdgcn_sched_barrier", 0)
                    if mfma_prio:
                        T.call_extern("handle", "__builtin_amdgcn_s_setprio", mfma_prio)
                    T.gemm(hidden_shared, weight_shared, buf, transpose_B=True, policy=gemm_policy, k_pack=k_pack)
                    if mfma_prio:
                        T.call_extern("handle", "__builtin_amdgcn_s_setprio", 0)
            # The epilogue tile aliases the operand tiles.
            T.sync_threads()

            if HAS_BIAS:
                for j in T.Parallel(BLOCK_N):
                    bias_s[j] = T.if_then_else(local_vocab_offset + j < N, bias[local_vocab_offset + j], 0.0)
                T.sync_threads()

            # Per-row scalars are loaded once into row fragments that follow the accumulator's
            # row layout, so the 2-D epilogue body is only exp + FMAs (a 128-iteration body that
            # re-derives row addresses is not fully unrolled and pushes the accumulator to scratch).
            if fast_epi:
                # prob = exp2(logit * log2e - lse * log2e); grad = prob * (a + b * logit) with
                # a = -sum(dlogprobs) + dent * mean and b = -dent (entropy term expanded per row).
                lse2_f = T.alloc_fragment([BLOCK_M], T.float32)
                a_f = T.alloc_fragment([BLOCK_M], T.float32)
                if HAS_ENTROPY_GRAD:
                    b_f = T.alloc_fragment([BLOCK_M], T.float32)
                if label_compare and topk == 1:
                    label_f = T.alloc_fragment([BLOCK_M], T.int32)
                    glp_f = T.alloc_fragment([BLOCK_M], T.float32)
                for i in T.Parallel(BLOCK_M):
                    row = T.min(bx * BLOCK_M + i, M - 1)
                    lse2_f[i] = lse[row] * LOG2E
                    coef = -grad_logprobs_sum[row] if HAS_LOGPROBS_GRAD else 0.0
                    if HAS_ENTROPY_GRAD:
                        a_f[i] = coef + grad_entropy[row] * mean_logits[row]
                        b_f[i] = -grad_entropy[row]
                    else:
                        a_f[i] = coef
                    if label_compare and topk == 1:
                        label_f[i] = T.cast(labels[row, 0] - tile_global_vocab, T.int32)
                        glp_f[i] = grad_logprobs[row, 0]
                for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                    row = bx * BLOCK_M + i
                    is_valid = (row < M) & (local_vocab_offset + j < N)
                    raw_logit = buf[i, j] + bias_s[j] if HAS_BIAS else buf[i, j]
                    if HAS_SOFTCAP:
                        tanh_val = T.alloc_var(T.float32, init=T.tanh(raw_logit * inv_softcap))
                        logit = T.alloc_var(T.float32, init=tanh_val * (softcap * inv_temperature))
                        dlogit_scale = (1.0 - tanh_val * tanh_val) * inv_temperature
                    else:
                        logit = T.alloc_var(T.float32, init=raw_logit * inv_temperature)
                        dlogit_scale = inv_temperature
                    prob = T.call_extern("float32", "__builtin_amdgcn_exp2f", logit * LOG2E - lse2_f[i])
                    if HAS_ENTROPY_GRAD:
                        grad = T.alloc_var(T.float32, init=prob * (a_f[i] + b_f[i] * logit))
                    else:
                        grad = T.alloc_var(T.float32, init=prob * a_f[i])
                    if label_compare and topk == 1:
                        grad += T.if_then_else(j == label_f[i], glp_f[i], 0.0)
                    elif label_compare:
                        for idx in T.unroll(topk):
                            crow = T.min(row, M - 1)
                            grad += T.if_then_else(
                                j == labels[crow, idx] - tile_global_vocab, grad_logprobs[crow, idx], 0.0
                            )
                    dlogits_f[i, j] = T.call_extern(
                        "bfloat16", "geak_dl_f2bf", T.if_then_else(is_valid, grad * dlogit_scale, 0.0)
                    )
                T.copy(dlogits_f, dlogits[bx * BLOCK_M, by * BLOCK_N])
            else:
                lse_f = T.alloc_fragment([BLOCK_M], T.float32)
                coef_f = T.alloc_fragment([BLOCK_M], T.float32)
                if HAS_ENTROPY_GRAD:
                    ent_f = T.alloc_fragment([BLOCK_M], T.float32)
                    mean_f = T.alloc_fragment([BLOCK_M], T.float32)
                if label_compare and topk == 1:
                    label_f = T.alloc_fragment([BLOCK_M], T.int32)
                    glp_f = T.alloc_fragment([BLOCK_M], T.float32)
                for i in T.Parallel(BLOCK_M):
                    row = T.min(bx * BLOCK_M + i, M - 1)
                    lse_f[i] = lse[row]
                    if HAS_LOGPROBS_GRAD:
                        coef_f[i] = -grad_logprobs_sum[row]
                    else:
                        coef_f[i] = 0.0
                    if HAS_ENTROPY_GRAD:
                        ent_f[i] = grad_entropy[row]
                        mean_f[i] = mean_logits[row]
                    if label_compare and topk == 1:
                        label_f[i] = T.cast(labels[row, 0] - tile_global_vocab, T.int32)
                        glp_f[i] = grad_logprobs[row, 0]

                for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                    row = bx * BLOCK_M + i
                    local_vocab_id = local_vocab_offset + j
                    is_valid = (row < M) & (local_vocab_id < N)
                    raw_logit = buf[i, j] + bias_s[j] if HAS_BIAS else buf[i, j]
                    if HAS_SOFTCAP:
                        tanh_val = T.alloc_var(T.float32, init=T.tanh(raw_logit * inv_softcap))
                        logit = tanh_val * (softcap * inv_temperature)
                        dlogit_scale = (1.0 - tanh_val * tanh_val) * inv_temperature
                    else:
                        logit = raw_logit * inv_temperature
                        dlogit_scale = inv_temperature
                    prob = T.exp(logit - lse_f[i])
                    if HAS_ENTROPY_GRAD:
                        grad = T.alloc_var(T.float32, init=prob * (coef_f[i] - ent_f[i] * (logit - mean_f[i])))
                    else:
                        grad = T.alloc_var(T.float32, init=prob * coef_f[i])
                    if label_compare and topk == 1:
                        if j == label_f[i]:
                            grad += glp_f[i]
                    elif label_compare:
                        for idx in T.unroll(topk):
                            if row < M:
                                if j == labels[row, idx] - tile_global_vocab:
                                    grad += grad_logprobs[row, idx]
                    if lds_epilogue:
                        dlogits_s[i, j] = T.if_then_else(
                            is_valid, T.cast(grad * dlogit_scale, dtype), T.cast(0.0, dtype)
                        )
                    else:
                        dlogits_f[i, j] = T.if_then_else(
                            is_valid, T.cast(grad * dlogit_scale, dtype), T.cast(0.0, dtype)
                        )
                if lds_epilogue:
                    T.sync_threads()
                    T.copy(dlogits_s, dlogits[bx * BLOCK_M, by * BLOCK_N])
                else:
                    T.copy(dlogits_f, dlogits[bx * BLOCK_M, by * BLOCK_N])

    return linear_cross_entropy_bwd_dlogits_sm90_rocm_prefetch_kernel


@tilelang.jit
def linear_cross_entropy_bwd_label_scatter(
    topk: int,
    VOCAB_CHUNK: int,
    NUM_PTRS: int,
    dtype=T.bfloat16,
    num_threads=256,
):
    """Add the one-hot ``+g`` label term into a bf16 dlogits chunk.

    ``sorted_labels`` holds each row's local label ids sorted ascending (``sorted_grads`` permuted
    alongside) and ``chunk_ptr[row, c]`` is the first position whose label is >= the start of
    vocab chunk ``c``. One thread owns one row and walks only the labels that fall inside the chunk
    serially, so duplicate labels accumulate without atomics.
    """
    M = T.dynamic("M")

    @T.prim_func
    def linear_cross_entropy_bwd_label_scatter_kernel(
        sorted_labels: T.Tensor([M, topk], T.int64),
        sorted_grads: T.Tensor([M, topk], T.float32),
        chunk_ptr: T.Tensor([M, NUM_PTRS], T.int32),
        chunk_idx: T.int32,
        vocab_offset: T.int32,
        inv_temperature: T.float32,
        dlogits: T.Tensor([M, VOCAB_CHUNK], dtype),
    ):
        with T.Kernel(T.ceildiv(M, num_threads), threads=num_threads) as bx:
            tx = T.get_thread_binding()
            row = bx * num_threads + tx
            if row < M:
                begin = chunk_ptr[row, chunk_idx]
                end = chunk_ptr[row, chunk_idx + 1]
                for j in T.serial(end - begin):
                    pos = begin + j
                    col = T.cast(sorted_labels[row, pos] - T.cast(vocab_offset, T.int64), T.int32)
                    dlogits[row, col] = T.cast(
                        T.cast(dlogits[row, col], T.float32) + sorted_grads[row, pos] * inv_temperature,
                        dtype,
                    )

    return linear_cross_entropy_bwd_label_scatter_kernel


@tilelang.jit
def linear_cross_entropy_bwd_dlogits(
    N: int,
    K: int,
    topk: int,
    VOCAB_CHUNK: int,
    HAS_LOGPROBS_GRAD: bool,
    HAS_ENTROPY_GRAD: bool,
    dtype=T.bfloat16,
    BLOCK_M=64,
    BLOCK_N=128,
    BLOCK_K=64,
    num_threads=128,
    num_stages=2,
    min_blocks_per_sm=1,
    HAS_BIAS: bool = False,
    HAS_SOFTCAP: bool = False,
):
    """Recompute one vocabulary chunk and produce its dlogits (generic CUDA fallback)."""
    assert VOCAB_CHUNK % BLOCK_N == 0
    M = T.dynamic("M")
    lanes_per_row = max(1, num_threads // BLOCK_M)
    topk_iters = (topk + lanes_per_row - 1) // lanes_per_row
    use_small_k = topk <= 8
    bias_size = N if HAS_BIAS else 1

    @T.prim_func
    def linear_cross_entropy_bwd_dlogits_kernel(
        hidden: T.Tensor([M, K], dtype),
        weight: T.Tensor([N, K], dtype),
        labels: T.Tensor([M, topk], T.int64),
        bias: T.Tensor([bias_size], T.float32),
        lse: T.Tensor([M], T.float32),
        mean_logits: T.Tensor([M], T.float32),
        grad_logprobs: T.Tensor([M, topk], T.float32),
        grad_entropy: T.Tensor([M], T.float32),
        inv_temperature: T.float32,
        inv_softcap: T.float32,
        softcap: T.float32,
        vocab_start: T.int32,
        vocab_offset: T.int32,
        dlogits: T.Tensor([M, VOCAB_CHUNK], dtype),
    ):
        with T.Kernel(
            T.ceildiv(M, BLOCK_M),
            T.ceildiv(VOCAB_CHUNK, BLOCK_N),
            threads=num_threads,
        ) as (bx, by):
            T.annotate_min_blocks_per_sm(min_blocks_per_sm)
            hidden_shared = T.alloc_shared([BLOCK_M, BLOCK_K], dtype)
            weight_shared = T.alloc_shared([BLOCK_N, BLOCK_K], dtype)
            buf = T.alloc_fragment([BLOCK_M, BLOCK_N], T.float32)

            if not use_small_k and HAS_LOGPROBS_GRAD:
                dlogits_fp32_s = T.alloc_shared([BLOCK_M, BLOCK_N], T.float32)

            lse_s = T.alloc_shared([BLOCK_M], T.float32)
            mean_s = T.alloc_shared([BLOCK_M], T.float32)
            grad_ent_s = T.alloc_shared([BLOCK_M], T.float32)
            grad_lp_sum_s = T.alloc_shared([BLOCK_M], T.float32)
            if HAS_BIAS:
                bias_s = T.alloc_shared([BLOCK_N], T.float32)
            if use_small_k and HAS_LOGPROBS_GRAD:
                label_col_s = T.alloc_shared([BLOCK_M, topk], T.int64)
                grad_lp_s = T.alloc_shared([BLOCK_M, topk], T.float32)

            local_vocab_offset = vocab_offset + by * BLOCK_N
            tile_global_vocab = vocab_start + local_vocab_offset

            T.clear(buf)
            for k_tile in T.Pipelined(T.ceildiv(K, BLOCK_K), num_stages=num_stages):
                for i, k in T.Parallel(BLOCK_M, BLOCK_K):
                    hidden_shared[i, k] = T.if_then_else(
                        (bx * BLOCK_M + i < M) & (k_tile * BLOCK_K + k < K),
                        hidden[bx * BLOCK_M + i, k_tile * BLOCK_K + k],
                        0,
                    )
                for j, k in T.Parallel(BLOCK_N, BLOCK_K):
                    weight_shared[j, k] = T.if_then_else(
                        (local_vocab_offset + j < N) & (k_tile * BLOCK_K + k < K),
                        weight[local_vocab_offset + j, k_tile * BLOCK_K + k],
                        0,
                    )
                T.gemm(hidden_shared, weight_shared, buf, transpose_B=True)

            for i in T.Parallel(BLOCK_M):
                row = bx * BLOCK_M + i
                lse_s[i] = T.if_then_else(row < M, lse[row], 0.0)
                grad_lp_sum_s[i] = 0.0
                if HAS_ENTROPY_GRAD:
                    mean_s[i] = T.if_then_else(row < M, mean_logits[row], 0.0)
                    grad_ent_s[i] = T.if_then_else(row < M, grad_entropy[row], 0.0)
                else:
                    mean_s[i] = 0.0
                    grad_ent_s[i] = 0.0

            if HAS_BIAS:
                for j in T.Parallel(BLOCK_N):
                    bias_s[j] = T.if_then_else(local_vocab_offset + j < N, bias[local_vocab_offset + j], 0.0)

            if use_small_k and HAS_LOGPROBS_GRAD:
                for i, idx in T.Parallel(BLOCK_M, topk):
                    row = bx * BLOCK_M + i
                    label_col_s[i, idx] = T.if_then_else(row < M, labels[row, idx] - tile_global_vocab, -1)
                    grad_lp_s[i, idx] = T.if_then_else(row < M, grad_logprobs[row, idx], 0.0)
                for i in T.Parallel(BLOCK_M):
                    acc = T.alloc_var(T.float32, init=0.0)
                    for idx in T.unroll(topk):
                        acc += grad_lp_s[i, idx]
                    grad_lp_sum_s[i] = acc
            elif HAS_LOGPROBS_GRAD:
                for kt in T.Serial(topk_iters):
                    for i, lane in T.Parallel(BLOCK_M, lanes_per_row):
                        row = bx * BLOCK_M + i
                        idx = kt * lanes_per_row + lane
                        if (row < M) & (idx < topk):
                            T.atomic_add(grad_lp_sum_s[i], grad_logprobs[row, idx])

            if use_small_k or not HAS_LOGPROBS_GRAD:
                for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                    row = bx * BLOCK_M + i
                    local_vocab_id = local_vocab_offset + j
                    chunk_vocab_id = by * BLOCK_N + j
                    is_valid = (row < M) & (local_vocab_id < N)
                    raw_logit = buf[i, j] + bias_s[j] if HAS_BIAS else buf[i, j]
                    if HAS_SOFTCAP:
                        tanh_val = T.alloc_var(T.float32, init=T.tanh(raw_logit * inv_softcap))
                        logit = tanh_val * (softcap * inv_temperature)
                        dlogit_scale = (1.0 - tanh_val * tanh_val) * inv_temperature
                    else:
                        logit = raw_logit * inv_temperature
                        dlogit_scale = inv_temperature
                    prob = T.if_then_else(is_valid, T.exp(logit - lse_s[i]), 0.0)
                    grad = T.alloc_var(T.float32, init=-grad_lp_sum_s[i] * prob)
                    if HAS_ENTROPY_GRAD:
                        grad -= grad_ent_s[i] * prob * (logit - mean_s[i])
                    if use_small_k and HAS_LOGPROBS_GRAD:
                        for idx in T.unroll(topk):
                            if j == label_col_s[i, idx]:
                                grad += grad_lp_s[i, idx]
                    if row < M:
                        dlogits[row, chunk_vocab_id] = T.if_then_else(
                            is_valid,
                            T.cast(grad * dlogit_scale, dtype),
                            0,
                        )
            else:
                for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                    row = bx * BLOCK_M + i
                    local_vocab_id = local_vocab_offset + j
                    is_valid = (row < M) & (local_vocab_id < N)
                    raw_logit = buf[i, j] + bias_s[j] if HAS_BIAS else buf[i, j]
                    if HAS_SOFTCAP:
                        tanh_val = T.alloc_var(T.float32, init=T.tanh(raw_logit * inv_softcap))
                        logit = tanh_val * (softcap * inv_temperature)
                        buf[i, j] = 1.0 - tanh_val * tanh_val
                    else:
                        logit = raw_logit * inv_temperature
                    prob = T.if_then_else(is_valid, T.exp(logit - lse_s[i]), 0.0)
                    grad = -grad_lp_sum_s[i] * prob
                    if HAS_ENTROPY_GRAD:
                        grad -= grad_ent_s[i] * prob * (logit - mean_s[i])
                    dlogits_fp32_s[i, j] = T.if_then_else(is_valid, grad, 0.0)

                for kt in T.Serial(topk_iters):
                    for i, lane in T.Parallel(BLOCK_M, lanes_per_row):
                        row = bx * BLOCK_M + i
                        idx = kt * lanes_per_row + lane
                        if (row < M) & (idx < topk):
                            col = labels[row, idx] - tile_global_vocab
                            if (col >= 0) & (col < BLOCK_N) & (local_vocab_offset + col < N):
                                T.atomic_add(dlogits_fp32_s[i, col], grad_logprobs[row, idx])

                for i, j in T.Parallel(BLOCK_M, BLOCK_N):
                    row = bx * BLOCK_M + i
                    local_vocab_id = local_vocab_offset + j
                    chunk_vocab_id = by * BLOCK_N + j
                    is_valid = (row < M) & (local_vocab_id < N)
                    dlogit_scale = buf[i, j] * inv_temperature if HAS_SOFTCAP else inv_temperature
                    if row < M:
                        dlogits[row, chunk_vocab_id] = T.if_then_else(
                            is_valid,
                            T.cast(dlogits_fp32_s[i, j] * dlogit_scale, dtype),
                            0,
                        )

    return linear_cross_entropy_bwd_dlogits_kernel
