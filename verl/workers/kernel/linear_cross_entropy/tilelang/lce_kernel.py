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
import contextlib
import math
import warnings
from functools import lru_cache

import torch

from verl.utils.distributed.device import get_device_name


@lru_cache(maxsize=16)
def _get_cuda_sm_major(device_index: int) -> int:
    major, _ = torch.cuda.get_device_capability(device_index)
    return major


def _cuda_arch_tier(device: torch.device, hidden_size: int, dtype: torch.dtype) -> str:
    if device.type != "cuda" or hidden_size % 8 != 0 or dtype not in (torch.float16, torch.bfloat16):
        return "generic"
    device_index = torch.cuda.current_device() if device.index is None else device.index
    major = _get_cuda_sm_major(device_index)
    if major == 10:
        return "sm100"
    if major == 9:
        return "sm90"
    return "generic"


# On ROCm torch, the default hipBLASLt backend blocks the host for ~360 ms on every
# bf16 x bf16 -> fp32 (``out_dtype=torch.float32``) GEMM, which left the GPU ~88% idle in the
# chunked backward.  rocBLAS runs the same GEMM asynchronously (and slightly faster), so the
# fp32-accumulating dH GEMM is routed through it.  The backend preference is a host-side,
# launch-time setting; it is restored immediately after each call.
_ROCM_FP32_OUT_BLAS_BACKEND = "rocblas"
_ROCM_DW_ON_ROCBLAS = False
# MI350X (gfx950) retune with the launch params below: bwd(CE+Ent) at topk1/topk129 is
# 4096: 325 ms; 5760: 323/401; 6144: 311/403; 7168: 310/392; 7680: -/404; 8192: 314(dW 4096)/422.
# hipBLASLt picks a 256x288 dW tile at 7168 rows (no row split needed).  The MI300A notes follow.
# With the host stall gone, fewer/larger chunks help.  The vendor GEMM solution choice is very
# sensitive to the chunk width on MI300A: chunks that are an odd multiple of 128 avoid the slow
# rocBLAS dH tiles seen at 6144 (power-of-two-ish leading dimension), and hipBLASLt's dW is on its
# fast plateau up to 5760 rows (9.6 ms at 6144 vs 7.5 ms at 5760).
_ROCM_LARGE_M_VOCAB_CHUNK = 7168
# Accumulate dH in a transposed ([H, M]) fp32 buffer: rocBLAS then runs C^T += W^T . dlogits^T,
# whose Tensile solution is ~15-30% faster than the row-major [M, H] accumulate on these shapes.
_ROCM_DH_TRANSPOSED_ACCUM = True
# hipBLASLt dW (dlogits^T . hidden) is split into row blocks of at most this many vocab rows.
_ROCM_DW_MAX_ROWS = 7168
# Launch parameters for the sm90 dlogits recompute kernel on ROCm large-M chunks, passed as kwargs
# (kernel body and lce_cuda module defaults untouched).  Measured on MI350X (gfx950, 256 CUs,
# 8 XCDs; M=65536, H=5120): the module default (128x128x64 tile, 1024 threads, 3 LDS stages) runs
# at ~375 TFLOPS.  A single LDS stage with a 256-row tile reaches ~630 TFLOPS on the small-topk
# (dense) epilogue, which the SPARSE_LABELS large-topk path also uses; the per-label large-topk
# epilogue (fp32 LDS scatter tile) cannot fit BLOCK_M=256, so it uses BLOCK_K=128 / 1 stage.
# The rasterization panel is the largest multiple of the XCD count that fits the chunk's vocab tiles.
_ROCM_NUM_XCDS = 8
_ROCM_BWD_DLOGITS_KWARGS = {"BLOCK_M": 256, "num_stages": 1}
_ROCM_BWD_DLOGITS_KWARGS_LARGE_TOPK = {"BLOCK_K": 128, "num_stages": 1}


_SIDE_STREAMS: dict = {}
# Grid size of the side-stream target-logit gather (alone ~60 ms at M=65536, topk=129, H=5120;
# overlapped with the ~250 ms forward mainloop it adds ~7 ms instead of ~14 ms serialized).
_ROCM_TARGET_LOGITS_PERSISTENT_CTAS = 128
# Off on gfx950: with the faster (~112 ms) rocm_prefetch forward mainloop, the persistent side-stream
# gather adds ~32 ms (fwd 144 ms at topk=129), while the full-grid wave kernel serialized in front
# of the mainloop adds only ~15 ms (fwd 127 ms).
_ROCM_TARGET_LOGITS_SIDE_STREAM = False


def _get_side_stream(device: torch.device):
    """Per-device auxiliary stream used to overlap the target-logit gather with the mainloop."""
    index = torch.cuda.current_device() if device.index is None else device.index
    stream = _SIDE_STREAMS.get(index)
    if stream is None:
        stream = torch.cuda.Stream(device=index)
        _SIDE_STREAMS[index] = stream
    return stream


_ROCM_FUSED_TARGET_CAPTURE = True
# The gather-dot costs ~0.11 ms per label at M=65536, H=5120 (0.3 ms at topk=1, 13.9 ms at
# topk=129); the fused capture costs ~1-2 ms (LDS staging + label bucketing) regardless of topk.
_ROCM_FUSED_TARGET_CAPTURE_MIN_TOPK = 16
_ROCM_FWD_CAPTURE_BLOCK_M = 256


def _bucket_target_labels(labels, vocab_start, vocab_size, block_m, block_n, num_splits):
    """Group the flat (row, k) label indices by (row tile, vocab tile) for the fused capture.

    Returns ``offsets`` [num_row_tiles * num_splits + 1], ``entries`` [M * topk] (int32 flat
    ``row * topk + k``) and ``cols`` [M * topk] (int32 column of each entry inside its vocab tile).
    Labels outside the local vocab are put past the last bucket (their target logit stays 0, as in
    the gather kernel).
    """
    num_tokens, topk = labels.shape
    num_buckets = (num_tokens + block_m - 1) // block_m * num_splits
    local = labels - vocab_start
    valid = (local >= 0) & (local < vocab_size)
    rows = torch.arange(num_tokens, device=labels.device, dtype=torch.int32).unsqueeze(1)
    key = (rows // block_m) * num_splits + (local.clamp(0, vocab_size - 1) // block_n).to(torch.int32)
    key = torch.where(valid, key, num_buckets).reshape(-1)
    sorted_key, entries = torch.sort(key)
    bucket_ids = torch.arange(num_buckets + 1, device=labels.device, dtype=torch.int32)
    offsets = torch.searchsorted(sorted_key, bucket_ids, out_int32=True)
    cols = (local.reshape(-1).clamp(0, vocab_size - 1) % block_n).to(torch.int32)[entries]
    return offsets, entries.to(torch.int32), cols


def _is_rocm_cuda(device: torch.device) -> bool:
    return device.type == "cuda" and getattr(torch.version, "hip", None) is not None


class _PreferRocblas:
    """Temporarily prefer rocBLAS (torch's ``Cublas`` backend enum on ROCm)."""

    __slots__ = ("enabled", "prev")

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.prev = None

    def __enter__(self):
        if self.enabled:
            self.prev = torch._C._get_blas_preferred_backend()
            if self.prev != torch._C._BlasBackend.Cublas:
                with warnings.catch_warnings():
                    # Silence torch's "preferred_blas_library is experimental" notice.
                    warnings.simplefilter("ignore", UserWarning)
                    torch._C._set_blas_preferred_backend(torch._C._BlasBackend.Cublas)
            else:
                self.prev = None
        return self

    def __exit__(self, *exc):
        if self.prev is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                torch._C._set_blas_preferred_backend(self.prev)
            self.prev = None
        return False


@lru_cache(maxsize=1)
def _get_transpose_cast_kernel():
    """Triton kernel writing ``dst = src.T.to(dst.dtype)`` for a row-major 2-D ``src``.

    torch's generic strided copy takes ~10 ms for the [H, M] fp32 -> [M, H] bf16 transpose-cast
    of the transposed dH accumulator at M=65536, H=5120; a tiled kernel takes ~0.65 ms.
    Returns None when Triton is unavailable (callers fall back to torch).
    """
    try:
        import triton
        import triton.language as tl
    except Exception:  # pragma: no cover - triton is optional here
        return None

    @triton.jit
    def _transpose_cast_kernel(src, dst, R, C, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
        r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
        c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = (r[:, None] < R) & (c[None, :] < C)
        x = tl.load(src + r[:, None].to(tl.int64) * C + c[None, :], mask=mask)
        tl.store(dst + c[None, :].to(tl.int64) * R + r[:, None], x.to(dst.dtype.element_ty), mask=mask)

    def launch(src: torch.Tensor, dst: torch.Tensor):
        rows, cols = src.shape
        block_r, block_c = 128, 128
        grid = (triton.cdiv(rows, block_r), triton.cdiv(cols, block_c))
        _transpose_cast_kernel[grid](src, dst, rows, cols, BLOCK_R=block_r, BLOCK_C=block_c, num_warps=8)

    return launch


def _transposed_accum_to(accum_t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Return a contiguous ``dtype`` copy of ``accum_t`` (a ``.T`` view of a row-major buffer)."""
    base = accum_t.T
    kernel = _get_transpose_cast_kernel() if base.is_contiguous() else None
    if kernel is None:
        return accum_t.to(dtype, memory_format=torch.contiguous_format)
    out = torch.empty(accum_t.shape, dtype=dtype, device=accum_t.device)
    kernel(base, out)
    return out


def _get_backend_kernels(device_type: str):
    """Return the TileLang kernel module for an accelerator type.

    Args:
        device_type: Accelerator type, either ``"cuda"`` or ``"npu"``.

    Returns:
        The device-specific TileLang kernel module.

    Raises:
        ValueError: If the device type is unsupported.
    """
    if device_type == "cuda":
        from . import lce_cuda

        return lce_cuda
    if device_type == "npu":
        from . import lce_asc

        return lce_asc
    raise ValueError(f"Unsupported device type: {device_type}")


class LinearCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        temperature: float = 1.0,
        dist_process_group: torch.distributed.ProcessGroup = None,
        bias: torch.Tensor | None = None,
        softcap: float | None = None,
    ):
        """Forward pass.

        Args:
            hidden: hidden states of shape (..., h).
            weight: lm head weights of shape (vocab_size/tp_size, h).
            labels: target tokens of shape (...) or (..., topk).
            temperature: temperature for logits scaling.
            dist_process_group: ColumnParallelLinear process group, megatron only.
            bias: optional lm head bias of shape (vocab_size/tp_size,).
            softcap: optional positive finite logit softcapping value.

        Returns:
            logprobs: logprobs tensor matching labels.
            entropy: entropy tensor matching hidden.shape[:-1].
        """
        if isinstance(temperature, bool) or not isinstance(temperature, int | float) or temperature <= 0.0:
            raise ValueError(f"temperature must be a positive float, but got {temperature!r}")
        if softcap is not None:
            if (
                isinstance(softcap, bool)
                or not isinstance(softcap, int | float)
                or not math.isfinite(softcap)
                or softcap <= 0.0
            ):
                raise ValueError(f"softcap must be a positive finite float, but got {softcap!r}")
            softcap = float(softcap)
        if hidden.ndim < 2 or weight.ndim != 2 or hidden.shape[-1] != weight.shape[-1]:
            raise ValueError(
                "hidden and weight must have shapes [..., K] and [N, K], "
                f"got {tuple(hidden.shape)} and {tuple(weight.shape)}"
            )
        if hidden.dtype != weight.dtype:
            raise ValueError("hidden and weight must have the same dtype")
        if hidden.device.type != get_device_name() or weight.device != hidden.device or labels.device != hidden.device:
            raise ValueError("hidden, weight, and labels must be on the same accelerator device")
        if labels.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"labels must have dtype torch.int32 or torch.int64, got {labels.dtype}")
        if bias is not None:
            if not isinstance(bias, torch.Tensor):
                raise TypeError(f"bias must be a torch.Tensor or None, got {type(bias)}")
            if bias.ndim != 1 or bias.shape[0] != weight.shape[0]:
                raise ValueError(f"bias must have shape [{weight.shape[0]}], got {tuple(bias.shape)}")
            if bias.device != hidden.device:
                raise ValueError("hidden, weight, labels, and bias must be on the same accelerator device")
            if not bias.is_floating_point():
                raise ValueError(f"bias must have a floating-point dtype, got {bias.dtype}")

        temperature = float(temperature)
        has_bias = bias is not None
        has_softcap = softcap is not None
        softcap_val = softcap if has_softcap else 0.0
        inv_softcap_val = (1.0 / softcap) if has_softcap else 0.0
        bias_dtype = bias.dtype if has_bias else None
        original_hidden_shape = hidden.shape
        original_labels_shape = labels.shape
        num_tokens = hidden.numel() // hidden.shape[-1]
        valid_labels_shape = (
            original_labels_shape == original_hidden_shape[:-1]
            or (labels.ndim == hidden.ndim and original_labels_shape[:-1] == original_hidden_shape[:-1])
            or (labels.ndim == 1 and labels.numel() == num_tokens)
        )
        if not valid_labels_shape:
            raise ValueError(
                f"labels shape {tuple(original_labels_shape)} is incompatible with "
                f"hidden shape {tuple(original_hidden_shape)}"
            )

        hidden = hidden.reshape(num_tokens, hidden.shape[-1]).contiguous()
        weight = weight.contiguous()
        labels = labels.reshape(num_tokens, -1).to(torch.int64).contiguous()
        if num_tokens == 0 or weight.shape[0] == 0 or labels.shape[1] == 0:
            raise ValueError("M, N, and topk must be positive")
        bias_fp32 = (
            bias.to(torch.float32).contiguous()
            if has_bias
            else torch.empty((1,), dtype=torch.float32, device=hidden.device)
        )
        backend_kernels = _get_backend_kernels(hidden.device.type)

        tp_rank = 0 if dist_process_group is None else torch.distributed.get_rank(dist_process_group)
        tp_world_size = 1 if dist_process_group is None else torch.distributed.get_world_size(dist_process_group)
        num_tokens, hidden_size = hidden.shape
        local_vocab_size = weight.shape[0]
        vocab_start = tp_rank * local_vocab_size
        topk = labels.shape[1]

        arch_tier = _cuda_arch_tier(hidden.device, hidden_size, hidden.dtype)
        rocm_prefetch_vocab_tile = 0
        if arch_tier == "sm90":
            get_prefetch_tile = getattr(backend_kernels, "sm90_fwd_rocm_prefetch_vocab_tile", None)
            if get_prefetch_tile is not None and _is_rocm_cuda(hidden.device):
                rocm_prefetch_vocab_tile = get_prefetch_tile(hidden_size)
            vocab_per_cta = rocm_prefetch_vocab_tile or 128
        elif hidden.device.type == "cuda":
            vocab_per_cta = 1024 if local_vocab_size > 262144 else 512
        else:
            vocab_per_cta = 1024 if num_tokens >= 8192 else 512
        num_splits = (local_vocab_size + vocab_per_cta - 1) // vocab_per_cta

        partial_shape = (num_tokens, num_splits)
        partial_max = torch.empty(partial_shape, dtype=torch.float32, device=hidden.device)
        partial_sum = torch.empty_like(partial_max)
        partial_weighted_sum = torch.empty_like(partial_max)
        # Large topk on the gfx950 register-prefetch forward: capture the target logits in the
        # mainloop epilogue (each label lives in exactly one vocab tile) instead of re-reading
        # hidden and the label rows of weight in a separate gather-dot kernel.
        fuse_target_capture = (
            _ROCM_FUSED_TARGET_CAPTURE
            and arch_tier == "sm90"
            and bool(rocm_prefetch_vocab_tile)
            and topk >= _ROCM_FUSED_TARGET_CAPTURE_MIN_TOPK
            and not has_softcap
            and num_tokens * topk < 2**31
        )
        if fuse_target_capture:
            target_logits = torch.zeros((num_tokens, topk), dtype=torch.float32, device=hidden.device)
            capture_offsets, capture_entries, capture_cols = _bucket_target_labels(
                labels, vocab_start, local_vocab_size, _ROCM_FWD_CAPTURE_BLOCK_M, vocab_per_cta, num_splits
            )
        else:
            target_logits = torch.empty((num_tokens, topk), dtype=torch.float32, device=hidden.device)
            capture_offsets = capture_entries = capture_cols = torch.zeros(
                (1,), dtype=torch.int32, device=hidden.device
            )
        # Batched gather-dot (hidden row kept in registers, one wavefront per label) needs
        # 16-byte K chunks; otherwise fall back to the one-CTA-per-(row, label) kernel.
        wave_fn = getattr(backend_kernels, "linear_cross_entropy_fwd_target_logits_wave", None)
        use_wave = wave_fn is not None and hidden.device.type == "cuda" and hidden_size % 8 == 0
        # Large topk on ROCm: the memory-bound target-logit gather runs on a side stream as a small
        # persistent grid, so it trickles alongside the MFMA-bound forward mainloop (which hides
        # it) instead of serializing in front of it or crowding the mainloop off the CUs.
        side_stream = (
            _get_side_stream(hidden.device)
            if _ROCM_TARGET_LOGITS_SIDE_STREAM and use_wave and topk > 8 and _is_rocm_cuda(hidden.device)
            else None
        )
        target_logits_kwargs = dict(dtype=hidden.dtype, HAS_BIAS=has_bias, HAS_SOFTCAP=has_softcap)
        if side_stream is not None:
            target_logits_kwargs["PERSISTENT_CTAS"] = _ROCM_TARGET_LOGITS_PERSISTENT_CTAS
        target_logits_kernel = (wave_fn if use_wave else backend_kernels.linear_cross_entropy_fwd_target_logits)(
            local_vocab_size,
            hidden_size,
            topk,
            **target_logits_kwargs,
        )
        if side_stream is not None:
            main_stream = torch.cuda.current_stream(hidden.device)
            side_stream.wait_stream(main_stream)
        with torch.cuda.stream(side_stream) if side_stream is not None else contextlib.nullcontext():
            if not fuse_target_capture:
                target_logits_kernel(
                    hidden,
                    weight,
                    labels,
                    bias_fp32,
                    1.0 / temperature,
                    inv_softcap_val,
                    softcap_val,
                    vocab_start,
                    target_logits,
                )

        mainloop_extra_args = ()
        if arch_tier == "sm100":
            mainloop = backend_kernels.linear_cross_entropy_fwd_mainloop_sm100(
                local_vocab_size,
                hidden_size,
                dtype=hidden.dtype,
                VOCAB_PER_CTA=vocab_per_cta,
                HAS_BIAS=has_bias,
                HAS_SOFTCAP=has_softcap,
            )
        elif arch_tier == "sm90" and rocm_prefetch_vocab_tile:
            mainloop = backend_kernels.linear_cross_entropy_fwd_mainloop_sm90_rocm_prefetch(
                local_vocab_size,
                hidden_size,
                dtype=hidden.dtype,
                BLOCK_N=rocm_prefetch_vocab_tile,
                HAS_BIAS=has_bias,
                HAS_SOFTCAP=has_softcap,
                topk=topk,
                CAPTURE_TARGETS=fuse_target_capture,
            )
            mainloop_extra_args = (
                labels,
                capture_offsets,
                capture_entries,
                capture_cols,
                vocab_start,
                target_logits,
            )
        elif arch_tier == "sm90":
            mainloop = backend_kernels.linear_cross_entropy_fwd_mainloop_sm90(
                local_vocab_size,
                hidden_size,
                dtype=hidden.dtype,
                VOCAB_PER_CTA=vocab_per_cta,
                HAS_BIAS=has_bias,
                HAS_SOFTCAP=has_softcap,
            )
        else:
            mainloop = backend_kernels.linear_cross_entropy_fwd_mainloop(
                local_vocab_size,
                hidden_size,
                dtype=hidden.dtype,
                BLOCK_M=64,
                BLOCK_N=128 if hidden.device.type == "cuda" else 256,
                BLOCK_K=64,
                VOCAB_PER_CTA=vocab_per_cta,
                num_threads=128,
                num_stages=2,
                min_blocks_per_sm=1,
                HAS_BIAS=has_bias,
                HAS_SOFTCAP=has_softcap,
            )
        mainloop(
            hidden,
            weight,
            bias_fp32,
            1.0 / temperature,
            inv_softcap_val,
            softcap_val,
            partial_max,
            partial_sum,
            partial_weighted_sum,
            *mainloop_extra_args,
        )
        if side_stream is not None:
            main_stream.wait_stream(side_stream)

        logprobs = torch.empty_like(target_logits)
        entropy = torch.empty((num_tokens,), dtype=torch.float32, device=hidden.device)
        lse = torch.empty_like(entropy)
        mean_logits = torch.empty_like(entropy)
        if tp_world_size == 1:
            finalize_local = backend_kernels.linear_cross_entropy_fwd_finalize_local(
                num_splits,
                topk,
            )
            finalize_local(
                partial_max,
                partial_sum,
                partial_weighted_sum,
                target_logits,
                logprobs,
                entropy,
                lse,
                mean_logits,
            )
        else:
            local_max = torch.empty(
                (num_tokens,),
                dtype=torch.float32,
                device=hidden.device,
            )
            local_sum = torch.empty_like(local_max)
            local_weighted_sum = torch.empty_like(local_max)
            local_reduce = backend_kernels.linear_cross_entropy_fwd_local_reduce(num_splits)
            local_reduce(
                partial_max,
                partial_sum,
                partial_weighted_sum,
                local_max,
                local_sum,
                local_weighted_sum,
            )

            global_max = local_max.clone()
            torch.distributed.all_reduce(global_max, op=torch.distributed.ReduceOp.MAX, group=dist_process_group)

            reduced = torch.empty(
                (num_tokens, topk + 2),
                dtype=torch.float32,
                device=hidden.device,
            )
            prepare_reduce = backend_kernels.linear_cross_entropy_fwd_prepare_reduce(topk)
            prepare_reduce(
                local_max,
                global_max,
                local_sum,
                local_weighted_sum,
                target_logits,
                reduced,
            )
            torch.distributed.all_reduce(reduced, op=torch.distributed.ReduceOp.SUM, group=dist_process_group)

            finalize = backend_kernels.linear_cross_entropy_fwd_finalize(topk)
            finalize(
                global_max,
                reduced,
                logprobs,
                entropy,
                lse,
                mean_logits,
            )

        ctx.set_materialize_grads(False)
        ctx.save_for_backward(hidden, weight, labels, lse, mean_logits, bias_fp32)
        ctx.temperature = temperature
        ctx.dist_process_group = dist_process_group
        ctx.has_bias = has_bias
        ctx.bias_dtype = bias_dtype
        ctx.softcap = softcap
        ctx.original_hidden_shape = original_hidden_shape
        ctx.original_labels_shape = original_labels_shape
        return logprobs.reshape(original_labels_shape), entropy.reshape(original_hidden_shape[:-1])

    @staticmethod
    def backward(ctx, grad_logprobs: torch.Tensor, grad_entropy: torch.Tensor):
        """Backward pass.

        Args:
            grad_logprobs: gradient matching the forward logprobs, or None.
            grad_entropy: gradient matching hidden.shape[:-1], or None if entropy loss is not used.

        Returns:
            grad_hidden: gradient matching the forward hidden shape.
            grad_weight: gradient of the lm head weights tensor of shape (vocab_size/tp_size, h).
            grad_bias: gradient of the optional lm head bias tensor of shape (vocab_size/tp_size,), or None.
        """
        if grad_logprobs is None and grad_entropy is None:
            return None, None, None, None, None, None, None

        hidden, weight, labels, lse, mean_logits, bias_fp32 = ctx.saved_tensors
        temperature = ctx.temperature
        dist_process_group = ctx.dist_process_group
        has_bias = ctx.has_bias
        softcap = ctx.softcap
        has_softcap = softcap is not None
        softcap_val = softcap if has_softcap else 0.0
        inv_softcap_val = (1.0 / softcap) if has_softcap else 0.0
        compute_bias_grad = has_bias and ctx.needs_input_grad[5]
        backend_kernels = _get_backend_kernels(hidden.device.type)

        num_tokens, hidden_size = hidden.shape
        local_vocab_size = weight.shape[0]
        topk = labels.shape[1]
        tp_rank = 0 if dist_process_group is None else torch.distributed.get_rank(dist_process_group)
        vocab_start = tp_rank * local_vocab_size

        has_logprobs_grad = grad_logprobs is not None
        has_entropy_grad = grad_entropy is not None
        if has_logprobs_grad:
            if grad_logprobs.shape != ctx.original_labels_shape:
                raise ValueError(
                    f"grad_logprobs must have shape {tuple(ctx.original_labels_shape)}, "
                    f"got {tuple(grad_logprobs.shape)}"
                )
            grad_logprobs = grad_logprobs.reshape(num_tokens, topk).float().contiguous()
        else:
            grad_logprobs = torch.empty((num_tokens, topk), dtype=torch.float32, device=hidden.device)
        if has_entropy_grad:
            if grad_entropy.shape != ctx.original_hidden_shape[:-1]:
                raise ValueError(
                    f"grad_entropy must have shape {tuple(ctx.original_hidden_shape[:-1])}, "
                    f"got {tuple(grad_entropy.shape)}"
                )
            grad_entropy = grad_entropy.reshape(num_tokens).float().contiguous()
        else:
            # The no-entropy specialization does not read this argument.
            grad_entropy = lse

        arch_tier = _cuda_arch_tier(hidden.device, hidden_size, hidden.dtype)
        if arch_tier == "sm100":
            block_n = 256
        elif arch_tier == "sm90":
            block_n = 128
        elif num_tokens >= 8192 and topk <= 8 and hidden.device.type != "cuda":
            block_m, block_n, block_k = 128, 256, 64
            num_threads, num_stages, min_blocks_per_sm = 256, 2, 1
        else:
            block_m, block_n, block_k = 64, 128, 64
            num_threads, num_stages = 128, 3
            min_blocks_per_sm = 1 if (hidden.device.type == "cuda" and topk > 8) else 2

        aligned_local_vocab_size = (local_vocab_size + block_n - 1) // block_n * block_n
        if hidden.device.type == "cuda":
            if aligned_local_vocab_size <= 32768 and num_tokens <= 8192:
                max_vocab_chunk = 32768
            elif num_tokens > 32768:
                max_vocab_chunk = _ROCM_LARGE_M_VOCAB_CHUNK if _is_rocm_cuda(hidden.device) else 4096
            else:
                max_vocab_chunk = 16384
        else:
            max_vocab_chunk = 8192
        vocab_chunk = min(max_vocab_chunk, aligned_local_vocab_size)

        dlogits = torch.empty(
            (num_tokens, vocab_chunk),
            dtype=hidden.dtype,
            device=hidden.device,
        )
        single_chunk = hidden.device.type == "cuda" and vocab_chunk >= local_vocab_size
        # GEMM layout/split choices below were tuned on MI300A for the large-M (> 32768 tokens) regime.
        rocm_large_m = _is_rocm_cuda(hidden.device) and num_tokens > 32768
        dh_transposed = not single_chunk and rocm_large_m and _ROCM_DH_TRANSPOSED_ACCUM
        if single_chunk:
            grad_hidden_2d = torch.empty_like(hidden)
        elif dh_transposed:
            grad_hidden_accum = torch.empty(
                (hidden_size, num_tokens), dtype=torch.float32, device=hidden.device
            ).T
        else:
            grad_hidden_accum = torch.empty_like(hidden, dtype=torch.float32)
        grad_weight = torch.empty_like(weight)
        grad_bias = (
            torch.empty((local_vocab_size,), dtype=ctx.bias_dtype, device=hidden.device) if compute_bias_grad else None
        )

        use_fast_cuda_bwd = arch_tier in ("sm100", "sm90")
        if use_fast_cuda_bwd:
            if has_logprobs_grad:
                grad_logprobs_sum = grad_logprobs[:, 0].contiguous() if topk == 1 else grad_logprobs.sum(dim=-1)
            else:
                grad_logprobs_sum = lse
            bwd_fn = (
                backend_kernels.linear_cross_entropy_bwd_dlogits_sm100
                if arch_tier == "sm100"
                else backend_kernels.linear_cross_entropy_bwd_dlogits_sm90
            )
            # Large topk: the dlogits epilogue writes only the dense term and the one-hot label
            # term is scattered afterwards from per-row sorted labels (cost independent of topk).
            sparse_labels = arch_tier == "sm90" and has_logprobs_grad and topk > 8 and not has_softcap
            sparse_kwargs = {"SPARSE_LABELS": True} if sparse_labels else {}

            bwd_launch_kwargs = {}
            if arch_tier == "sm90" and _is_rocm_cuda(hidden.device) and num_tokens > 32768:
                dense_epilogue = topk <= 8 or not has_logprobs_grad or sparse_labels
                bwd_launch_kwargs = dict(
                    _ROCM_BWD_DLOGITS_KWARGS if dense_epilogue else _ROCM_BWD_DLOGITS_KWARGS_LARGE_TOPK
                )
                # gfx950: register-prefetch dlogits kernel (256x256 tile) for the dense epilogue.
                get_prefetch_kwargs = getattr(backend_kernels, "sm90_bwd_rocm_prefetch_kwargs", None)
                prefetch_kwargs = get_prefetch_kwargs(hidden_size) if (dense_epilogue and get_prefetch_kwargs) else None
                if prefetch_kwargs and vocab_chunk % prefetch_kwargs["BLOCK_N"] == 0:
                    bwd_fn = backend_kernels.linear_cross_entropy_bwd_dlogits_sm90_rocm_prefetch
                    bwd_launch_kwargs = prefetch_kwargs
                    block_n = prefetch_kwargs["BLOCK_N"]

            def _make_dlogits_kernel(chunk):
                kwargs = bwd_launch_kwargs
                if kwargs and "swizzle_panel" not in kwargs:
                    # Panel = the largest multiple of the XCD count that fits the chunk's vocab tiles.
                    tiles = chunk // kwargs.get("BLOCK_N", 128)
                    kwargs = {**kwargs, "swizzle_panel": max(tiles // _ROCM_NUM_XCDS * _ROCM_NUM_XCDS, min(tiles, _ROCM_NUM_XCDS))}
                return bwd_fn(
                    local_vocab_size,
                    hidden_size,
                    topk,
                    chunk,
                    has_logprobs_grad,
                    has_entropy_grad,
                    dtype=hidden.dtype,
                    HAS_BIAS=has_bias,
                    HAS_SOFTCAP=has_softcap,
                    **sparse_kwargs,
                    **kwargs,
                )
        else:
            sparse_labels = False

            def _make_dlogits_kernel(chunk):
                return backend_kernels.linear_cross_entropy_bwd_dlogits(
                    local_vocab_size,
                    hidden_size,
                    topk,
                    chunk,
                    has_logprobs_grad,
                    has_entropy_grad,
                    dtype=hidden.dtype,
                    BLOCK_M=block_m,
                    BLOCK_N=block_n,
                    BLOCK_K=block_k,
                    num_threads=num_threads,
                    num_stages=num_stages,
                    min_blocks_per_sm=min_blocks_per_sm,
                    HAS_BIAS=has_bias,
                    HAS_SOFTCAP=has_softcap,
                )

        dlogits_kernel = _make_dlogits_kernel(vocab_chunk)
        # The last (partial) chunk would otherwise run a full-width dlogits launch (e.g. 25 ms of
        # MFMA work for 256 valid columns).  On CUDA-like devices, launch a narrower instance of the
        # same kernel that writes a compact [M, tail_chunk] view of the dlogits scratch instead.
        tail_vocab = local_vocab_size % vocab_chunk
        tail_chunk = (tail_vocab + block_n - 1) // block_n * block_n
        use_tail_kernel = hidden.device.type == "cuda" and 0 < tail_chunk < vocab_chunk
        if use_tail_kernel:
            tail_dlogits_kernel = _make_dlogits_kernel(tail_chunk)
            tail_dlogits = dlogits.view(-1)[: num_tokens * tail_chunk].view(num_tokens, tail_chunk)

        inv_temperature = 1.0 / temperature
        if sparse_labels:
            local_labels = labels - vocab_start
            sorted_labels, sort_idx = torch.sort(local_labels, dim=-1)
            sorted_grads = torch.gather(grad_logprobs, 1, sort_idx)
            del sort_idx
            chunk_starts = list(range(0, local_vocab_size, vocab_chunk)) + [local_vocab_size]
            boundaries = torch.tensor(chunk_starts, dtype=torch.int64, device=hidden.device)
            chunk_ptr = torch.searchsorted(
                sorted_labels, boundaries.unsqueeze(0).expand(num_tokens, -1).contiguous(), out_int32=True
            )
            num_ptrs = len(chunk_starts)
            scatter_kernel = backend_kernels.linear_cross_entropy_bwd_label_scatter(
                topk, vocab_chunk, num_ptrs, dtype=hidden.dtype
            )
            if use_tail_kernel:
                tail_scatter_kernel = backend_kernels.linear_cross_entropy_bwd_label_scatter(
                    topk, tail_chunk, num_ptrs, dtype=hidden.dtype
                )
        rocm_fp32_out_rocblas = (
            not single_chunk and _is_rocm_cuda(hidden.device) and _ROCM_FP32_OUT_BLAS_BACKEND == "rocblas"
        )
        dw_rocblas = rocm_fp32_out_rocblas and _ROCM_DW_ON_ROCBLAS
        dw_max_rows = _ROCM_DW_MAX_ROWS if rocm_large_m else 0
        dlogits_valid = dlogits
        for vocab_offset in range(0, local_vocab_size, vocab_chunk):
            valid_vocab = min(vocab_chunk, local_vocab_size - vocab_offset)
            chunk_kernel, chunk_dlogits = dlogits_kernel, dlogits
            if use_tail_kernel and valid_vocab != vocab_chunk:
                chunk_kernel, chunk_dlogits = tail_dlogits_kernel, tail_dlogits
            if use_fast_cuda_bwd:
                chunk_kernel(
                    hidden,
                    weight,
                    labels,
                    bias_fp32,
                    lse,
                    mean_logits,
                    grad_logprobs,
                    grad_logprobs_sum,
                    grad_entropy,
                    inv_temperature,
                    inv_softcap_val,
                    softcap_val,
                    vocab_start,
                    vocab_offset,
                    chunk_dlogits,
                )
            else:
                chunk_kernel(
                    hidden,
                    weight,
                    labels,
                    bias_fp32,
                    lse,
                    mean_logits,
                    grad_logprobs,
                    grad_entropy,
                    inv_temperature,
                    inv_softcap_val,
                    softcap_val,
                    vocab_start,
                    vocab_offset,
                    chunk_dlogits,
                )

            if sparse_labels:
                chunk_scatter = scatter_kernel
                if use_tail_kernel and valid_vocab != vocab_chunk:
                    chunk_scatter = tail_scatter_kernel
                chunk_scatter(
                    sorted_labels,
                    sorted_grads,
                    chunk_ptr,
                    vocab_offset // vocab_chunk,
                    vocab_offset,
                    inv_temperature,
                    chunk_dlogits,
                )

            dlogits_valid = chunk_dlogits
            if valid_vocab != chunk_dlogits.shape[1]:
                dlogits_valid = (
                    chunk_dlogits[:, :valid_vocab]
                    if hidden.device.type == "cuda"
                    else chunk_dlogits[:, :valid_vocab].contiguous()
                )
            weight_chunk = weight[vocab_offset : vocab_offset + valid_vocab]

            if single_chunk:
                torch.mm(dlogits_valid, weight_chunk, out=grad_hidden_2d)
            else:
                with _PreferRocblas(rocm_fp32_out_rocblas):
                    torch.addmm(
                        grad_hidden_accum,
                        dlogits_valid,
                        weight_chunk,
                        beta=int(vocab_offset != 0),
                        out_dtype=torch.float32,
                        out=grad_hidden_accum,
                    )
            with _PreferRocblas(dw_rocblas):
                if dw_max_rows <= 0 or valid_vocab <= dw_max_rows:
                    torch.mm(
                        dlogits_valid.T,
                        hidden,
                        out=grad_weight[vocab_offset : vocab_offset + valid_vocab],
                    )
                else:
                    for row in range(0, valid_vocab, dw_max_rows):
                        rows = min(dw_max_rows, valid_vocab - row)
                        torch.mm(
                            dlogits_valid[:, row : row + rows].T,
                            hidden,
                            out=grad_weight[vocab_offset + row : vocab_offset + row + rows],
                        )
            if grad_bias is not None:
                grad_bias[vocab_offset : vocab_offset + valid_vocab] = dlogits_valid.sum(dim=0, dtype=torch.float32).to(
                    ctx.bias_dtype
                )

        # Drop every view of the dlogits scratch so it is freed before the final dH cast.
        del dlogits, dlogits_valid, chunk_dlogits
        if use_tail_kernel:
            del tail_dlogits
        if single_chunk:
            grad_hidden = grad_hidden_2d.reshape(ctx.original_hidden_shape)
        elif dh_transposed:
            grad_hidden = _transposed_accum_to(grad_hidden_accum, hidden.dtype).reshape(ctx.original_hidden_shape)
        else:
            grad_hidden = grad_hidden_accum.to(hidden.dtype).reshape(ctx.original_hidden_shape)
        return grad_hidden, grad_weight, None, None, None, grad_bias, None


linear_cross_entropy = LinearCrossEntropy.apply
