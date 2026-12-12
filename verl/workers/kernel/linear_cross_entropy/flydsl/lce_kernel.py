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
"""Host flow of the FlyDSL linear cross entropy backend (ROCm CDNA GPUs).

Forward: fused FlyDSL GEMM + online-softmax partials (+ target-logit capture) -> FlyDSL finalize.
Backward: per vocab chunk, fused FlyDSL dlogits recompute (bf16) [+ FlyDSL sparse label scatter for
topk > 1] -> rocBLAS fp32 dH accumulate + hipBLASLt dW, then a FlyDSL transpose-cast of dH.
"""

import math
import warnings

import torch

from verl.utils.distributed.device import get_device_name

# Backward vocab chunk for large M (dlogits scratch is [M, chunk]); a multiple of the 256-wide dlogits tile.
_LARGE_M_VOCAB_CHUNK = 7168
# Large-M (M > 32768) backward plan, in 256-wide dlogits tiles: the vocab is cut into hipBLASLt dW row
# blocks of the preferred tile counts below (7168 / 6912 / 3584 rows run at ~150 us per tile on M=65536,
# H=5120 vs 160-200 us for most other widths), and _LARGE_M_DW_BLOCKS_PER_CHUNK consecutive blocks form
# one backward chunk.  Wide chunks amortize the per-chunk fp32 dH accumulator pass (rocBLAS dH runs at
# ~918 TF/s for 7168 columns vs ~960 TF/s for ~14k) and leave no ragged 256-wide tail chunk.
_LARGE_M_DW_BLOCK_TILES = (28, 27, 14)
_LARGE_M_DW_BLOCKS_PER_CHUNK = 2
# Accumulate dH in a transposed ([H, M]) fp32 buffer: rocBLAS runs C^T += W^T . dlogits^T, ~15-30% faster
# than the row-major [M, H] accumulate on the M=65536, H=5120 shapes (measured for the TileLang backend).
_DH_TRANSPOSED_ACCUM = True
# hipBLASLt dW (dlogits^T . hidden) is split into row blocks of at most this many vocab rows.
_DW_MAX_ROWS = 7168
# Large-M dH: per chunk, hipBLASLt bf16-out GEMMs over row blocks of this many tokens, each followed by an
# fp32 add into the [M, H] fp32 accumulator (cross-chunk accumulation stays fp32).  Every one of the ~620
# hipBLASLt bf16->fp32-out solutions for M=65536, H=5120, K~14k runs at <=950 TF/s (exhaustive sweep, the
# heuristic pick is already the argmin), while the bf16-out GEMM runs at ~1120 TF/s; 16384-row blocks keep
# the bf16 partial (168 MB) L2/MALL-resident for the add: ~8.99 ms vs ~10.13 ms per 14336-wide chunk.
# 0 disables (rocBLAS fp32-out addmm path below).  Disabled by default: the bf16 partials are ~2% faster end
# to end but raise d_hidden RelL2 from 2.34e-3 to 2.86e-3 vs the fp32 reference; the fp32 path keeps d_hidden
# identical in accuracy to the TileLang backend.
_DH_BF16_PARTIAL_ROWS = 0
# fp32-out dH GEMM backend on ROCm ("rocblas" avoids a host-blocking hipBLASLt path).
_FP32_OUT_BLAS_BACKEND = "rocblas"


def _get_backend_kernels(device_type: str):
    """Return the FlyDSL kernel module for an accelerator type.

    Args:
        device_type: Accelerator type; only ``"cuda"`` (ROCm HIP devices) is supported.

    Returns:
        The FlyDSL kernel module.

    Raises:
        ValueError: If the device type is unsupported.
    """
    if device_type == "cuda":
        from . import lce_cuda

        return lce_cuda
    raise ValueError(f"Unsupported device type for the FlyDSL backend: {device_type}")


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


def _large_m_chunk_plan(num_tiles: int, max_block_tiles: int):
    """Split ``num_tiles`` vocab tiles into chunks, each a list of dW row-block tile counts."""
    prefs = tuple(t for t in _LARGE_M_DW_BLOCK_TILES if 0 < t <= max_block_tiles)
    # fewest preferred blocks that sum exactly to num_tiles (unbounded-knapsack DP)
    best = [None] * (num_tiles + 1)
    best[0] = []
    for n in range(1, num_tiles + 1):
        for t in prefs:
            if t <= n and best[n - t] is not None and (best[n] is None or len(best[n - t]) + 1 < len(best[n])):
                best[n] = best[n - t] + [t]
    blocks = best[num_tiles]
    if blocks is None:
        nb = (num_tiles + max_block_tiles - 1) // max_block_tiles
        base, extra = divmod(num_tiles, nb)
        blocks = [base + (i < extra) for i in range(nb)]
    blocks = sorted(blocks, reverse=True)
    per = max(1, _LARGE_M_DW_BLOCKS_PER_CHUNK)
    chunks = [blocks[i : i + per] for i in range(0, len(blocks), per)]
    if len(chunks) > 1 and len(chunks[-1]) < per and 2 * sum(chunks[-1]) < sum(chunks[-2]):
        tail = chunks.pop()
        chunks[-1] = chunks[-1] + tail
    return chunks


def _bucket_target_labels(labels, vocab_start, vocab_size, block_m, block_n, num_splits):
    """Bucketed-capture host glue, int32 throughout (same contract as ``lce_cuda.bucket_target_labels``).

    Groups flat label indices ``row * topk + k`` by (row tile, vocab tile); the int32 sort key halves the
    radix-sort passes of the int64 version.  Returns int32 ``offsets`` [num_row_tiles * num_splits + 1],
    ``entries`` [M * topk] and ``cols`` [M * topk]; labels outside the local vocab are never captured.
    """
    num_tokens = labels.shape[0]
    num_buckets = (num_tokens + block_m - 1) // block_m * num_splits
    local = labels - vocab_start if vocab_start else labels
    clamped = local.clamp(0, vocab_size - 1)
    rows = torch.arange(num_tokens, device=labels.device, dtype=torch.int32).unsqueeze(1)
    key = (rows // block_m) * num_splits + clamped // block_n
    key = torch.where((local >= 0) & (local < vocab_size), key, num_buckets)
    sorted_key, entries = torch.sort(key.reshape(-1))
    bucket_ids = torch.arange(num_buckets + 1, device=labels.device, dtype=torch.int32)
    offsets = torch.searchsorted(sorted_key, bucket_ids, out_int32=True)
    entries = entries.to(torch.int32)
    cols = (clamped.reshape(-1) % block_n)[entries]
    return offsets, entries, cols


def _kernel_dtype(dtype: torch.dtype) -> str:
    if dtype == torch.bfloat16:
        return "bf16"
    if dtype == torch.float16:
        return "f16"
    raise ValueError(f"The FlyDSL linear cross entropy backend supports bf16/fp16 inputs, got {dtype}")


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
        labels = labels.reshape(num_tokens, -1).to(torch.int32).contiguous()
        if num_tokens == 0 or weight.shape[0] == 0 or labels.shape[1] == 0:
            raise ValueError("M, N, and topk must be positive")
        kdtype = _kernel_dtype(hidden.dtype)
        backend_kernels = _get_backend_kernels(hidden.device.type)

        tp_rank = 0 if dist_process_group is None else torch.distributed.get_rank(dist_process_group)
        tp_world_size = 1 if dist_process_group is None else torch.distributed.get_world_size(dist_process_group)
        num_tokens, hidden_size = hidden.shape
        local_vocab_size = weight.shape[0]
        vocab_start = tp_rank * local_vocab_size
        topk = labels.shape[1]
        assert hidden_size % 128 == 0, "the FlyDSL backend assumes hidden_size % 128 == 0"

        compare_capture = topk <= backend_kernels.FWD_CONFIG["COMPARE_MAX_TOPK"]
        mainloop = backend_kernels.linear_cross_entropy_fwd_mainloop(
            local_vocab_size,
            hidden_size,
            topk,
            kdtype,
            has_bias,
            has_softcap,
            "compare" if compare_capture else "bucket",
        )
        num_splits = mainloop.meta["num_splits"]
        block_m, block_n = mainloop.meta["block_m"], mainloop.meta["block_n"]
        # bias in fp32, zero-padded to whole vocab tiles (the epilogue loads it in aligned 16-byte vectors).
        bias_fp32 = torch.zeros((num_splits * block_n if has_bias else 1,), dtype=torch.float32, device=hidden.device)
        if has_bias:
            bias_fp32[:local_vocab_size].copy_(bias)

        partial_max = torch.empty((num_splits, num_tokens), dtype=torch.float32, device=hidden.device)
        partial_sum = torch.empty_like(partial_max)
        partial_weighted_sum = torch.empty_like(partial_max)
        target_logits = torch.zeros((num_tokens, topk), dtype=torch.float32, device=hidden.device)
        if compare_capture:
            cap_offsets = cap_entries = cap_cols = labels
        else:
            cap_offsets, cap_entries, cap_cols = _bucket_target_labels(
                labels, vocab_start, local_vocab_size, block_m, block_n, num_splits
            )
        mainloop(
            hidden,
            weight,
            bias_fp32,
            labels,
            target_logits,
            partial_max,
            partial_sum,
            partial_weighted_sum,
            cap_offsets,
            cap_entries,
            cap_cols,
            vocab_start,
            1.0 / temperature,
            softcap_val,
            inv_softcap_val,
        )
        del cap_offsets, cap_entries, cap_cols

        logprobs = torch.empty_like(target_logits)
        entropy = torch.empty((num_tokens,), dtype=torch.float32, device=hidden.device)
        lse = torch.empty_like(entropy)
        mean_logits = torch.empty_like(entropy)
        if tp_world_size == 1:
            finalize_local = backend_kernels.linear_cross_entropy_fwd_finalize_local(num_splits, topk)
            finalize_local(
                partial_max.T,
                partial_sum.T,
                partial_weighted_sum.T,
                target_logits,
                logprobs,
                entropy,
                lse,
                mean_logits,
            )
        else:
            local_max = torch.empty((num_tokens,), dtype=torch.float32, device=hidden.device)
            local_sum = torch.empty_like(local_max)
            local_weighted_sum = torch.empty_like(local_max)
            local_reduce = backend_kernels.linear_cross_entropy_fwd_local_reduce(num_splits)
            local_reduce(
                partial_max.T,
                partial_sum.T,
                partial_weighted_sum.T,
                local_max,
                local_sum,
                local_weighted_sum,
            )
            global_max = local_max.clone()
            torch.distributed.all_reduce(global_max, op=torch.distributed.ReduceOp.MAX, group=dist_process_group)
            reduced = torch.empty((num_tokens, topk + 2), dtype=torch.float32, device=hidden.device)
            prepare_reduce = backend_kernels.linear_cross_entropy_fwd_prepare_reduce(topk)
            prepare_reduce(local_max, global_max, local_sum, local_weighted_sum, target_logits, reduced)
            torch.distributed.all_reduce(reduced, op=torch.distributed.ReduceOp.SUM, group=dist_process_group)
            finalize = backend_kernels.linear_cross_entropy_fwd_finalize(topk)
            finalize(global_max, reduced, logprobs, entropy, lse, mean_logits)
        del partial_max, partial_sum, partial_weighted_sum

        ctx.set_materialize_grads(False)
        # target_logits (local, post softcap / temperature) gives the softcap chain-rule factor of the
        # sparse label scatter in backward.
        ctx.save_for_backward(hidden, weight, labels, lse, mean_logits, bias_fp32, target_logits)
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

        hidden, weight, labels, lse, mean_logits, bias_fp32, target_logits = ctx.saved_tensors
        temperature = ctx.temperature
        dist_process_group = ctx.dist_process_group
        has_bias = ctx.has_bias
        softcap = ctx.softcap
        has_softcap = softcap is not None
        softcap_val = softcap if has_softcap else 0.0
        inv_softcap_val = (1.0 / softcap) if has_softcap else 0.0
        compute_bias_grad = has_bias and ctx.needs_input_grad[5]
        backend_kernels = _get_backend_kernels(hidden.device.type)
        kdtype = _kernel_dtype(hidden.dtype)

        num_tokens, hidden_size = hidden.shape
        local_vocab_size = weight.shape[0]
        topk = labels.shape[1]
        tp_rank = 0 if dist_process_group is None else torch.distributed.get_rank(dist_process_group)
        vocab_start = tp_rank * local_vocab_size
        inv_temperature = 1.0 / temperature

        has_logprobs_grad = grad_logprobs is not None
        has_entropy_grad = grad_entropy is not None
        if has_logprobs_grad:
            if grad_logprobs.shape != ctx.original_labels_shape:
                raise ValueError(
                    f"grad_logprobs must have shape {tuple(ctx.original_labels_shape)}, "
                    f"got {tuple(grad_logprobs.shape)}"
                )
            grad_logprobs = grad_logprobs.reshape(num_tokens, topk).float().contiguous()
            grad_logprobs_sum = grad_logprobs[:, 0].contiguous() if topk == 1 else grad_logprobs.sum(dim=-1)
        else:
            grad_logprobs_sum = lse  # not read
        if has_entropy_grad:
            if grad_entropy.shape != ctx.original_hidden_shape[:-1]:
                raise ValueError(
                    f"grad_entropy must have shape {tuple(ctx.original_hidden_shape[:-1])}, "
                    f"got {tuple(grad_entropy.shape)}"
                )
            grad_entropy = grad_entropy.reshape(num_tokens).float().contiguous()
        else:
            grad_entropy = lse  # not read

        dense_label = has_logprobs_grad and topk == 1
        sparse_labels = has_logprobs_grad and topk > 1
        dlogits_kernel = backend_kernels.linear_cross_entropy_bwd_dlogits(
            local_vocab_size,
            hidden_size,
            kdtype,
            has_logprobs_grad,
            has_entropy_grad,
            dense_label,
            has_bias,
            has_softcap,
        )
        block_n = dlogits_kernel.meta["block_n"]
        if dense_label:
            labels_dense = labels[:, 0].contiguous()
            g_label = grad_logprobs_sum
        else:
            labels_dense = labels
            g_label = lse

        aligned_local_vocab_size = (local_vocab_size + block_n - 1) // block_n * block_n
        if aligned_local_vocab_size <= 32768 and num_tokens <= 8192:
            max_vocab_chunk = 32768
        elif num_tokens > 32768:
            max_vocab_chunk = _LARGE_M_VOCAB_CHUNK
        else:
            max_vocab_chunk = 16384
        vocab_chunk = min(max_vocab_chunk, aligned_local_vocab_size)
        if num_tokens > 32768 and vocab_chunk < aligned_local_vocab_size:
            # large M: chunks of whole preferred dW row blocks (see _LARGE_M_DW_BLOCK_TILES)
            plan = _large_m_chunk_plan(aligned_local_vocab_size // block_n, max(1, _DW_MAX_ROWS // block_n))
            chunk_widths = [sum(c) * block_n for c in plan]
            dw_blocks = [[t * block_n for t in c] for c in plan]
        else:
            num_chunks = (local_vocab_size + vocab_chunk - 1) // vocab_chunk
            chunk_widths = [vocab_chunk] * num_chunks
            dw_blocks = [None] * num_chunks
        vocab_chunk = max(chunk_widths)
        chunk_starts = [0] * len(chunk_widths)
        for i in range(1, len(chunk_widths)):
            chunk_starts[i] = chunk_starts[i - 1] + chunk_widths[i - 1]

        if sparse_labels:
            # O(M * topk) host glue: per-row sorted local label ids, their (chain-rule scaled) grads and the
            # per-chunk [begin, end) pointers; the FlyDSL scatter walks them serially per row.
            # int32 keys: half the radix-sort passes of int64 (local ids fit easily)
            local_labels = labels - vocab_start if vocab_start else labels
            sorted_labels, sort_idx = torch.sort(local_labels, dim=-1)
            if has_softcap:
                tanh_t = target_logits * (temperature / softcap)
                label_scale = (1.0 - tanh_t * tanh_t) * inv_temperature
                sorted_grads = torch.gather(grad_logprobs * label_scale, 1, sort_idx)
            else:
                sorted_grads = torch.gather(grad_logprobs, 1, sort_idx)
                if inv_temperature != 1.0:
                    sorted_grads.mul_(inv_temperature)
            del sort_idx
            boundaries = torch.tensor(chunk_starts + [local_vocab_size], dtype=torch.int32, device=hidden.device)
            chunk_ptr = torch.searchsorted(
                sorted_labels, boundaries.unsqueeze(0).expand(num_tokens, -1).contiguous(), out_int32=True
            )
            scatter = backend_kernels.linear_cross_entropy_bwd_label_scatter(topk, len(chunk_starts) + 1, kdtype)

        dlogits = torch.empty((num_tokens, vocab_chunk), dtype=hidden.dtype, device=hidden.device)
        single_chunk = vocab_chunk >= local_vocab_size
        dh_partial_rows = min(_DH_BF16_PARTIAL_ROWS, num_tokens) if not single_chunk and num_tokens > 32768 else 0
        dh_transposed = not single_chunk and num_tokens > 32768 and _DH_TRANSPOSED_ACCUM and dh_partial_rows <= 0
        dh_partial = None
        if single_chunk:
            grad_hidden_2d = torch.empty_like(hidden)
        elif dh_partial_rows > 0:
            grad_hidden_accum = torch.empty_like(hidden, dtype=torch.float32)
            dh_partial = torch.empty((dh_partial_rows, hidden_size), dtype=hidden.dtype, device=hidden.device)
        elif dh_transposed:
            grad_hidden_accum = torch.empty((hidden_size, num_tokens), dtype=torch.float32, device=hidden.device).T
        else:
            grad_hidden_accum = torch.empty_like(hidden, dtype=torch.float32)
        grad_weight = torch.empty_like(weight)
        grad_bias = (
            torch.empty((local_vocab_size,), dtype=ctx.bias_dtype, device=hidden.device) if compute_bias_grad else None
        )
        fp32_out_rocblas = not single_chunk and _FP32_OUT_BLAS_BACKEND == "rocblas"
        dw_max_rows = _DW_MAX_ROWS if num_tokens > 32768 else 0

        for chunk_idx, vocab_offset in enumerate(chunk_starts):
            valid_vocab = min(chunk_widths[chunk_idx], local_vocab_size - vocab_offset)
            chunk_cols = (valid_vocab + block_n - 1) // block_n * block_n
            chunk_dlogits = dlogits.view(-1)[: num_tokens * chunk_cols].view(num_tokens, chunk_cols)
            dlogits_kernel(
                hidden,
                weight,
                bias_fp32,
                labels_dense,
                g_label,
                lse,
                mean_logits,
                grad_logprobs_sum,
                grad_entropy,
                chunk_dlogits,
                vocab_start,
                vocab_offset,
                chunk_cols,
                inv_temperature,
                softcap_val,
                inv_softcap_val,
            )
            if sparse_labels:
                scatter(sorted_labels, sorted_grads, chunk_ptr, chunk_idx, vocab_offset, chunk_dlogits)

            dlogits_valid = chunk_dlogits if valid_vocab == chunk_cols else chunk_dlogits[:, :valid_vocab]
            weight_chunk = weight[vocab_offset : vocab_offset + valid_vocab]
            if single_chunk:
                torch.mm(dlogits_valid, weight_chunk, out=grad_hidden_2d)
            elif dh_partial_rows > 0:
                for row in range(0, num_tokens, dh_partial_rows):
                    rows = min(dh_partial_rows, num_tokens - row)
                    part = dh_partial[:rows]
                    torch.mm(dlogits_valid[row : row + rows], weight_chunk, out=part)
                    if vocab_offset == 0:
                        grad_hidden_accum[row : row + rows].copy_(part)
                    else:
                        grad_hidden_accum[row : row + rows].add_(part)
            else:
                with _PreferRocblas(fp32_out_rocblas):
                    torch.addmm(
                        grad_hidden_accum,
                        dlogits_valid,
                        weight_chunk,
                        beta=int(vocab_offset != 0),
                        out_dtype=torch.float32,
                        out=grad_hidden_accum,
                    )
            if dw_blocks[chunk_idx] is not None and len(dw_blocks[chunk_idx]) > 1:
                row = 0
                for rows in dw_blocks[chunk_idx]:
                    rows = min(rows, valid_vocab - row)
                    torch.mm(
                        dlogits_valid[:, row : row + rows].T,
                        hidden,
                        out=grad_weight[vocab_offset + row : vocab_offset + row + rows],
                    )
                    row += rows
            elif dw_max_rows <= 0 or valid_vocab <= dw_max_rows:
                torch.mm(dlogits_valid.T, hidden, out=grad_weight[vocab_offset : vocab_offset + valid_vocab])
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
        del dlogits, dlogits_valid, chunk_dlogits, dh_partial
        if single_chunk:
            grad_hidden = grad_hidden_2d.reshape(ctx.original_hidden_shape)
        elif dh_transposed:
            grad_hidden = backend_kernels.transpose_cast(grad_hidden_accum.T, hidden.dtype)
            grad_hidden = grad_hidden.reshape(ctx.original_hidden_shape)
        else:
            grad_hidden = grad_hidden_accum.to(hidden.dtype).reshape(ctx.original_hidden_shape)
        return grad_hidden, grad_weight, None, None, None, grad_bias, None


linear_cross_entropy = LinearCrossEntropy.apply
