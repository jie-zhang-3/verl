#
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""
Implementations of the linear cross entropy with token entropy kernel.
"""

import os
import typing
from dataclasses import dataclass

import torch
import torch.distributed as dist

from verl.utils.distributed.device import get_device_capability, get_device_name, is_cuda_available

try:
    import triton
    import triton.language as tl

    if torch.version.hip is not None:
        from triton.language.extra.hip import libdevice
    else:
        from triton.language.extra.cuda import libdevice

    HAVE_TRITON = True
    SUPPORT_CUDA_TMA = is_cuda_available and get_device_capability()[0] >= 9 and hasattr(tl, "make_tensor_descriptor")

except ImportError:
    HAVE_TRITON = False
    SUPPORT_CUDA_TMA = False

from verl.utils.distributed.device import get_torch_device

# gfx9 (CDNA) tuned configs are selected on ROCm; CUDA keeps the original configs.
_IS_HIP = torch.version.hip is not None

if not HAVE_TRITON:
    from contextlib import contextmanager
    from unittest.mock import MagicMock

    @contextmanager
    def null_decorator(*args, **kwargs):
        if len(kwargs) == 0 and len(args) == 1 and callable(args[0]):
            return args[0]
        else:

            def inner(func):
                return func

            return inner

    triton = MagicMock()
    triton.jit = null_decorator
    triton.autotune = null_decorator
    tl = MagicMock()
    libdevice = MagicMock()

elif SUPPORT_CUDA_TMA:
    # TMA descriptors require a global memory allocation
    def alloc_fn(size: int, alignment: int, stream: typing.Optional[int]):
        return torch.empty(size, device=get_device_name(), dtype=torch.int8)

    # https://github.com/triton-lang/triton/commit/43625fc968b693ab51884ca95adbcf3e43483fd0
    # Triton 3.5.0 stores allocators in ContextVar; values do not propagate to new
    # threads by default. Some execution paths in verl use thread pools (e.g.,
    # concurrent.futures), so we set a ContextVar *default* to avoid falling
    # back to NullAllocator in worker threads.
    try:
        import contextvars

        import triton.runtime._allocation as _triton_allocation

        if isinstance(getattr(_triton_allocation, "_allocator", None), contextvars.ContextVar):
            _triton_allocation._allocator = contextvars.ContextVar(
                _triton_allocation._allocator.name,
                default=alloc_fn,
            )
    except (ImportError, AttributeError):
        pass

    triton.set_allocator(alloc_fn)


@dataclass
class EntropyReductionEnum:
    """
    Enum for the reduction method of cross entropy.
    """

    _None = 0
    _Sum = 1
    _Mean = 2


def get_entropy_reduction_enum_number(reduction: str) -> int:
    """
    Get the enum number for the reduction method of cross entropy.
    """
    _enum = EntropyReductionEnum._None
    if reduction == "none":
        _enum = EntropyReductionEnum._None
    elif reduction == "sum":
        _enum = EntropyReductionEnum._Sum
    elif reduction == "mean":
        _enum = EntropyReductionEnum._Mean
    else:
        raise ValueError(f"Invalid reduction: {reduction}")
    return _enum


def get_entropy_reduction_enum(ce_reduction: int) -> EntropyReductionEnum:
    """
    Get the enum for the reduction method of cross entropy.
    """
    _enum = EntropyReductionEnum._None
    if ce_reduction == 0:
        _enum = EntropyReductionEnum._None
    elif ce_reduction == 1:
        _enum = EntropyReductionEnum._Sum
    elif ce_reduction == 2:
        _enum = EntropyReductionEnum._Mean
    else:
        raise ValueError(f"Invalid ce_reduction: {ce_reduction}")
    return _enum


@dataclass
class BackwardEnum:
    """
    Enum for the backward method.
    """

    _Total_Fuse_MN = (
        0  # Fuse d_logits & d_hidden & d_weight, no intermediate storage, requires fp32 for d_hidden & d_weight
    )
    _Total_Separate = 1  # Store d_logits, no special requirements for d_hidden & d_weight
    _Split_Dlogits_N = 2  # split d_logits along its N dimension, aka. vocab_size
    _Split_Dlogits_M = 3  # split d_logits along its M dimension, aka. num_tokens


@dataclass
class Config:
    """Configuration for efficient entropy kernel operations.

    Args:
        _backward (BackwardEnum): Backward computation method. Defaults to BackwardEnum._Split_Dlogits_N.
        _use_triton (bool): Whether to use Triton kernels for computation. Defaults to True.
    """

    _backward: BackwardEnum = BackwardEnum._Split_Dlogits_N
    _use_triton: bool = True


_config = Config()


def set_backward_method(backward_method: BackwardEnum):
    """
    Set the backward method.
    """
    global _config
    _config._backward = backward_method


@triton.jit
def _topk_lower_bound(sorted_ptr, row_base, row_mask, target, TOPK: tl.constexpr, SEARCH_POW2: tl.constexpr):
    """Per row, count the sorted local label ids that are < target (branchless binary lifting)."""
    pos = tl.zeros(row_base.shape, dtype=tl.int32)
    step = SEARCH_POW2 // 2
    while step > 0:
        cand = pos + step
        valid = row_mask & (cand <= TOPK)
        v = tl.load(sorted_ptr + row_base + (cand - 1), mask=valid, other=2147483647)
        pos = tl.where(valid & (v < target), cand, pos)
        step = step // 2
    return pos


def _sort_topk_labels(labels: torch.Tensor, rank: int, vocab_size: int):
    """Sort each row's local label ids (out-of-range ids clamped to -1 / vocab_size so they never match).

    Returns int32 sorted local ids [M, TOPK] and the int64 permutation mapping sorted slot -> query index.
    """
    local = labels.to(torch.int64) - rank * vocab_size
    local = local.clamp_(-1, vocab_size).to(torch.int32)
    sorted_ids, perm = torch.sort(local, dim=1, stable=True)
    return sorted_ids.contiguous(), perm.contiguous()


# The inner strides are deliberately left unannotated so that Triton specializes them to 1 and can prove
# contiguity (an annotated int argument is never specialized). The outer strides keep `tl.int64` for 64-bit
# address arithmetic.
@triton.autotune(
    configs=[
        triton.Config(
            {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8, "NUM_XCDS": 8, "waves_per_eu": 2},
            num_stages=2,
            num_warps=8,
        )
    ]
    if _IS_HIP
    else [triton.Config({"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 32}, num_stages=3, num_warps=8)],
    key=["num_tokens", "hidden_size", "vocab_size", "HAS_BIAS", "HAS_SOFTCAP"],
)
@triton.jit
def efficient_entropy_kernel_general_mainloop(
    rank,
    hidden_ptr,
    weight_ptr,
    labels_ptr,
    bias_ptr,
    num_tokens,
    hidden_size,
    vocab_size,
    vocab_per_split,
    stride_hidden_m: tl.int64,
    stride_hidden_k,
    stride_weight_n: tl.int64,
    stride_weight_k,
    max_ptr,
    stride_max_m: tl.int64,
    stride_max_n,
    accu_ptr,
    stride_accu_m: tl.int64,
    stride_accu_n,
    entropy_b_ptr,
    stride_entropy_b_m: tl.int64,
    stride_entropy_b_n,
    global_logprobs_ptr,
    stride_global_logprobs,
    rcp_temperature: tl.float32,
    softcap: tl.float32,
    inv_softcap: tl.float32,
    sorted_labels_ptr,
    sorted_perm_ptr,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    USE_TMA: tl.constexpr,
    TOPK: tl.constexpr = 1,
    QUERY_BLOCK_SIZE: tl.constexpr = 1,
    HAS_BIAS: tl.constexpr = False,
    HAS_SOFTCAP: tl.constexpr = False,
    GROUP_SIZE_M: tl.constexpr = 0,
    NUM_XCDS: tl.constexpr = 1,
):
    """
    forward mainloop
    """
    pid = tl.program_id(axis=0)
    num_splits = (vocab_size + vocab_per_split - 1) // vocab_per_split
    num_pid_m = tl.cdiv(num_tokens, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(vocab_per_split, BLOCK_SIZE_N)
    if NUM_XCDS > 1:
        # Workgroups are dispatched round-robin over XCDs; remap so each XCD owns a contiguous pid range
        # (programs sharing hidden/weight tiles then share one XCD L2).
        total_pids = num_pid_m * num_splits
        if total_pids % NUM_XCDS == 0:
            pid = (pid % NUM_XCDS) * (total_pids // NUM_XCDS) + pid // NUM_XCDS
    if GROUP_SIZE_M > 0:
        num_pid_in_group = GROUP_SIZE_M * num_splits
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m
    else:
        pid_m = pid % num_pid_m
        pid_n = pid // num_pid_m

    # create pointers for the first blocks of hidden
    start_offs_am = pid_m * BLOCK_SIZE_M
    offs_am = start_offs_am + tl.arange(0, BLOCK_SIZE_M)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    if USE_TMA:
        # using TMA and device-side descriptor creation
        hidden_desc = tl.make_tensor_descriptor(
            hidden_ptr,
            shape=[num_tokens, hidden_size],
            strides=[stride_hidden_m, 1],
            block_shape=[BLOCK_SIZE_M, BLOCK_SIZE_K],
        )

        weight_desc = tl.make_tensor_descriptor(
            weight_ptr,
            shape=[vocab_size, hidden_size],
            strides=[stride_weight_n, 1],
            block_shape=[BLOCK_SIZE_N, BLOCK_SIZE_K],
        )

    else:
        hidden_ptrs = hidden_ptr + (offs_am[:, None] * stride_hidden_m + offs_k[None, :] * stride_hidden_k)

    # load labels for this block
    if TOPK == 1:
        labels = tl.load(labels_ptr + offs_am, mask=offs_am < num_tokens)
    else:
        # Sparse target pick: each row's local label ids are pre-sorted; a per-row cursor walks them
        # in step with the N tiles, so per-tile work scales with the hits, not with TOPK.
        row_mask = offs_am < num_tokens
        row_base = offs_am.to(tl.int64) * TOPK
        cursor = _topk_lower_bound(
            sorted_labels_ptr, row_base, row_mask, pid_n * vocab_per_split, TOPK, QUERY_BLOCK_SIZE
        )

    # traverse over N dimension
    # _max = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
    _max = tl.full((BLOCK_SIZE_M,), -float("inf"), dtype=tl.float32)
    _accu = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
    _entropy_b = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
    _logprobs = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
    vocab_bound = min((pid_n + 1) * vocab_per_split, vocab_size)
    for n in range(0, num_pid_n):
        start_offs_bn = pid_n * vocab_per_split + n * BLOCK_SIZE_N
        offs_bn = start_offs_bn + tl.arange(0, BLOCK_SIZE_N)

        logits = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        if not USE_TMA:
            # weight_ptrs = weight_ptr + (offs_k[:, None] * stride_weight_k + offs_bn[None, :] * stride_weight_n)
            weight_ptrs = weight_ptr + (offs_bn[:, None] * stride_weight_n + offs_k[None, :] * stride_weight_k)

        # iterate over K dimension
        for k in range(0, tl.cdiv(hidden_size, BLOCK_SIZE_K)):
            if USE_TMA:
                # load the next block of hidden and weight
                start_offs_k = k * BLOCK_SIZE_K
                _hidden = hidden_desc.load([start_offs_am, start_offs_k])
                _weight = weight_desc.load([start_offs_bn, start_offs_k])
            else:
                # load the next block of hidden and weight
                _hidden = tl.load(
                    hidden_ptrs,
                    mask=(offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K) & (offs_am[:, None] < num_tokens),
                    other=0.0,
                )

                _weight = tl.load(
                    weight_ptrs,
                    mask=(offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K)
                    & (offs_bn[:, None] < (min((pid_n + 1) * vocab_per_split, vocab_size))),
                    other=0.0,
                )

                # advance the ptrs to the next K block
                hidden_ptrs += BLOCK_SIZE_K * stride_hidden_k
                weight_ptrs += BLOCK_SIZE_K * stride_weight_k

            # GEMM
            logits = tl.dot(_hidden, _weight.trans(), logits)

        if not USE_TMA:
            # reset hidden_ptrs for next iteration
            hidden_ptrs -= hidden_size * stride_hidden_k

        if HAS_BIAS:
            _bias = tl.load(bias_ptr + offs_bn, mask=offs_bn < vocab_bound, other=0.0)
            logits += _bias[None, :]

        # apply optional softcap and scale logits by temperature
        if HAS_SOFTCAP:
            logits = libdevice.tanh(logits * inv_softcap) * (softcap * rcp_temperature)
        else:
            logits *= rcp_temperature

        logits_for_lse = tl.where(offs_bn[None, :] < vocab_bound, logits, float("-inf"))

        # update global maximum
        _max_old = _max
        m_pid_n = tl.max(logits_for_lse, axis=1)
        _max = tl.maximum(_max_old, m_pid_n)

        exp_logits = tl.exp(logits_for_lse - _max[:, None])
        coeff = tl.exp(_max_old - _max)
        _accu = coeff * _accu + tl.sum(exp_logits, axis=1)

        _entropy_b = _entropy_b * coeff + tl.sum(logits * exp_logits, axis=1)

        if TOPK == 1:
            label_mask = (offs_bn + rank * vocab_size)[None, :] == labels[:, None]
            _logprobs += tl.sum(logits * label_mask, axis=1)
        else:
            tile_hi = min(start_offs_bn + BLOCK_SIZE_N, vocab_bound)
            lab = tl.load(sorted_labels_ptr + row_base + cursor, mask=row_mask & (cursor < TOPK), other=2147483647)
            hit = lab < tile_hi
            while tl.max(hit.to(tl.int32), axis=0) > 0:
                selected = tl.sum(tl.where(offs_bn[None, :] == lab[:, None], logits, 0.0), axis=1)
                q = tl.load(sorted_perm_ptr + row_base + cursor, mask=hit, other=0)
                tl.store(global_logprobs_ptr + row_base + q, selected, mask=hit)
                cursor += hit.to(tl.int32)
                lab = tl.load(
                    sorted_labels_ptr + row_base + cursor, mask=row_mask & (cursor < TOPK), other=2147483647
                )
                hit = lab < tile_hi

    # store maximum
    offs_max_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_max_n = pid_n
    maximum_ptrs = max_ptr + offs_max_n * stride_max_n + offs_max_m * stride_max_m
    tl.store(maximum_ptrs, _max, mask=(offs_max_m < num_tokens) & (offs_max_n < num_splits))

    # store entropy
    accu_ptrs = accu_ptr + offs_max_n * stride_accu_n + offs_max_m * stride_accu_m
    tl.store(accu_ptrs, _accu, mask=(offs_max_m < num_tokens) & (offs_max_n[None] < num_splits))
    entropy_b_ptrs = entropy_b_ptr + offs_max_n * stride_entropy_b_n + offs_max_m * stride_entropy_b_m
    tl.store(entropy_b_ptrs, _entropy_b, mask=(offs_max_m < num_tokens) & (offs_max_n < num_splits))
    # store logprobs
    if TOPK == 1:
        vocab_left_idx = pid_n * vocab_per_split + rank * vocab_size
        vocab_right_idx = min((pid_n + 1) * vocab_per_split, vocab_size) + rank * vocab_size
        mask = (labels >= vocab_left_idx) & (labels < vocab_right_idx)
        mask &= offs_am < num_tokens
        global_logprobs_ptrs = global_logprobs_ptr + offs_am * stride_global_logprobs
        # tl.atomic_add(global_logprobs_ptrs, _logprobs, mask=mask)
        tl.store(global_logprobs_ptrs, _logprobs, mask=mask)


@triton.jit
def _store_selected_logprobs(logits_ptr, row_stride, scalar_ptr, rows, num_tokens, lse, reduction, TOPK: tl.constexpr):
    row_ptrs = logits_ptr + rows * row_stride
    for q in range(TOPK):
        selected = tl.load(row_ptrs + q, mask=rows < num_tokens, other=0.0) - lse
        if reduction == 0:
            tl.store(row_ptrs + q, selected, mask=rows < num_tokens)
        else:
            total = tl.sum(tl.where(rows < num_tokens, selected, 0.0), axis=0)
            if reduction == 2:
                total /= num_tokens
            tl.atomic_add(scalar_ptr, total)


@triton.autotune(configs=[triton.Config({"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64})], key=["num_tokens", "num_splits"])
@triton.jit
def efficient_entropy_triton_kernel_epilogue(
    max_ptr,
    stride_max_m: tl.int64,
    stride_max_n,
    num_tokens,
    num_splits,
    global_max_ptr,
    stride_global_max,
    accu_ptr,
    stride_accu_m: tl.int64,
    stride_accu_n,
    global_accu_ptr,
    stride_global_accu,
    entropy_b_ptr,
    stride_entropy_b_m: tl.int64,
    stride_entropy_b_n,
    global_entropy_b_ptr,
    stride_global_entropy_b,
    global_entropy_ptr,
    stride_global_entropy,
    global_logprobs_ptr,
    stride_global_logprobs,
    global_logprobs_scalar_ptr,
    reduction: int,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    TOPK: tl.constexpr = 1,
):
    """
    foward epilogue
    """
    pid_m = tl.program_id(axis=0)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    global_max = tl.full((BLOCK_SIZE_M,), -float("inf"), dtype=tl.float32)
    global_accu = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
    global_entropy_b = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
    for pid_n in range(0, tl.cdiv(num_splits, BLOCK_SIZE_N)):
        offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        max_ptrs = max_ptr + offs_m[:, None] * stride_max_m + offs_n[None, :] * stride_max_n

        _max = tl.load(
            max_ptrs, mask=(offs_m[:, None] < num_tokens) & (offs_n[None, :] < num_splits), other=-float("inf")
        )

        accu_ptrs = accu_ptr + offs_m[:, None] * stride_accu_m + offs_n[None, :] * stride_accu_n
        _accu = tl.load(accu_ptrs, mask=(offs_m[:, None] < num_tokens) & (offs_n[None, :] < num_splits), other=0.0)

        entropy_b_ptrs = entropy_b_ptr + offs_m[:, None] * stride_entropy_b_m + offs_n[None, :] * stride_entropy_b_n
        _entropy_b = tl.load(
            entropy_b_ptrs, mask=(offs_m[:, None] < num_tokens) & (offs_n[None, :] < num_splits), other=0.0
        )

        # local reduction
        _max_old = global_max
        _local_max = tl.max(_max, axis=1)
        global_max = tl.maximum(global_max, _local_max)

        _scale = tl.exp(_max - global_max[:, None])
        _coeff = tl.exp(_max_old - global_max)
        global_accu = _coeff * global_accu + tl.sum(_scale * _accu, axis=1)
        global_entropy_b = _coeff * global_entropy_b + tl.sum(_scale * _entropy_b, axis=1)

    # store
    maximum_ptrs = global_max_ptr + offs_m * stride_global_max
    tl.store(maximum_ptrs, global_max, mask=offs_m < num_tokens)

    # store entropy_b
    global_entropy_b = tl.fdiv(global_entropy_b, global_accu)  # entropy_b
    tl.store(global_entropy_b_ptr + offs_m * stride_global_entropy_b, global_entropy_b, mask=offs_m < num_tokens)

    # store entropy
    global_accu_ptrs = global_accu_ptr + offs_m * stride_global_accu
    tl.store(global_accu_ptrs, global_accu, mask=offs_m < num_tokens)
    global_entropy = tl.log(global_accu) + global_max - global_entropy_b  # entropy_a
    global_entropy_ptrs = global_entropy_ptr + offs_m * stride_global_entropy
    tl.store(global_entropy_ptrs, global_entropy, mask=offs_m < num_tokens)
    _store_selected_logprobs(
        global_logprobs_ptr,
        stride_global_logprobs,
        global_logprobs_scalar_ptr,
        offs_m,
        num_tokens,
        global_max + tl.log(global_accu),
        reduction,
        TOPK,
    )


@triton.autotune(configs=[triton.Config({"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64})], key=["num_tokens", "num_splits"])
@triton.jit
def efficient_entropy_triton_kernel_epilogue_tp(
    num_tokens,
    num_splits,
    reduced_max_ptr,
    stride_reduced_max_m: tl.int64,
    stride_reduced_max_n,
    original_max_ptr,
    stride_original_max_m: tl.int64,
    stride_original_max_n,
    accu_ptr,
    stride_accu_m: tl.int64,
    stride_accu_n,
    entropy_b_ptr,
    stride_entropy_b_m: tl.int64,
    stride_entropy_b_n,
    global_max_ptr,
    stride_global_max,
    global_accu_ptr,
    stride_global_accu,
    global_entropy_b_ptr,
    stride_global_entropy_b,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)

    global_max = tl.full((BLOCK_SIZE_M,), -float("inf"), dtype=tl.float32)
    global_accu = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
    global_entropy_b = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
    for pid_n in range(0, tl.cdiv(num_splits, BLOCK_SIZE_N)):
        offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

        _reduced_max = tl.load(
            reduced_max_ptr + offs_m[:, None] * stride_reduced_max_m + offs_n[None, :] * stride_reduced_max_n,
            mask=(offs_m[:, None] < num_tokens) & (offs_n[None, :] < num_splits),
            other=-float("inf"),
        )
        _original_max = tl.load(
            original_max_ptr + offs_m[:, None] * stride_original_max_m + offs_n[None, :] * stride_original_max_n,
            mask=(offs_m[:, None] < num_tokens) & (offs_n[None, :] < num_splits),
            other=-float("inf"),
        )
        _accu = tl.load(
            accu_ptr + offs_m[:, None] * stride_accu_m + offs_n[None, :] * stride_accu_n,
            mask=(offs_m[:, None] < num_tokens) & (offs_n[None, :] < num_splits),
            other=0.0,
        )

        # local reduce-max
        _max_old = global_max
        _local_max = tl.max(_reduced_max, axis=1)
        global_max = tl.maximum(global_max, _local_max)

        # update accumulate
        _coeff = tl.exp(_max_old - global_max)
        _scale = tl.exp(_original_max - global_max[:, None])
        global_accu = _coeff * global_accu + tl.sum(_scale * _accu, axis=1)

        # update entropy_b
        _entropy_b = tl.load(
            entropy_b_ptr + offs_m[:, None] * stride_entropy_b_m + offs_n[None, :] * stride_entropy_b_n,
            mask=(offs_m[:, None] < num_tokens) & (offs_n[None, :] < num_splits),
            other=0.0,
        )
        global_entropy_b = _coeff * global_entropy_b + tl.sum(_scale * _entropy_b, axis=1)

    # store
    tl.store(global_max_ptr + offs_m * stride_global_max, global_max, mask=offs_m < num_tokens)
    tl.store(global_accu_ptr + offs_m * stride_global_accu, global_accu, mask=offs_m < num_tokens)
    tl.store(global_entropy_b_ptr + offs_m * stride_global_entropy_b, global_entropy_b, mask=offs_m < num_tokens)


@triton.autotune(configs=[triton.Config({"BLOCK_SIZE_M": 16})], key=["num_tokens"])
@triton.jit
def efficient_entropy_triton_epilogue_tp_update(
    num_tokens,
    logprobs_ptr,
    stride_logprobs,
    maximum_ptr,
    stride_maximum,
    accumulate_ptr,
    stride_accumulate,
    entropy_b_ptr,
    stride_entropy_b,
    entropy_ptr,
    stride_entropy,
    logprobs_scalar_ptr,
    reduction: int,
    BLOCK_SIZE_M: tl.constexpr,
    TOPK: tl.constexpr = 1,
):
    pid_m = tl.program_id(axis=0)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)

    maximum = tl.load(maximum_ptr + offs_m * stride_maximum, mask=offs_m < num_tokens)
    accumulate = tl.load(accumulate_ptr + offs_m * stride_accumulate, mask=offs_m < num_tokens)

    entropy_b = tl.load(entropy_b_ptr + offs_m * stride_entropy_b, mask=offs_m < num_tokens)
    entropy_b = tl.fdiv(entropy_b, accumulate)
    tl.store(entropy_b_ptr + offs_m * stride_entropy_b, entropy_b, mask=offs_m < num_tokens)

    entropy = tl.log(accumulate) + maximum - entropy_b
    tl.store(entropy_ptr + offs_m * stride_entropy, entropy, mask=offs_m < num_tokens)

    _store_selected_logprobs(
        logprobs_ptr,
        stride_logprobs,
        logprobs_scalar_ptr,
        offs_m,
        num_tokens,
        maximum + tl.log(accumulate),
        reduction,
        TOPK,
    )


# --- Forward vendor-GEMM pipeline (gfx950): per vocab chunk, a vendor fp32-out GEMM materializes the raw
# logits into a reusable scratch buffer; a Triton row-reduction kernel then produces the per-(row, sub-split)
# online-softmax partials (max, sum-exp, sum(p*logit)) consumed by the unchanged epilogue, and a sparse
# gather kernel picks the target logits.
_FWD_VENDOR = os.environ.get("VERL_LCE_FWD_VENDOR", "1") == "1"
_FWD_CHUNK_WIDTH = int(os.environ.get("VERL_LCE_FWD_CHUNK", "8192"))
_FWD_SUB = int(os.environ.get("VERL_LCE_FWD_SUB", "1024"))
_FWD_RED_BM = int(os.environ.get("VERL_LCE_FWD_RED_BM", "8"))
_FWD_RED_BN = int(os.environ.get("VERL_LCE_FWD_RED_BN", "512"))
_FWD_RED_WARPS = int(os.environ.get("VERL_LCE_FWD_RED_WARPS", "4"))
_FWD_MIN_ELEMS = int(os.environ.get("VERL_LCE_FWD_MIN_ELEMS", str(1 << 24)))


@triton.jit
def _fwd_chunk_partials_kernel(
    logits_ptr,
    stride_logits_m: tl.int64,
    left,
    width,
    sub_base,
    num_tokens,
    bias_ptr,
    max_ptr,
    accu_ptr,
    entropy_b_ptr,
    stride_part_m: tl.int64,
    rcp_temperature: tl.float32,
    softcap: tl.float32,
    inv_softcap: tl.float32,
    SUB: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    row_mask = offs_m < num_tokens
    row_ptrs = logits_ptr + offs_m.to(tl.int64)[:, None] * stride_logits_m
    _max = tl.full((BLOCK_SIZE_M,), -float("inf"), dtype=tl.float32)
    _accu = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
    _entropy_b = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
    for n in tl.static_range(0, SUB, BLOCK_SIZE_N):
        offs_n = pid_s * SUB + n + tl.arange(0, BLOCK_SIZE_N)
        col_mask = offs_n < width
        mask = row_mask[:, None] & col_mask[None, :]
        logits = tl.load(row_ptrs + offs_n[None, :], mask=mask, other=0.0)
        if HAS_BIAS:
            _bias = tl.load(bias_ptr + left + offs_n, mask=col_mask, other=0.0)
            logits += _bias[None, :]
        if HAS_SOFTCAP:
            logits = libdevice.tanh(logits * inv_softcap) * (softcap * rcp_temperature)
        else:
            logits *= rcp_temperature
        logits_for_lse = tl.where(col_mask[None, :], logits, float("-inf"))
        _max_old = _max
        _max = tl.maximum(_max_old, tl.max(logits_for_lse, axis=1))
        exp_logits = tl.exp(logits_for_lse - _max[:, None])
        coeff = tl.exp(_max_old - _max)
        _accu = coeff * _accu + tl.sum(exp_logits, axis=1)
        _entropy_b = _entropy_b * coeff + tl.sum(tl.where(col_mask[None, :], logits * exp_logits, 0.0), axis=1)
    part_off = offs_m.to(tl.int64) * stride_part_m + sub_base + pid_s
    tl.store(max_ptr + part_off, _max, mask=row_mask)
    tl.store(accu_ptr + part_off, _accu, mask=row_mask)
    tl.store(entropy_b_ptr + part_off, _entropy_b, mask=row_mask)


@triton.jit
def _fwd_chunk_gather_kernel(
    logits_ptr,
    stride_logits_m: tl.int64,
    left,
    right,
    labels_ptr,
    label_offset,
    num_entries,
    bias_ptr,
    logprobs_ptr,
    rcp_temperature: tl.float32,
    softcap: tl.float32,
    inv_softcap: tl.float32,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    emask = offs < num_entries
    lab = tl.load(labels_ptr + offs, mask=emask, other=-1).to(tl.int64) - label_offset
    hit = emask & (lab >= left) & (lab < right)
    rows = offs // TOPK
    x = tl.load(logits_ptr + rows * stride_logits_m + (lab - left), mask=hit, other=0.0)
    if HAS_BIAS:
        x += tl.load(bias_ptr + lab, mask=hit, other=0.0)
    if HAS_SOFTCAP:
        x = libdevice.tanh(x * inv_softcap) * (softcap * rcp_temperature)
    else:
        x *= rcp_temperature
    tl.store(logprobs_ptr + offs, x, mask=hit)


def _fwd_vendor_partials(hidden, weight, labels, bias, rank, temperature, softcap_val, inv_softcap_val,
                         has_bias, has_softcap, _max, _accu, _entropy_b, _logprobs, sub):
    """Fill the [M, cdiv(V, sub)] partial buffers and the raw target logits with a chunked vendor GEMM."""
    num_tokens = hidden.shape[0]
    vocab_size = weight.shape[0]
    topk = labels.shape[1] if labels.ndim == 2 else 1
    chunk = max(sub, (_FWD_CHUNK_WIDTH // sub) * sub)
    num_chunks = triton.cdiv(vocab_size, chunk)
    # balance chunk widths (multiple of sub)
    chunk = triton.cdiv(triton.cdiv(vocab_size, num_chunks), sub) * sub
    num_chunks = triton.cdiv(vocab_size, chunk)
    buf = torch.empty((num_tokens, chunk), device=hidden.device, dtype=torch.float32)
    bias_arg = bias if has_bias else buf
    rcp_t = 1.0 / temperature
    num_entries = labels.numel()
    gather_block = 1024
    use_rocblas = _ROCM_PREFER_ROCBLAS and torch.version.hip is not None
    with _PreferRocblas(use_rocblas):
        for c in range(num_chunks):
            left = c * chunk
            right = min(left + chunk, vocab_size)
            width = right - left
            out = buf if width == chunk else buf[:, :width]
            torch.mm(hidden, weight[left:right].T, out_dtype=torch.float32, out=out)
            grid = (triton.cdiv(num_tokens, _FWD_RED_BM), triton.cdiv(width, sub))
            _fwd_chunk_partials_kernel[grid](
                out, out.stride(0), left, width, left // sub, num_tokens, bias_arg,
                _max, _accu, _entropy_b, _max.stride(0),
                rcp_t, softcap_val, inv_softcap_val,
                SUB=sub, BLOCK_SIZE_M=_FWD_RED_BM, BLOCK_SIZE_N=min(_FWD_RED_BN, sub),
                HAS_BIAS=has_bias, HAS_SOFTCAP=has_softcap, num_warps=_FWD_RED_WARPS,
            )
            _fwd_chunk_gather_kernel[(triton.cdiv(num_entries, gather_block),)](
                out, out.stride(0), left, right, labels, rank * vocab_size, num_entries, bias_arg, _logprobs,
                rcp_t, softcap_val, inv_softcap_val,
                TOPK=topk, BLOCK=gather_block, HAS_BIAS=has_bias, HAS_SOFTCAP=has_softcap,
            )


_dedicated_stream, _dedicated_events = None, None


def efficient_entropy_forward(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    reduction: typing.Optional[int] = 2,
    temperature: typing.Optional[float] = 1.0,
    dist_process_group: typing.Optional[dist.ProcessGroup] = None,
    bias: typing.Optional[torch.Tensor] = None,
    softcap: typing.Optional[float] = None,
) -> list[torch.Tensor]:
    """
    forward host function
    """
    assert hidden.device.type != "cpu" and weight.device.type != "cpu" and labels.device.type != "cpu"
    assert weight.device == hidden.device and labels.device == hidden.device
    assert hidden.dim() == 2 and weight.dim() == 2 and labels.dim() in (1, 2)
    assert hidden.is_contiguous() and weight.is_contiguous() and labels.is_contiguous()

    assert hidden.shape[0] == labels.shape[0] and hidden.shape[1] == weight.shape[1]
    has_bias = bias is not None
    if has_bias:
        assert bias.device == hidden.device and bias.dim() == 1 and bias.shape[0] == weight.shape[0]
        assert bias.is_contiguous() and bias.dtype == torch.float32
    has_softcap = softcap is not None
    softcap_val = float(softcap) if has_softcap else 0.0
    inv_softcap_val = (1.0 / softcap_val) if has_softcap else 0.0
    bias_arg = bias if has_bias else hidden

    _rank = 0 if dist_process_group is None else dist.get_rank(dist_process_group)
    _world_size = 1 if dist_process_group is None else dist.get_world_size(dist_process_group)

    if dist_process_group is not None and not hasattr(efficient_entropy_forward, "_initialized"):
        global _dedicated_stream, _dedicated_events
        _dedicated_stream = get_torch_device().Stream(hidden.device)
        _dedicated_events = [get_torch_device().Event() for _ in range(2)]
        efficient_entropy_forward._initialized = True

    num_tokens, hidden_size = hidden.shape
    topk = labels.shape[1] if labels.ndim == 2 else 1
    vocab_size, hidden_size = weight.shape
    assert hidden_size % 128 == 0

    REDUCTION = get_entropy_reduction_enum(reduction)

    if REDUCTION == EntropyReductionEnum._None:
        if dist_process_group is None and labels.dim() == 1:
            logprobs = torch.empty(labels.shape, device=hidden.device, dtype=torch.float32)
        else:
            logprobs = torch.zeros(labels.shape, device=hidden.device, dtype=torch.float32)
    elif REDUCTION in (EntropyReductionEnum._Sum, EntropyReductionEnum._Mean):
        logprobs = torch.zeros((), device=hidden.device, dtype=torch.float32)
    else:
        raise ValueError(f"Invalid reduction: {reduction}")

    entropy = torch.empty((num_tokens,), device=hidden.device, dtype=torch.float32)
    assert logprobs.is_contiguous() and entropy.is_contiguous()

    maximum = torch.empty_like(entropy)
    accumulate_and_entropy_b = torch.empty((num_tokens * 2,), device=hidden.device, dtype=torch.float32)
    accumulate_and_entropy_b_view = accumulate_and_entropy_b.view(2, num_tokens)
    accumulate = accumulate_and_entropy_b_view[0, :]
    entropy_b = accumulate_and_entropy_b_view[1, :]
    assert maximum.is_contiguous() and accumulate.is_contiguous() and entropy_b.is_contiguous()

    vocab_per_split = 1024
    assert vocab_per_split % 128 == 0
    num_splits = (vocab_size + vocab_per_split - 1) // vocab_per_split

    _max = torch.empty((num_tokens, num_splits), device=hidden.device, dtype=torch.float32)
    _accu = torch.empty((num_tokens, num_splits), device=hidden.device, dtype=torch.float32)
    _entropy_b = torch.empty((num_tokens, num_splits), device=hidden.device, dtype=torch.float32)

    if REDUCTION == EntropyReductionEnum._None:
        _logprobs = logprobs
    else:
        _logprobs = torch.empty((num_tokens,), device=hidden.device, dtype=torch.float32)

    assert _accu.is_contiguous() and _entropy_b.is_contiguous() and _max.is_contiguous()
    assert _accu.device.type != "cpu" and _entropy_b.device.type != "cpu" and _max.device.type != "cpu"

    use_vendor_fwd = (
        _FWD_VENDOR
        and hidden.is_cuda
        and hidden.dtype in (torch.float16, torch.bfloat16)
        and weight.dtype == hidden.dtype
        and vocab_per_split == _FWD_SUB
        and num_tokens * vocab_size >= _FWD_MIN_ELEMS
    )
    if _config._use_triton and use_vendor_fwd:
        _fwd_vendor_partials(
            hidden, weight, labels, bias, _rank, temperature, softcap_val, inv_softcap_val,
            has_bias, has_softcap, _max, _accu, _entropy_b, _logprobs, vocab_per_split,
        )
    elif _config._use_triton:
        # 1D kernel launch, then split the tile
        def mainloop_grid(meta):
            return (triton.cdiv(num_tokens, meta["BLOCK_SIZE_M"]) * num_splits,)

        # TODO: Remove QUERY_BLOCK_SIZE after https://github.com/sgl-project/sglang/pull/52061
        # is released and adopted by verl.
        query_block_size = triton.next_power_of_2(topk + 1) if topk > 1 else 1
        if topk > 1:
            sorted_labels, sorted_perm = _sort_topk_labels(labels, _rank, vocab_size)
        else:
            sorted_labels, sorted_perm = labels, labels
        efficient_entropy_kernel_general_mainloop[mainloop_grid](
            _rank,
            hidden,
            weight,
            labels,
            bias_arg,
            num_tokens,
            hidden_size,
            vocab_size,
            vocab_per_split,
            hidden.stride(0),
            hidden.stride(1),
            weight.stride(0),
            weight.stride(1),
            _max,
            _max.stride(0),
            _max.stride(1),
            _accu,
            _accu.stride(0),
            _accu.stride(1),
            _entropy_b,
            _entropy_b.stride(0),
            _entropy_b.stride(1),
            _logprobs,
            _logprobs.stride(0),
            1.0 / temperature,
            softcap_val,
            inv_softcap_val,
            sorted_labels,
            sorted_perm,
            USE_TMA=SUPPORT_CUDA_TMA and hidden.stride(1) == 1 and weight.stride(1) == 1,
            TOPK=topk,
            QUERY_BLOCK_SIZE=query_block_size,
            HAS_BIAS=has_bias,
            HAS_SOFTCAP=has_softcap,
        )
    else:
        raise AssertionError("Triton is required for efficient entropy kernel")

    # reduction on maximum and maximum_indices
    def epilogue_grid(meta):
        return (triton.cdiv(num_tokens, meta["BLOCK_SIZE_M"]),)

    if dist_process_group is None:
        efficient_entropy_triton_kernel_epilogue[epilogue_grid](
            _max,
            _max.stride(0),
            _max.stride(1),
            num_tokens,
            num_splits,
            maximum,
            maximum.stride(0),
            _accu,
            _accu.stride(0),
            _accu.stride(1),
            accumulate,
            accumulate.stride(0),
            _entropy_b,
            _entropy_b.stride(0),
            _entropy_b.stride(1),
            entropy_b,
            entropy_b.stride(0),
            entropy,
            entropy.stride(0),
            _logprobs,
            _logprobs.stride(0),
            logprobs,
            REDUCTION,
            TOPK=topk,
        )
    else:
        # tensor-parallel
        _max_backup = _max.clone()
        dist.all_reduce(_max, op=dist.ReduceOp.MAX, group=dist_process_group)

        get_torch_device().current_stream().record_event(_dedicated_events[0])
        with get_torch_device().stream(_dedicated_stream):
            _dedicated_stream.wait_event(_dedicated_events[0])
            dist.all_reduce(_logprobs, op=dist.ReduceOp.SUM, group=dist_process_group)
            _dedicated_stream.record_event(_dedicated_events[1])

        efficient_entropy_triton_kernel_epilogue_tp[epilogue_grid](
            num_tokens,
            num_splits,
            _max,
            _max.stride(0),
            _max.stride(1),
            _max_backup,
            _max_backup.stride(0),
            _max_backup.stride(1),
            _accu,
            _accu.stride(0),
            _accu.stride(1),
            _entropy_b,
            _entropy_b.stride(0),
            _entropy_b.stride(1),
            maximum,
            maximum.stride(0),
            accumulate,
            accumulate.stride(0),
            entropy_b,
            entropy_b.stride(0),
        )
        get_torch_device().current_stream().wait_event(_dedicated_events[1])

        dist.all_reduce(accumulate_and_entropy_b, op=dist.ReduceOp.SUM, group=dist_process_group)

        # update logprobs & entropy
        efficient_entropy_triton_epilogue_tp_update[epilogue_grid](
            num_tokens,
            _logprobs,
            _logprobs.stride(0),
            maximum,
            maximum.stride(0),
            accumulate,
            accumulate.stride(0),
            entropy_b,
            entropy_b.stride(0),
            entropy,
            entropy.stride(0),
            logprobs,
            REDUCTION,
            TOPK=topk,
        )

    return (logprobs, entropy, maximum, accumulate, entropy_b)


# NOTE: merge d_weight & d_hidden here, split along M & N
@triton.jit
def _selected_logprob_grad(
    probs,
    labels,
    d_logprobs,
    labels_ptr,
    stride_labels,
    d_logprobs_ptr,
    stride_d_logprobs,
    offs_am,
    global_ids,
    num_tokens,
    TOPK: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
):
    mask = global_ids[None, :] == labels[:, None]
    d_logits = d_logprobs[:, None] * (probs - mask)
    if TOPK > 1:
        # Each repeated ID has its own upstream gradient.
        total_extra = tl.full((BLOCK_SIZE_M,), 0, tl.float32)
        for q in range(1, TOPK):
            label = tl.load(labels_ptr + offs_am * stride_labels + q, mask=offs_am < num_tokens, other=-1)
            grad = tl.load(d_logprobs_ptr + offs_am * stride_d_logprobs + q, mask=offs_am < num_tokens, other=0.0)
            total_extra += grad
            match = global_ids[None, :] == label[:, None]
            d_logits += tl.where(match, grad[:, None], 0.0)
        d_logits -= probs * total_extra[:, None]
    return d_logits


@triton.autotune(
    configs=[
        triton.Config(
            {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 16},
            num_stages=3,
            num_warps=8,
        ),
        triton.Config(
            {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 16},
            num_stages=2,
            num_warps=8,
        ),
        triton.Config(
            {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 16},
            num_stages=1,
            num_warps=8,
        ),
    ],
    key=["num_tokens", "hidden_size", "vocab_size", "USE_TMA", "TOPK", "HAS_BIAS", "COMPUTE_BIAS_GRAD", "HAS_SOFTCAP"],
    reset_to_zero=["d_hidden_ptr", "d_weight_ptr", "d_bias_ptr"],
)
@triton.jit
def efficient_entropy_backward_kernel_general_mainloop_MN(
    num_tokens: int,
    hidden_size: int,
    vocab_size: int,
    rank: int,
    hidden_ptr,
    stride_hidden_m: tl.int64,
    stride_hidden_k,
    weight_ptr,
    stride_weight_n: tl.int64,
    stride_weight_k,
    labels_ptr,
    stride_labels,
    bias_ptr,
    maximum_ptr,
    stride_maximum,
    accu_ptr,
    stride_accu,
    d_entropy_ptr,
    stride_d_entropy,
    d_logprobs_ptr,
    stride_d_logprobs,
    reduction: int,
    entropy_b_ptr,
    stride_entropy_b,
    d_hidden_ptr,
    stride_d_hidden_m: tl.int64,
    stride_d_hidden_k,
    d_weight_ptr,
    stride_d_weight_n: tl.int64,
    stride_d_weight_k,
    d_bias_ptr,
    rcp_temperature: tl.float32,
    softcap: tl.float32,
    inv_softcap: tl.float32,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    USE_TMA: tl.constexpr,
    TOPK: tl.constexpr = 1,
    HAS_BIAS: tl.constexpr = False,
    COMPUTE_BIAS_GRAD: tl.constexpr = False,
    HAS_SOFTCAP: tl.constexpr = False,
):
    """
    backward mainloop, where d_logits & d_hidden & d_weight are fused
    """
    # block swizzling
    # pid = tl.program_id(axis=0)
    # num_pid_m = tl.cdiv(num_tokens, BLOCK_SIZE_M)
    # pid_m = pid % num_pid_m
    # pid_n = pid // num_pid_m

    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(num_tokens, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(vocab_size, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    start_offs_am = pid_m * BLOCK_SIZE_M
    offs_am = start_offs_am + tl.arange(0, BLOCK_SIZE_M)
    start_offs_bn = pid_n * BLOCK_SIZE_N
    offs_bn = start_offs_bn + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    if USE_TMA:
        # using TMA and device-side descriptor creation
        hidden_desc = tl.make_tensor_descriptor(
            hidden_ptr,
            shape=[num_tokens, hidden_size],
            strides=[stride_hidden_m, 1],
            block_shape=[BLOCK_SIZE_M, BLOCK_SIZE_K],
        )

        weight_desc = tl.make_tensor_descriptor(
            weight_ptr,
            shape=[vocab_size, hidden_size],
            strides=[stride_weight_n, 1],
            block_shape=[BLOCK_SIZE_N, BLOCK_SIZE_K],
        )

    maximum_ptrs = maximum_ptr + offs_am * stride_maximum
    maximum = tl.load(maximum_ptrs, mask=offs_am < num_tokens, other=0.0)
    accu_ptrs = accu_ptr + offs_am * stride_accu
    accu = tl.load(accu_ptrs, mask=offs_am < num_tokens, other=1e-6)  # epsilon to avoid division by zero
    accu_rcp = tl.fdiv(1.0, accu)

    d_entropy_ptrs = d_entropy_ptr + offs_am * stride_d_entropy
    d_entropy = tl.load(d_entropy_ptrs, mask=offs_am < num_tokens, other=0.0)
    if reduction == 0:  # none
        d_logprobs_ptrs = d_logprobs_ptr + offs_am * stride_d_logprobs
        d_logprobs = tl.load(d_logprobs_ptrs, mask=offs_am < num_tokens, other=0.0)
    elif reduction == 1:  # sum
        d_logprobs = tl.load(d_logprobs_ptr)
        d_logprobs = tl.broadcast_to(d_logprobs, (BLOCK_SIZE_M,))
    else:  # mean
        d_logprobs = tl.fdiv(tl.load(d_logprobs_ptr), num_tokens.to(tl.float32))
        d_logprobs = tl.broadcast_to(d_logprobs, (BLOCK_SIZE_M,))
    d_logprobs = -1 * d_logprobs

    entropy_b_ptrs = entropy_b_ptr + offs_am * stride_entropy_b
    entropy_b = tl.load(entropy_b_ptrs, mask=offs_am < num_tokens, other=0.0)

    if not USE_TMA:
        hidden_ptrs = hidden_ptr + (offs_am[:, None] * stride_hidden_m + offs_k[None, :] * stride_hidden_k)
        # weight_ptrs = weight_ptr + (offs_k[:, None] * stride_weight_k + offs_bn[None, :] * stride_weight_n)
        weight_ptrs = weight_ptr + (offs_bn[:, None] * stride_weight_n + offs_k[None, :] * stride_weight_k)
    labels_ptrs = labels_ptr + offs_am * stride_labels
    labels = tl.load(labels_ptrs, mask=offs_am < num_tokens, other=0)

    d_hidden_ptrs = d_hidden_ptr + offs_am[:, None] * stride_d_hidden_m + offs_k[None, :] * stride_d_hidden_k
    # d_weight_ptrs = d_weight_ptr + offs_k[:, None] * stride_d_weight_k + offs_bn[None, :] * stride_d_weight_n
    d_weight_ptrs = d_weight_ptr + offs_bn[:, None] * stride_d_weight_n + offs_k[None, :] * stride_d_weight_k

    logits = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(hidden_size, BLOCK_SIZE_K)):
        if USE_TMA:
            start_offs_k = k * BLOCK_SIZE_K
            _hidden = hidden_desc.load([start_offs_am, start_offs_k])
            _weight = weight_desc.load([start_offs_bn, start_offs_k])
        else:
            _hidden = tl.load(
                hidden_ptrs,
                mask=(offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K) & (offs_am[:, None] < num_tokens),
                other=0.0,
            )
            _weight = tl.load(
                weight_ptrs,
                mask=(offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K) & (offs_bn[:, None] < vocab_size),
                other=0.0,
            )
            hidden_ptrs += BLOCK_SIZE_K * stride_hidden_k
            weight_ptrs += BLOCK_SIZE_K * stride_weight_k

        logits = tl.dot(_hidden, _weight.T, logits)

    if not USE_TMA:
        hidden_ptrs -= hidden_size * stride_hidden_k
        weight_ptrs -= hidden_size * stride_weight_k

    if HAS_BIAS:
        _bias = tl.load(bias_ptr + offs_bn, mask=offs_bn < vocab_size, other=0.0)
        logits += _bias[None, :]

    # apply optional softcap and scale logits by temperature
    if HAS_SOFTCAP:
        tanh_val = libdevice.tanh(logits * inv_softcap)
        logits = tanh_val * (softcap * rcp_temperature)
    else:
        logits *= rcp_temperature

    exp_logits = tl.exp(logits - maximum[:, None])

    d_logits = _selected_logprob_grad(
        exp_logits * accu_rcp[:, None],
        labels,
        d_logprobs,
        labels_ptr,
        stride_labels,
        d_logprobs_ptr,
        stride_d_logprobs,
        offs_am,
        offs_bn + rank * vocab_size,
        num_tokens,
        TOPK,
        BLOCK_SIZE_M,
    )
    d_logits += d_entropy[:, None] * (-exp_logits * accu_rcp[:, None]) * (logits - entropy_b[:, None])

    # apply softcap chain rule and scale d_logits by temperature
    if HAS_SOFTCAP:
        d_logits *= (1.0 - tanh_val * tanh_val) * rcp_temperature
    else:
        d_logits *= rcp_temperature

    valid_mn = (offs_am[:, None] < num_tokens) & (offs_bn[None, :] < vocab_size)
    d_logits = tl.where(valid_mn, d_logits, 0.0)

    if COMPUTE_BIAS_GRAD:
        _d_bias = tl.sum(d_logits, axis=0)
        tl.atomic_add(d_bias_ptr + offs_bn, _d_bias, mask=offs_bn < vocab_size)

    # loop for d_weight & d_hidden
    for k in range(0, tl.cdiv(hidden_size, BLOCK_SIZE_K)):
        start_offs_k = k * BLOCK_SIZE_K
        if USE_TMA:
            _hidden = hidden_desc.load([start_offs_am, start_offs_k])
        else:
            _hidden = tl.load(
                hidden_ptrs,
                mask=(offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K) & (offs_am[:, None] < num_tokens),
                other=0.0,
            )
            # _d_weight = tl.dot(tl.trans(_hidden).to(tl.float32), d_logits)
            # tl.atomic_add(d_weight_ptrs,
            #               _d_weight,
            #               mask=(offs_k[:, None] < hidden_size - k * BLOCK_SIZE_K) & (offs_bn[None, :] < vocab_size))
        _d_weight = tl.dot(d_logits.trans(), _hidden.to(tl.float32))
        tl.atomic_add(
            d_weight_ptrs,
            _d_weight,
            mask=(offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K) & (offs_bn[:, None] < vocab_size),
        )

        if USE_TMA:
            _weight = weight_desc.load([start_offs_bn, start_offs_k])
        else:
            # _weight = tl.load(
            #     weight_ptrs,
            #     mask=(offs_k[:, None] < hidden_size - k * BLOCK_SIZE_K) & (offs_bn[None, :] < vocab_size),
            #     other=0.0
            # )
            # _d_hidden = tl.dot(d_logits, tl.trans(_weight).to(tl.float32))
            _weight = tl.load(
                weight_ptrs,
                mask=(offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K) & (offs_bn[:, None] < vocab_size),
                other=0.0,
            )
        _d_hidden = tl.dot(d_logits, _weight.to(tl.float32))
        tl.atomic_add(
            d_hidden_ptrs,
            _d_hidden,
            mask=(offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K) & (offs_am[:, None] < num_tokens),
        )

        if not USE_TMA:
            hidden_ptrs += BLOCK_SIZE_K * stride_hidden_k
            weight_ptrs += BLOCK_SIZE_K * stride_weight_k
        d_hidden_ptrs += BLOCK_SIZE_K * stride_d_hidden_k
        d_weight_ptrs += BLOCK_SIZE_K * stride_d_weight_k


@triton.autotune(
    configs=[
        triton.Config(
            {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 16},
            num_stages=3,
            num_warps=8,
        ),
    ],
    key=["num_tokens", "hidden_size", "vocab_size"],
)
@triton.jit
def efficient_entropy_backward_kernel_d_hidden(
    num_tokens: int,
    hidden_size: int,
    vocab_size: int,
    rank: int,
    hidden_ptr,
    stride_hidden_m: tl.int64,
    stride_hidden_k,
    weight_ptr,
    stride_weight_n: tl.int64,
    stride_weight_k,
    labels_ptr,
    stride_labels,
    maximum_ptr,
    stride_maximum,
    accu_ptr,
    stride_accu,
    d_entropy_ptr,
    stride_d_entropy,
    d_logprobs_ptr,
    stride_d_logprobs,
    reduction: int,
    entropy_b_ptr,
    stride_entropy_b,
    d_hidden_ptr,
    stride_d_hidden_m: tl.int64,
    stride_d_hidden_k,
    rcp_temperature: tl.float32,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    """
    backward d_hidden
    """
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(num_tokens, BLOCK_SIZE_M)
    pid_m = pid % num_pid_m
    pid_k = pid // num_pid_m

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    result_offs_k = pid_k * BLOCK_SIZE_K + offs_k

    maximum = tl.load(maximum_ptr + offs_m * stride_maximum, mask=offs_m < num_tokens, other=0.0)
    accu = tl.load(accu_ptr + offs_m * stride_accu, mask=offs_m < num_tokens, other=1e-6)
    accu_rcp = tl.fdiv(1.0, accu)
    d_entropy = tl.load(d_entropy_ptr + offs_m * stride_d_entropy, mask=offs_m < num_tokens, other=0.0)
    if reduction == 0:
        d_logprobs = tl.load(d_logprobs_ptr + offs_m * stride_d_logprobs, mask=offs_m < num_tokens, other=0.0)
    elif reduction == 1:
        d_logprobs = tl.load(d_logprobs_ptr)
        d_logprobs = tl.broadcast_to(d_logprobs, (BLOCK_SIZE_M,))
    else:
        d_logprobs = tl.fdiv(tl.load(d_logprobs_ptr), num_tokens.to(tl.float32))
        d_logprobs = tl.broadcast_to(d_logprobs, (BLOCK_SIZE_M,))
    d_logprobs = -1 * d_logprobs

    entropy_b = tl.load(entropy_b_ptr + offs_m * stride_entropy_b, mask=offs_m < num_tokens, other=0.0)
    labels = tl.load(labels_ptr + offs_m * stride_labels, mask=offs_m < num_tokens, other=0)

    # iterate over vocab_size
    d_hidden = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_K), dtype=tl.float32)
    for n in range(0, tl.cdiv(vocab_size, BLOCK_SIZE_N)):
        offs_n = n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

        hidden_ptrs = hidden_ptr + (offs_m[:, None] * stride_hidden_m + offs_k[None, :] * stride_hidden_k)
        weight_ptrs = weight_ptr + (offs_n[:, None] * stride_weight_n + offs_k[None, :] * stride_weight_k)

        # iterate over hidden_size to get logits
        logits = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for k in range(0, tl.cdiv(hidden_size, BLOCK_SIZE_K)):
            _hidden = tl.load(
                hidden_ptrs,
                mask=(offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K) & (offs_m[:, None] < num_tokens),
                other=0.0,
            )
            _weight = tl.load(
                weight_ptrs,
                mask=(offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K) & (offs_n[:, None] < vocab_size),
                other=0.0,
            )

            logits = tl.dot(_hidden, _weight.trans(), logits)

            hidden_ptrs += BLOCK_SIZE_K * stride_hidden_k
            weight_ptrs += BLOCK_SIZE_K * stride_weight_k

        # scale logits by temperature
        logits *= rcp_temperature

        exp_logits = tl.exp(logits - maximum[:, None])

        mask = (offs_n + rank * vocab_size)[None, :] == labels[:, None]
        d_logits = d_logprobs[:, None] * (exp_logits * accu_rcp[:, None] - mask)
        d_logits += d_entropy[:, None] * (-exp_logits * accu_rcp[:, None]) * (logits - entropy_b[:, None])

        # scale d_logits
        d_logits *= rcp_temperature

        # calculate d_hidden
        weight_ptrs = weight_ptr + (offs_n[:, None] * stride_weight_n + result_offs_k[None, :] * stride_weight_k)
        _weight = tl.load(
            weight_ptrs, mask=(result_offs_k[None, :] < hidden_size) & (offs_n[:, None] < vocab_size), other=0.0
        )
        d_hidden = tl.dot(d_logits.to(weight_ptr.dtype.element_ty), _weight, d_hidden)

    # write back
    tl.store(
        d_hidden_ptr + offs_m[:, None] * stride_d_hidden_m + result_offs_k[None, :] * stride_d_hidden_k,
        d_hidden,
        mask=(offs_m[:, None] < num_tokens) & (result_offs_k[None, :] < hidden_size),
    )


@triton.autotune(
    configs=[
        triton.Config(
            {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 16},
            num_stages=3,
            num_warps=8,
        ),
    ],
    key=["num_tokens", "hidden_size", "vocab_size"],
)
@triton.jit
def efficient_entropy_backward_kernel_d_weight(
    num_tokens: int,
    hidden_size: int,
    vocab_size: int,
    rank: int,
    hidden_ptr,
    stride_hidden_m: tl.int64,
    stride_hidden_k,
    weight_ptr,
    stride_weight_n: tl.int64,
    stride_weight_k,
    labels_ptr,
    stride_labels,
    maximum_ptr,
    stride_maximum,
    accu_ptr,
    stride_accu,
    d_entropy_ptr,
    stride_d_entropy,
    d_logprobs_ptr,
    stride_d_logprobs,
    reduction: int,
    entropy_b_ptr,
    stride_entropy_b,
    d_weight_ptr,
    stride_d_weight_n: tl.int64,
    stride_d_weight_k,
    rcp_temperature: tl.float32,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_n = tl.cdiv(vocab_size, BLOCK_SIZE_N)
    pid_n = pid % num_pid_n
    pid_k = pid // num_pid_n

    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    result_offs_k = pid_k * BLOCK_SIZE_K + offs_k

    d_weight = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_K), dtype=tl.float32)
    for m in range(0, tl.cdiv(num_tokens, BLOCK_SIZE_M)):
        offs_m = m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)

        maximum = tl.load(maximum_ptr + offs_m * stride_maximum, mask=offs_m < num_tokens, other=0.0)
        accu = tl.load(accu_ptr + offs_m * stride_accu, mask=offs_m < num_tokens, other=1e-6)
        accu_rcp = tl.fdiv(1.0, accu)
        d_entropy = tl.load(d_entropy_ptr + offs_m * stride_d_entropy, mask=offs_m < num_tokens, other=0.0)
        if reduction == 0:
            d_logprobs = tl.load(d_logprobs_ptr + offs_m * stride_d_logprobs, mask=offs_m < num_tokens, other=0.0)
        elif reduction == 1:
            d_logprobs = tl.load(d_logprobs_ptr)
            d_logprobs = tl.broadcast_to(d_logprobs, (BLOCK_SIZE_M,))
        else:
            d_logprobs = tl.fdiv(tl.load(d_logprobs_ptr), num_tokens.to(tl.float32))
            d_logprobs = tl.broadcast_to(d_logprobs, (BLOCK_SIZE_M,))
        d_logprobs = -1 * d_logprobs

        entropy_b = tl.load(entropy_b_ptr + offs_m * stride_entropy_b, mask=offs_m < num_tokens, other=0.0)
        labels = tl.load(labels_ptr + offs_m * stride_labels, mask=offs_m < num_tokens, other=0)

        hidden_ptrs = hidden_ptr + (offs_m[:, None] * stride_hidden_m + offs_k[None, :] * stride_hidden_k)
        weight_ptrs = weight_ptr + (offs_n[:, None] * stride_weight_n + offs_k[None, :] * stride_weight_k)

        logits = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for k in range(0, tl.cdiv(hidden_size, BLOCK_SIZE_K)):
            _hidden = tl.load(
                hidden_ptrs,
                mask=(offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K) & (offs_m[:, None] < num_tokens),
                other=0.0,
            )
            _weight = tl.load(
                weight_ptrs,
                mask=(offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K) & (offs_n[:, None] < vocab_size),
                other=0.0,
            )

            logits = tl.dot(_hidden, _weight.trans(), logits)

            hidden_ptrs += BLOCK_SIZE_K * stride_hidden_k
            weight_ptrs += BLOCK_SIZE_K * stride_weight_k

        logits *= rcp_temperature

        exp_logits = tl.exp(logits - maximum[:, None])

        mask = (offs_n + rank * vocab_size)[None, :] == labels[:, None]
        d_logits = d_logprobs[:, None] * (exp_logits * accu_rcp[:, None] - mask)
        d_logits += d_entropy[:, None] * (-exp_logits * accu_rcp[:, None]) * (logits - entropy_b[:, None])

        d_logits *= rcp_temperature

        hidden_ptrs = hidden_ptr + (offs_m[:, None] * stride_hidden_m + result_offs_k[None, :] * stride_hidden_k)
        _hidden = tl.load(
            hidden_ptrs, mask=(result_offs_k[None, :] < hidden_size) & (offs_m[:, None] < num_tokens), other=0.0
        )
        d_weight = tl.dot(d_logits.to(d_weight_ptr.dtype.element_ty).trans(), _hidden, d_weight)

    # write back
    tl.store(
        d_weight_ptr + offs_n[:, None] * stride_d_weight_n + result_offs_k[None, :] * stride_d_weight_k,
        d_weight,
        mask=(offs_n[:, None] < vocab_size) & (result_offs_k[None, :] < hidden_size),
    )


# NOTE: split tile from d_logits' perspective
@triton.autotune(
    configs=[
        triton.Config(
            {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 16},
            num_stages=3,
            num_warps=8,
        ),
    ],
    key=["num_tokens", "hidden_size", "vocab_size", "HAS_BIAS", "COMPUTE_BIAS_GRAD", "HAS_SOFTCAP"],
    reset_to_zero=["d_bias_ptr"],
)
@triton.jit
def efficient_entropy_backward_kernel_general_d_logits(
    num_tokens: int,
    hidden_size: int,
    vocab_size: int,
    rank: int,
    hidden_ptr,
    stride_hidden_m: tl.int64,
    stride_hidden_k,
    weight_ptr,
    stride_weight_n: tl.int64,
    stride_weight_k,
    labels_ptr,
    stride_labels,
    bias_ptr,
    maximum_ptr,
    stride_maximum,
    accu_ptr,
    stride_accu,
    d_entropy_ptr,
    stride_d_entropy,
    d_logprobs_ptr,
    stride_d_logprobs,
    reduction: int,
    entropy_b_ptr,
    stride_entropy_b,
    d_logits_ptr,
    stride_d_logits_m: tl.int64,
    stride_d_logits_n,
    d_bias_ptr,
    rcp_temperature: tl.float32,
    softcap: tl.float32,
    inv_softcap: tl.float32,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    USE_TMA: tl.constexpr,
    TOPK: tl.constexpr = 1,
    HAS_BIAS: tl.constexpr = False,
    COMPUTE_BIAS_GRAD: tl.constexpr = False,
    HAS_SOFTCAP: tl.constexpr = False,
):
    """
    backward d_logits
    """
    # block swizzling
    # pid = tl.program_id(axis=0)
    # num_pid_m = tl.cdiv(num_tokens, BLOCK_SIZE_M)
    # pid_m = pid % num_pid_m
    # pid_n = pid // num_pid_m

    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(num_tokens, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(vocab_size, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    start_offs_am = pid_m * BLOCK_SIZE_M
    offs_am = start_offs_am + tl.arange(0, BLOCK_SIZE_M)
    start_offs_bn = pid_n * BLOCK_SIZE_N
    offs_bn = start_offs_bn + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    maximum_ptrs = maximum_ptr + offs_am * stride_maximum
    maximum = tl.load(maximum_ptrs, mask=offs_am < num_tokens, other=0.0)
    accu_ptrs = accu_ptr + offs_am * stride_accu
    accu = tl.load(accu_ptrs, mask=offs_am < num_tokens, other=1e-6)  # epsilon to avoid division by zero
    accu_rcp = tl.fdiv(1.0, accu)

    d_entropy_ptrs = d_entropy_ptr + offs_am * stride_d_entropy
    d_entropy = tl.load(d_entropy_ptrs, mask=offs_am < num_tokens, other=0.0)
    if reduction == 0:  # none
        d_logprobs_ptrs = d_logprobs_ptr + offs_am * stride_d_logprobs
        d_logprobs = tl.load(d_logprobs_ptrs, mask=offs_am < num_tokens, other=0.0)
    elif reduction == 1:  # sum
        d_logprobs = tl.load(d_logprobs_ptr)
        d_logprobs = tl.broadcast_to(d_logprobs, (BLOCK_SIZE_M,))
    else:  # mean
        d_logprobs = tl.fdiv(tl.load(d_logprobs_ptr), num_tokens.to(tl.float32))
        d_logprobs = tl.broadcast_to(d_logprobs, (BLOCK_SIZE_M,))
    d_logprobs = -1 * d_logprobs

    entropy_b_ptrs = entropy_b_ptr + offs_am * stride_entropy_b
    entropy_b = tl.load(entropy_b_ptrs, mask=offs_am < num_tokens, other=0.0)

    labels_ptrs = labels_ptr + offs_am * stride_labels
    labels = tl.load(labels_ptrs, mask=offs_am < num_tokens, other=0)

    logits = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    if USE_TMA:
        # using TMA and device-side descriptor creation
        hidden_desc = tl.make_tensor_descriptor(
            hidden_ptr,
            shape=[num_tokens, hidden_size],
            strides=[stride_hidden_m, 1],
            block_shape=[BLOCK_SIZE_M, BLOCK_SIZE_K],
        )
        weight_desc = tl.make_tensor_descriptor(
            weight_ptr,
            shape=[vocab_size, hidden_size],
            strides=[stride_weight_n, 1],
            block_shape=[BLOCK_SIZE_N, BLOCK_SIZE_K],
        )
    else:
        hidden_ptrs = hidden_ptr + (offs_am[:, None] * stride_hidden_m + offs_k[None, :] * stride_hidden_k)
        # weight_ptrs = weight_ptr + (offs_k[:, None] * stride_weight_k + offs_bn[None, :] * stride_weight_n)
        weight_ptrs = weight_ptr + (offs_bn[:, None] * stride_weight_n + offs_k[None, :] * stride_weight_k)

    for k in range(0, tl.cdiv(hidden_size, BLOCK_SIZE_K)):
        if USE_TMA:
            start_offs_k = k * BLOCK_SIZE_K
            _hidden = hidden_desc.load([start_offs_am, start_offs_k])
            _weight = weight_desc.load([start_offs_bn, start_offs_k])
        else:
            _hidden = tl.load(
                hidden_ptrs,
                mask=(offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K) & (offs_am[:, None] < num_tokens),
                other=0.0,
            )
            _weight = tl.load(
                weight_ptrs,
                mask=(offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K) & (offs_bn[:, None] < vocab_size),
                other=0.0,
            )
            hidden_ptrs += BLOCK_SIZE_K * stride_hidden_k
            weight_ptrs += BLOCK_SIZE_K * stride_weight_k
        logits = tl.dot(_hidden, _weight.T, logits)

    if not USE_TMA:
        hidden_ptrs -= hidden_size * stride_hidden_k
        weight_ptrs -= hidden_size * stride_weight_k

    if HAS_BIAS:
        _bias = tl.load(bias_ptr + offs_bn, mask=offs_bn < vocab_size, other=0.0)
        logits += _bias[None, :]

    # apply optional softcap and scale logits by temperature
    if HAS_SOFTCAP:
        tanh_val = libdevice.tanh(logits * inv_softcap)
        logits = tanh_val * (softcap * rcp_temperature)
    else:
        logits *= rcp_temperature

    exp_logits = tl.exp(logits - maximum[:, None])

    d_logits = _selected_logprob_grad(
        exp_logits * accu_rcp[:, None],
        labels,
        d_logprobs,
        labels_ptr,
        stride_labels,
        d_logprobs_ptr,
        stride_d_logprobs,
        offs_am,
        offs_bn + rank * vocab_size,
        num_tokens,
        TOPK,
        BLOCK_SIZE_M,
    )
    d_logits += d_entropy[:, None] * (-exp_logits * accu_rcp[:, None]) * (logits - entropy_b[:, None])

    # apply softcap chain rule and scale d_logits by temperature
    if HAS_SOFTCAP:
        d_logits *= (1.0 - tanh_val * tanh_val) * rcp_temperature
    else:
        d_logits *= rcp_temperature

    # store d_logits
    valid_mn = (offs_am[:, None] < num_tokens) & (offs_bn[None, :] < vocab_size)
    d_logits_ptrs = d_logits_ptr + offs_am[:, None] * stride_d_logits_m + offs_bn[None, :] * stride_d_logits_n
    tl.store(
        d_logits_ptrs,
        d_logits,  # will be implicitly converted to d_logits_ptrs.dtype.element_ty
        mask=valid_mn,
    )

    if COMPUTE_BIAS_GRAD:
        _d_bias = tl.sum(tl.where(valid_mn, d_logits, 0.0), axis=0)
        tl.atomic_add(d_bias_ptr + offs_bn, _d_bias, mask=offs_bn < vocab_size)


@triton.autotune(
    configs=[
        triton.Config(
            {"BLOCK_SIZE_M": 256, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 4, "NUM_XCDS": 8},
            num_stages=2,
            num_warps=8,
        ),
    ]
    if _IS_HIP
    else [
        triton.Config(
            {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 16},
            num_stages=3,
            num_warps=8,
        ),
    ],
    key=["num_tokens", "hidden_size", "vocab_size", "HAS_BIAS", "COMPUTE_BIAS_GRAD", "HAS_SOFTCAP"],
)
@triton.jit
def efficient_entropy_backward_kernel_general_d_logits_split_N(
    split_idx: int,
    num_tokens: int,
    hidden_size: int,
    vocab_size: int,
    vocab_per_split: int,
    rank: int,
    hidden_ptr,
    stride_hidden_m: tl.int64,
    stride_hidden_k,
    weight_ptr,
    stride_weight_n: tl.int64,
    stride_weight_k,
    labels_ptr,
    stride_labels,
    bias_ptr,
    maximum_ptr,
    stride_maximum,
    accu_ptr,
    stride_accu,
    d_entropy_ptr,
    stride_d_entropy,
    d_logprobs_ptr,
    stride_d_logprobs,
    reduction: int,
    entropy_b_ptr,
    stride_entropy_b,
    d_logits_ptr,
    stride_d_logits_m: tl.int64,
    stride_d_logits_n,
    d_bias_ptr,
    rcp_temperature: tl.float32,
    softcap: tl.float32,
    inv_softcap: tl.float32,
    sorted_labels_ptr,
    sorted_grads_ptr,
    grad_sum_ptr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    USE_TMA: tl.constexpr,
    TOPK: tl.constexpr = 1,
    SEARCH_POW2: tl.constexpr = 1,
    SPARSE_SCATTER: tl.constexpr = False,
    HAS_BIAS: tl.constexpr = False,
    COMPUTE_BIAS_GRAD: tl.constexpr = False,
    HAS_SOFTCAP: tl.constexpr = False,
    NUM_XCDS: tl.constexpr = 1,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(num_tokens, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(vocab_per_split, BLOCK_SIZE_N)
    if NUM_XCDS > 1:
        # contiguous pid range per XCD so programs sharing hidden/weight tiles share one XCD L2
        total_pids = num_pid_m * num_pid_n
        if total_pids % NUM_XCDS == 0:
            pid = (pid % NUM_XCDS) * (total_pids // NUM_XCDS) + pid // NUM_XCDS
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    start_offs_am = pid_m * BLOCK_SIZE_M
    offs_am = start_offs_am + tl.arange(0, BLOCK_SIZE_M)
    start_offs_bn = split_idx * vocab_per_split + pid_n * BLOCK_SIZE_N
    offs_bn = start_offs_bn + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    maximum = tl.load(maximum_ptr + offs_am * stride_maximum, mask=offs_am < num_tokens, other=0.0)
    accu = tl.load(accu_ptr + offs_am * stride_accu, mask=offs_am < num_tokens, other=1e-6)
    accu_rcp = tl.fdiv(1.0, accu)
    d_entropy = tl.load(d_entropy_ptr + offs_am * stride_d_entropy, mask=offs_am < num_tokens, other=0.0)
    if reduction == 0:
        d_logprobs = tl.load(d_logprobs_ptr + offs_am * stride_d_logprobs, mask=offs_am < num_tokens, other=0.0)
    elif reduction == 1:
        d_logprobs = tl.load(d_logprobs_ptr)
        d_logprobs = tl.broadcast_to(d_logprobs, (BLOCK_SIZE_M,))
    else:
        d_logprobs = tl.fdiv(tl.load(d_logprobs_ptr), num_tokens.to(tl.float32))
        d_logprobs = tl.broadcast_to(d_logprobs, (BLOCK_SIZE_M,))
    d_logprobs = -1 * d_logprobs
    entropy_b = tl.load(entropy_b_ptr + offs_am * stride_entropy_b, mask=offs_am < num_tokens, other=0.0)
    labels = tl.load(labels_ptr + offs_am * stride_labels, mask=offs_am < num_tokens, other=0)

    logits = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    vocab_right_bound = min((split_idx + 1) * vocab_per_split, vocab_size)
    if USE_TMA:
        # using TMA and device-side descriptor creation
        hidden_desc = tl.make_tensor_descriptor(
            hidden_ptr,
            shape=[num_tokens, hidden_size],
            strides=[stride_hidden_m, 1],
            block_shape=[BLOCK_SIZE_M, BLOCK_SIZE_K],
        )
        weight_desc = tl.make_tensor_descriptor(
            weight_ptr,
            shape=[vocab_size, hidden_size],
            strides=[stride_weight_n, 1],
            block_shape=[BLOCK_SIZE_N, BLOCK_SIZE_K],
        )
    else:
        hidden_ptrs = hidden_ptr + (offs_am[:, None] * stride_hidden_m + offs_k[None, :] * stride_hidden_k)
        weight_ptrs = weight_ptr + (offs_bn[:, None] * stride_weight_n + offs_k[None, :] * stride_weight_k)

    for k in range(0, tl.cdiv(hidden_size, BLOCK_SIZE_K)):
        if USE_TMA:
            start_offs_k = k * BLOCK_SIZE_K
            _hidden = hidden_desc.load([start_offs_am, start_offs_k])
            _weight = weight_desc.load([start_offs_bn, start_offs_k])
        else:
            _hidden = tl.load(
                hidden_ptrs,
                mask=(offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K) & (offs_am[:, None] < num_tokens),
                other=0.0,
            )
            _weight = tl.load(
                weight_ptrs,
                mask=(offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K) & (offs_bn[:, None] < vocab_right_bound),
                other=0.0,
            )
            hidden_ptrs += BLOCK_SIZE_K * stride_hidden_k
            weight_ptrs += BLOCK_SIZE_K * stride_weight_k
        logits = tl.dot(_hidden, _weight.T, logits)

    if HAS_BIAS:
        _bias = tl.load(bias_ptr + offs_bn, mask=offs_bn < vocab_right_bound, other=0.0)
        logits += _bias[None, :]

    if HAS_SOFTCAP:
        tanh_val = libdevice.tanh(logits * inv_softcap)
        logits = tanh_val * (softcap * rcp_temperature)
    else:
        logits *= rcp_temperature

    exp_logits = tl.exp(logits - maximum[:, None])

    if TOPK == 1:
        d_logits = _selected_logprob_grad(
            exp_logits * accu_rcp[:, None],
            labels,
            d_logprobs,
            labels_ptr,
            stride_labels,
            d_logprobs_ptr,
            stride_d_logprobs,
            offs_am,
            offs_bn + rank * vocab_size,
            num_tokens,
            TOPK,
            BLOCK_SIZE_M,
        )
    else:
        # Dense part: -sum_q(dlogprob_q) * softmax.
        row_mask = offs_am < num_tokens
        grad_sum = tl.load(grad_sum_ptr + offs_am, mask=row_mask, other=0.0)
        d_logits = (-grad_sum)[:, None] * (exp_logits * accu_rcp[:, None])
        if not SPARSE_SCATTER:
            # Sparse part in-tile: +dlogprob_q at each owned label, walked through the per-row sorted
            # label list (duplicates hit the same column repeatedly). Work scales with hits, not TOPK.
            row_base = offs_am.to(tl.int64) * TOPK
            tile_hi = min(start_offs_bn + BLOCK_SIZE_N, vocab_right_bound)
            cursor = _topk_lower_bound(sorted_labels_ptr, row_base, row_mask, start_offs_bn, TOPK, SEARCH_POW2)
            lab = tl.load(sorted_labels_ptr + row_base + cursor, mask=row_mask & (cursor < TOPK), other=2147483647)
            hit = lab < tile_hi
            while tl.max(hit.to(tl.int32), axis=0) > 0:
                g = tl.load(sorted_grads_ptr + row_base + cursor, mask=hit, other=0.0)
                d_logits += tl.where(offs_bn[None, :] == lab[:, None], g[:, None], 0.0)
                cursor += hit.to(tl.int32)
                lab = tl.load(
                    sorted_labels_ptr + row_base + cursor, mask=row_mask & (cursor < TOPK), other=2147483647
                )
                hit = lab < tile_hi
        # else: the per-label +dlogprob_q terms are applied by _topk_label_scatter_kernel afterwards.
    d_logits += d_entropy[:, None] * (-exp_logits * accu_rcp[:, None]) * (logits - entropy_b[:, None])

    if HAS_SOFTCAP:
        d_logits *= (1.0 - tanh_val * tanh_val) * rcp_temperature
    else:
        d_logits *= rcp_temperature

    # filter d_logits with mask
    result_offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    mask = (offs_am[:, None] < num_tokens) & (result_offs_n[None, :] < vocab_per_split)

    tl.store(
        d_logits_ptr + offs_am[:, None] * stride_d_logits_m + result_offs_n[None, :] * stride_d_logits_n, d_logits, mask
    )

    if COMPUTE_BIAS_GRAD:
        valid_mn = (offs_am[:, None] < num_tokens) & (offs_bn[None, :] < vocab_right_bound)
        _d_bias = tl.sum(tl.where(valid_mn, d_logits, 0.0), axis=0)
        tl.atomic_add(d_bias_ptr + offs_bn, _d_bias, mask=offs_bn < vocab_right_bound)


@triton.jit
def _topk_label_scatter_kernel(
    scat_label_ptr,
    scat_grad_ptr,
    num_entries,
    TOPK: tl.constexpr,
    chunk_start,
    chunk_end,
    d_logits_ptr,
    stride_d_logits_m: tl.int64,
    d_bias_ptr,
    rcp_temperature: tl.float32,
    COMPUTE_BIAS_GRAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """d_logits[row, label - chunk_start] += dlogprob_total * rcp_T for the (deduplicated) labels of this chunk."""
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    in_range = idx < num_entries
    lab = tl.load(scat_label_ptr + idx, mask=in_range, other=-1)
    ok = in_range & (lab >= chunk_start) & (lab < chunk_end)
    g = tl.load(scat_grad_ptr + idx, mask=ok, other=0.0) * rcp_temperature
    row = idx // TOPK
    ptrs = d_logits_ptr + row * stride_d_logits_m + (lab - chunk_start)
    cur = tl.load(ptrs, mask=ok, other=0.0).to(tl.float32)
    tl.store(ptrs, (cur + g).to(d_logits_ptr.dtype.element_ty), mask=ok)
    if COMPUTE_BIAS_GRAD:
        tl.atomic_add(d_bias_ptr + lab, g, mask=ok)


def _dedup_topk_scatter(sorted_labels: torch.Tensor, sorted_grads: torch.Tensor, vocab_size: int):
    """Merge duplicate labels per row: the last slot of each equal-label run carries the run's grad sum;
    every other slot (and out-of-range labels) gets label -1 so the scatter never touches it."""
    topk = sorted_labels.shape[1]
    is_first = torch.ones_like(sorted_labels, dtype=torch.bool)
    is_first[:, 1:] = sorted_labels[:, 1:] != sorted_labels[:, :-1]
    is_last = torch.ones_like(sorted_labels, dtype=torch.bool)
    is_last[:, :-1] = is_first[:, 1:]
    slot = torch.arange(topk, device=sorted_labels.device, dtype=torch.int64).expand_as(sorted_labels)
    start = torch.cummax(torch.where(is_first, slot, torch.zeros_like(slot)), dim=1).values
    csum = torch.cumsum(sorted_grads, dim=1)
    before = torch.where(start > 0, torch.gather(csum, 1, (start - 1).clamp_(min=0)), torch.zeros_like(csum))
    run_total = torch.where(start == slot, sorted_grads, csum - before)
    keep = is_last & (sorted_labels >= 0) & (sorted_labels < vocab_size)
    scat_label = torch.where(keep, sorted_labels, torch.full_like(sorted_labels, -1)).contiguous()
    return scat_label, run_total.contiguous()


@triton.jit
def efficient_entropy_backward_d_logits_from_logits(
    split_left: int,
    chunk_width: int,
    num_tokens: int,
    vocab_size: int,
    rank: int,
    logits_ptr,
    stride_logits_m: tl.int64,
    labels_ptr,
    stride_labels,
    bias_ptr,
    maximum_ptr,
    accu_ptr,
    d_entropy_ptr,
    d_logprobs_ptr,
    stride_d_logprobs,
    reduction: int,
    entropy_b_ptr,
    d_logits_ptr,
    stride_d_logits_m: tl.int64,
    d_bias_ptr,
    rcp_temperature: tl.float32,
    softcap: tl.float32,
    inv_softcap: tl.float32,
    grad_sum_ptr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    TOPK: tl.constexpr = 1,
    SPARSE_SCATTER: tl.constexpr = False,
    HAS_BIAS: tl.constexpr = False,
    COMPUTE_BIAS_GRAD: tl.constexpr = False,
    HAS_SOFTCAP: tl.constexpr = False,
):
    """Element-wise d_logits epilogue over precomputed fp32 raw logits [M, chunk_width] (vendor GEMM).

    TOPK>1 requires SPARSE_SCATTER: only the dense -sum_q(dlogprob_q)*softmax term is written here; the
    per-label +dlogprob_q terms are added afterwards by _topk_label_scatter_kernel.
    """
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)
    offs_am = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_bn = split_left + offs_n
    row_mask = offs_am < num_tokens
    col_mask = offs_n < chunk_width
    mask = row_mask[:, None] & col_mask[None, :]

    maximum = tl.load(maximum_ptr + offs_am, mask=row_mask, other=0.0)
    accu = tl.load(accu_ptr + offs_am, mask=row_mask, other=1e-6)
    accu_rcp = tl.fdiv(1.0, accu)
    d_entropy = tl.load(d_entropy_ptr + offs_am, mask=row_mask, other=0.0)
    entropy_b = tl.load(entropy_b_ptr + offs_am, mask=row_mask, other=0.0)

    logits = tl.load(
        logits_ptr + offs_am[:, None] * stride_logits_m + offs_n[None, :], mask=mask, other=0.0
    ).to(tl.float32)

    if HAS_BIAS:
        _bias = tl.load(bias_ptr + offs_bn, mask=col_mask, other=0.0)
        logits += _bias[None, :]

    if HAS_SOFTCAP:
        tanh_val = libdevice.tanh(logits * inv_softcap)
        logits = tanh_val * (softcap * rcp_temperature)
    else:
        logits *= rcp_temperature

    exp_logits = tl.exp(logits - maximum[:, None])

    if TOPK == 1:
        if reduction == 0:
            d_logprobs = tl.load(d_logprobs_ptr + offs_am * stride_d_logprobs, mask=row_mask, other=0.0)
        elif reduction == 1:
            d_logprobs = tl.load(d_logprobs_ptr)
            d_logprobs = tl.broadcast_to(d_logprobs, (BLOCK_SIZE_M,))
        else:
            d_logprobs = tl.fdiv(tl.load(d_logprobs_ptr), num_tokens.to(tl.float32))
            d_logprobs = tl.broadcast_to(d_logprobs, (BLOCK_SIZE_M,))
        d_logprobs = -1 * d_logprobs
        labels = tl.load(labels_ptr + offs_am * stride_labels, mask=row_mask, other=0)
        d_logits = _selected_logprob_grad(
            exp_logits * accu_rcp[:, None],
            labels,
            d_logprobs,
            labels_ptr,
            stride_labels,
            d_logprobs_ptr,
            stride_d_logprobs,
            offs_am,
            offs_bn + rank * vocab_size,
            num_tokens,
            TOPK,
            BLOCK_SIZE_M,
        )
    else:
        tl.static_assert(SPARSE_SCATTER, "TOPK>1 vendor epilogue requires SPARSE_SCATTER")
        grad_sum = tl.load(grad_sum_ptr + offs_am, mask=row_mask, other=0.0)
        d_logits = (-grad_sum)[:, None] * (exp_logits * accu_rcp[:, None])
    d_logits += d_entropy[:, None] * (-exp_logits * accu_rcp[:, None]) * (logits - entropy_b[:, None])

    if HAS_SOFTCAP:
        d_logits *= (1.0 - tanh_val * tanh_val) * rcp_temperature
    else:
        d_logits *= rcp_temperature

    tl.store(d_logits_ptr + offs_am[:, None] * stride_d_logits_m + offs_n[None, :], d_logits, mask)

    if COMPUTE_BIAS_GRAD:
        _d_bias = tl.sum(tl.where(mask, d_logits, 0.0), axis=0)
        tl.atomic_add(d_bias_ptr + offs_bn, _d_bias, mask=col_mask)


# --- Split_Dlogits_N host pipeline knobs (measured on MI350X / gfx950) ---
_SPLIT_N_TARGET_WIDTH = int(os.environ.get("VERL_LCE_SPLIT_N_WIDTH", "8192"))
_ROCM_PREFER_ROCBLAS = os.environ.get("VERL_LCE_ROCBLAS", "1") == "1"
# Recompute the chunk logits with a vendor fp32-out GEMM + element-wise epilogue instead of the fused Triton kernel.
_SPLIT_N_VENDOR_LOGITS = os.environ.get("VERL_LCE_VENDOR_LOGITS", "1") == "1"
_EW_BLOCK_M = int(os.environ.get("VERL_LCE_EW_BM", "64"))
_EW_BLOCK_N = int(os.environ.get("VERL_LCE_EW_BN", "256"))
_EW_NUM_WARPS = int(os.environ.get("VERL_LCE_EW_WARPS", "4"))
# Decoupled widths for the vendor pipeline: the fp32 logits GEMM + epilogue run on ~8K sub-chunks (fastest
# fp32-out vendor kernel, bounded fp32 buffer) feeding a ~16K-wide bf16 d_logits chunk; dH / dW run once per
# wide chunk (dW tile count 64x20 = 5 full waves on 256 CUs; dH fp32 C traffic halved).
_SPLIT_N_WIDE_WIDTH = int(os.environ.get("VERL_LCE_WIDE_WIDTH", "16384"))
_SPLIT_N_WIDE_SUBCHUNKS = int(os.environ.get("VERL_LCE_WIDE_SUB", "2"))
# dH = d @ (W_chunk^T contiguous)^T and dW = d^T @ (hidden^T contiguous)^T hit faster vendor kernels on gfx950.
_SPLIT_N_WT_COPY = os.environ.get("VERL_LCE_WT_COPY", "1") == "1"
_SPLIT_N_HT_COPY = os.environ.get("VERL_LCE_HT_COPY", "1") == "1"
# dW^T = hidden^T @ d into a scratch [H, chunk] buffer, then a tiled transpose into d_weight[chunk].
_SPLIT_N_DW_T = os.environ.get("VERL_LCE_DW_T", "0") == "1"


def _split_n_vocab_chunks(vocab_size: int) -> tuple[int, int]:
    """Pick (vocab_per_split, num_splits): balanced chunks rounded up to a multiple of 128."""
    num_splits = max(1, round(vocab_size / _SPLIT_N_TARGET_WIDTH))
    vocab_per_split = triton.cdiv(triton.cdiv(vocab_size, num_splits), 128) * 128
    num_splits = triton.cdiv(vocab_size, vocab_per_split)
    return vocab_per_split, num_splits


@triton.jit
def _transpose_2d_kernel(src_ptr, dst_ptr, R, C, stride_src_r, stride_dst_r, BR: tl.constexpr, BC: tl.constexpr):
    """dst[c, r] = src[r, c] for a row-major [R, C] src (unit column stride) and [C, >=R] dst."""
    offs_r = tl.program_id(0) * BR + tl.arange(0, BR)
    offs_c = tl.program_id(1) * BC + tl.arange(0, BC)
    mask = (offs_r[:, None] < R) & (offs_c[None, :] < C)
    x = tl.load(src_ptr + offs_r[:, None].to(tl.int64) * stride_src_r + offs_c[None, :], mask=mask)
    tl.store(
        dst_ptr + offs_c[:, None].to(tl.int64) * stride_dst_r + offs_r[None, :], tl.trans(x), mask=tl.trans(mask)
    )


def _transpose_into(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """dst.copy_(src.T) via a tiled Triton transpose (~5x torch's strided copy on gfx950)."""
    rows, cols = src.shape
    assert dst.shape == (cols, rows) and src.stride(1) == 1 and dst.stride(1) == 1
    _transpose_2d_kernel[(triton.cdiv(rows, 128), triton.cdiv(cols, 64))](
        src, dst, rows, cols, src.stride(0), dst.stride(0), BR=128, BC=64, num_warps=4
    )
    return dst


def _split_n_wide_chunks(vocab_size: int) -> tuple[int, int, int]:
    """(vocab_per_split, num_splits, sub_width) for the decoupled vendor pipeline: wide dH/dW chunks that are
    a whole number of 128-aligned logits sub-chunks."""
    sub = max(1, _SPLIT_N_WIDE_SUBCHUNKS)
    num_splits = max(1, round(vocab_size / _SPLIT_N_WIDE_WIDTH))
    vocab_per_split = triton.cdiv(triton.cdiv(vocab_size, num_splits), 128 * sub) * 128 * sub
    num_splits = triton.cdiv(vocab_size, vocab_per_split)
    return vocab_per_split, num_splits, vocab_per_split // sub


class _PreferRocblas:
    """Temporarily prefer rocBLAS (torch's ``hipblas`` backend) for vendor GEMMs on ROCm."""

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.prev = None

    def __enter__(self):
        if self.enabled:
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.prev = torch.backends.cuda.preferred_blas_library()
                torch.backends.cuda.preferred_blas_library("hipblas")
        return self

    def __exit__(self, *exc):
        if self.enabled and self.prev is not None:
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                torch.backends.cuda.preferred_blas_library(self.prev)
        return False


# gfx950: TOPK>1 (gather/selected-grad epilogue heavier) prefers a 128x256 tile over the 256x256 TOPK==1 tile.
if _IS_HIP and HAVE_TRITON:
    _d_logits_split_N_topk_n = triton.autotune(
        configs=[
            triton.Config(
                {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 4, "NUM_XCDS": 8,
                 "waves_per_eu": 2},
                num_stages=2,
                num_warps=8,
            ),
        ],
        key=["num_tokens", "hidden_size", "vocab_size", "HAS_BIAS", "COMPUTE_BIAS_GRAD", "HAS_SOFTCAP"],
    )(efficient_entropy_backward_kernel_general_d_logits_split_N.fn)
else:
    _d_logits_split_N_topk_n = efficient_entropy_backward_kernel_general_d_logits_split_N


def efficient_entropy_backward(
    dlogprobs: torch.Tensor,
    dentropy: torch.Tensor,
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    maximum: torch.Tensor,
    acc: torch.Tensor,
    entropy_b: torch.Tensor,
    reduction: typing.Optional[int] = 2,
    should_return_fp32_grad: bool = False,
    temperature: typing.Optional[float] = 1.0,
    dist_process_group: typing.Optional[dist.ProcessGroup] = None,
    bias: typing.Optional[torch.Tensor] = None,
    softcap: typing.Optional[float] = None,
    bias_dtype: typing.Optional[torch.dtype] = None,
    compute_bias_grad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, typing.Optional[torch.Tensor]]:
    """
    backward host function
    """
    assert hidden.device.type != "cpu" and weight.device.type != "cpu" and labels.device.type != "cpu"
    assert weight.device == hidden.device and labels.device == hidden.device
    assert hidden.dim() == 2 and weight.dim() == 2 and labels.dim() in (1, 2)
    assert hidden.is_contiguous() and weight.is_contiguous() and labels.is_contiguous()
    assert hidden.shape[0] == labels.shape[0] and hidden.shape[1] == weight.shape[1]
    has_bias = bias is not None
    if has_bias:
        assert bias.device == hidden.device and bias.dim() == 1 and bias.shape[0] == weight.shape[0]
        assert bias.is_contiguous() and bias.dtype == torch.float32
    has_softcap = softcap is not None
    softcap_val = float(softcap) if has_softcap else 0.0
    inv_softcap_val = (1.0 / softcap_val) if has_softcap else 0.0
    bias_arg = bias if has_bias else hidden
    need_bias_grad = has_bias and compute_bias_grad
    target_bias_dtype = torch.float32 if should_return_fp32_grad else (bias_dtype or hidden.dtype)

    _rank = 0 if dist_process_group is None else dist.get_rank(dist_process_group)
    _world_size = 1 if dist_process_group is None else dist.get_world_size(dist_process_group)

    num_tokens, hidden_size = hidden.shape
    topk = labels.shape[1] if labels.ndim == 2 else 1
    vocab_size, hidden_size = weight.shape
    assert hidden_size % 128 == 0

    REDUCTION = get_entropy_reduction_enum(reduction)

    if REDUCTION == EntropyReductionEnum._None:
        assert dlogprobs.shape == labels.shape
    else:
        assert dlogprobs.dim() == 0

    assert dlogprobs.is_contiguous() and dentropy.is_contiguous()
    assert dlogprobs.device.type != "cpu" and dentropy.device.type != "cpu"
    assert dlogprobs.device == hidden.device and dlogprobs.device == dentropy.device
    assert dentropy.shape == (num_tokens,)

    # Accumulate vocabulary-chunk contributions before rounding dHidden to the input dtype.
    accumulate_chunks_fp32 = (
        _config._backward == BackwardEnum._Split_Dlogits_N
        and hidden.dtype in (torch.float16, torch.bfloat16)
        and hidden.is_cuda
    )
    if _config._backward == BackwardEnum._Total_Fuse_MN or should_return_fp32_grad:
        d_hidden = torch.zeros_like(hidden, dtype=torch.float32, device=hidden.device)
        d_weight = torch.zeros_like(weight, dtype=torch.float32, device=weight.device)
    else:
        d_hidden = torch.zeros_like(hidden, dtype=torch.float32) if accumulate_chunks_fp32 else torch.empty_like(hidden)
        d_weight = torch.empty_like(weight, dtype=hidden.dtype, device=weight.device)
    assert d_hidden.is_contiguous() and d_weight.is_contiguous()

    d_bias: typing.Optional[torch.Tensor] = (
        torch.zeros((vocab_size,), dtype=torch.float32, device=hidden.device) if need_bias_grad else None
    )
    d_bias_arg = d_bias if need_bias_grad else torch.empty((1,), dtype=torch.float32, device=hidden.device)

    assert maximum.is_contiguous() and acc.is_contiguous()
    assert maximum.device == hidden.device and acc.device == hidden.device
    assert maximum.shape == (num_tokens,) == acc.shape
    assert maximum.device.type != "cpu" and acc.device.type != "cpu"

    vocab_per_split = 1024
    assert vocab_per_split % 128 == 0
    num_splits = (vocab_size + vocab_per_split - 1) // vocab_per_split

    assert entropy_b.is_contiguous() and entropy_b.device.type != "cpu"
    assert entropy_b.shape == (num_tokens,)

    if _config._backward == BackwardEnum._Total_Fuse_MN:
        # --- Triton doesn't materialize d_logits at all. Split tiles at the perspective of d_logits.
        def mainloop_grid(meta):
            return (triton.cdiv(num_tokens, meta["BLOCK_SIZE_M"]) * triton.cdiv(vocab_size, meta["BLOCK_SIZE_N"]),)

        efficient_entropy_backward_kernel_general_mainloop_MN[mainloop_grid](
            num_tokens,
            hidden_size,
            vocab_size,
            _rank,
            hidden,
            hidden.stride(0),
            hidden.stride(1),
            weight,
            weight.stride(0),
            weight.stride(1),
            labels,
            labels.stride(0),
            bias_arg,
            maximum,
            maximum.stride(0),
            acc,
            acc.stride(0),
            dentropy,
            dentropy.stride(0),
            dlogprobs,
            dlogprobs.stride(0) if REDUCTION == EntropyReductionEnum._None else 0,
            REDUCTION,
            entropy_b,
            entropy_b.stride(0),
            d_hidden,
            d_hidden.stride(0),
            d_hidden.stride(1),
            d_weight,
            d_weight.stride(0),
            d_weight.stride(1),
            d_bias_arg,
            1.0 / temperature,
            softcap_val,
            inv_softcap_val,
            USE_TMA=SUPPORT_CUDA_TMA and hidden.stride(1) == 1 and weight.stride(1) == 1,
            TOPK=topk,
            HAS_BIAS=has_bias,
            COMPUTE_BIAS_GRAD=need_bias_grad,
            HAS_SOFTCAP=has_softcap,
        )

    elif _config._backward == BackwardEnum._Total_Separate:
        _d_logits = torch.empty((num_tokens, vocab_size), device=hidden.device, dtype=hidden.dtype).contiguous()
        assert _d_logits.is_contiguous()

        if _config._use_triton:

            def d_logits_grid(meta):
                return (triton.cdiv(num_tokens, meta["BLOCK_SIZE_M"]) * triton.cdiv(vocab_size, meta["BLOCK_SIZE_N"]),)

            efficient_entropy_backward_kernel_general_d_logits[d_logits_grid](
                num_tokens,
                hidden_size,
                vocab_size,
                _rank,
                hidden,
                hidden.stride(0),
                hidden.stride(1),
                weight,
                weight.stride(0),
                weight.stride(1),
                labels,
                labels.stride(0),
                bias_arg,
                maximum,
                maximum.stride(0),
                acc,
                acc.stride(0),
                dentropy,
                dentropy.stride(0),
                dlogprobs,
                dlogprobs.stride(0) if REDUCTION == EntropyReductionEnum._None else 0,
                REDUCTION,
                entropy_b,
                entropy_b.stride(0),
                _d_logits,
                _d_logits.stride(0),
                _d_logits.stride(1),
                d_bias_arg,
                1.0 / temperature,
                softcap_val,
                inv_softcap_val,
                USE_TMA=SUPPORT_CUDA_TMA and hidden.stride(1) == 1 and weight.stride(1) == 1,
                TOPK=topk,
                HAS_BIAS=has_bias,
                COMPUTE_BIAS_GRAD=need_bias_grad,
                HAS_SOFTCAP=has_softcap,
            )

            torch.matmul(_d_logits, weight, out=d_hidden)
            torch.matmul(_d_logits.T, hidden, out=d_weight)
        else:
            raise AssertionError("Triton is required for efficient entropy kernel")

    elif _config._backward == BackwardEnum._Split_Dlogits_N:
        # TOPK>1: the kernel applies the dense -sum_q(dlogprob_q)*softmax term; the sparse per-label
        # +dlogprob_q terms are scattered into each bf16 d_logits chunk by a small helper kernel
        # (or walked in-tile when softcap needs the per-label tanh derivative).
        sparse_scatter = topk > 1 and not has_softcap
        if topk > 1:
            sorted_labels, sorted_perm = _sort_topk_labels(labels, _rank, vocab_size)
            sorted_grads = torch.gather(dlogprobs.to(torch.float32), 1, sorted_perm).contiguous()
            grad_sum = dlogprobs.to(torch.float32).sum(dim=1).contiguous()
            if sparse_scatter:
                scat_label, scat_grad = _dedup_topk_scatter(sorted_labels, sorted_grads, vocab_size)
        else:
            sorted_labels = sorted_grads = grad_sum = dlogprobs
        search_pow2 = triton.next_power_of_2(topk + 1) if topk > 1 else 1
        vendor_logits = (
            _SPLIT_N_VENDOR_LOGITS
            and hidden.is_cuda
            and hidden.dtype in (torch.float16, torch.bfloat16)
            and (topk == 1 or sparse_scatter)
        )
        wide = vendor_logits and accumulate_chunks_fp32 and _SPLIT_N_WIDE_WIDTH > 0 and _SPLIT_N_WIDE_SUBCHUNKS >= 1
        if wide:
            vocab_per_split, num_splits, sub_width = _split_n_wide_chunks(vocab_size)
        else:
            vocab_per_split, num_splits = _split_n_vocab_chunks(vocab_size)
            sub_width = vocab_per_split

        _d_logits = torch.empty((num_tokens, vocab_per_split), device=hidden.device, dtype=hidden.dtype)
        use_rocblas = _ROCM_PREFER_ROCBLAS and torch.version.hip is not None and hidden.is_cuda
        hidden_t = (
            _transpose_into(hidden, torch.empty((hidden_size, num_tokens), device=hidden.device, dtype=hidden.dtype))
            if (wide and _SPLIT_N_HT_COPY)
            else None
        )
        weight_t_buf = (
            torch.empty((hidden_size, vocab_per_split), device=hidden.device, dtype=weight.dtype)
            if (wide and _SPLIT_N_WT_COPY)
            else None
        )

        def d_logits_grid(meta):
            return (triton.cdiv(num_tokens, meta["BLOCK_SIZE_M"]) * triton.cdiv(vocab_per_split, meta["BLOCK_SIZE_N"]),)

        d_logits_kernel = (
            efficient_entropy_backward_kernel_general_d_logits_split_N
            if (topk == 1 or sparse_scatter)
            else _d_logits_split_N_topk_n
        )
        _logits_buf = (
            torch.empty((num_tokens, sub_width), device=hidden.device, dtype=torch.float32)
            if vendor_logits
            else None
        )

        def launch_vendor_sub(left, width, d_out):
            logits_view = _logits_buf if width == sub_width else _logits_buf[:, :width]
            torch.mm(hidden, weight[left : left + width].T, out_dtype=torch.float32, out=logits_view)
            ew_grid = (triton.cdiv(num_tokens, _EW_BLOCK_M), triton.cdiv(width, _EW_BLOCK_N))
            efficient_entropy_backward_d_logits_from_logits[ew_grid](
                left,
                width,
                num_tokens,
                vocab_size,
                _rank,
                logits_view,
                logits_view.stride(0),
                labels,
                labels.stride(0),
                bias_arg,
                maximum,
                acc,
                dentropy,
                dlogprobs,
                dlogprobs.stride(0) if REDUCTION == EntropyReductionEnum._None else 0,
                REDUCTION,
                entropy_b,
                d_out,
                d_out.stride(0),
                d_bias_arg,
                1.0 / temperature,
                softcap_val,
                inv_softcap_val,
                grad_sum,
                BLOCK_SIZE_M=_EW_BLOCK_M,
                BLOCK_SIZE_N=_EW_BLOCK_N,
                TOPK=topk,
                SPARSE_SCATTER=sparse_scatter,
                HAS_BIAS=has_bias,
                COMPUTE_BIAS_GRAD=need_bias_grad,
                HAS_SOFTCAP=has_softcap,
                num_warps=_EW_NUM_WARPS,
            )

        def launch_d_logits(split_idx):
            if vendor_logits:
                chunk_left = split_idx * vocab_per_split
                chunk_right = min(chunk_left + vocab_per_split, vocab_size)
                for sub_left in range(chunk_left, chunk_right, sub_width):
                    sub_w = min(sub_width, chunk_right - sub_left)
                    off = sub_left - chunk_left
                    launch_vendor_sub(sub_left, sub_w, _d_logits[:, off : off + sub_w])
            else:
                d_logits_kernel[d_logits_grid](
                    split_idx,
                    num_tokens,
                    hidden_size,
                    vocab_size,
                    vocab_per_split,
                    _rank,
                    hidden,
                    hidden.stride(0),
                    hidden.stride(1),
                    weight,
                    weight.stride(0),
                    weight.stride(1),
                    labels,
                    labels.stride(0),
                    bias_arg,
                    maximum,
                    maximum.stride(0),
                    acc,
                    acc.stride(0),
                    dentropy,
                    dentropy.stride(0),
                    dlogprobs,
                    dlogprobs.stride(0) if REDUCTION == EntropyReductionEnum._None else 0,
                    REDUCTION,
                    entropy_b,
                    entropy_b.stride(0),
                    _d_logits,
                    _d_logits.stride(0),
                    _d_logits.stride(1),
                    d_bias_arg,
                    1.0 / temperature,
                    softcap_val,
                    inv_softcap_val,
                    sorted_labels,
                    sorted_grads,
                    grad_sum,
                    USE_TMA=SUPPORT_CUDA_TMA and hidden.stride(1) == 1 and weight.stride(1) == 1,
                    TOPK=topk,
                    SEARCH_POW2=search_pow2,
                    SPARSE_SCATTER=sparse_scatter,
                    HAS_BIAS=has_bias,
                    COMPUTE_BIAS_GRAD=need_bias_grad,
                    HAS_SOFTCAP=has_softcap,
                )
            if sparse_scatter:
                num_entries = scat_label.numel()
                scatter_block = 1024
                _topk_label_scatter_kernel[(triton.cdiv(num_entries, scatter_block),)](
                    scat_label,
                    scat_grad,
                    num_entries,
                    topk,
                    split_idx * vocab_per_split,
                    min(split_idx * vocab_per_split + vocab_per_split, vocab_size),
                    _d_logits,
                    _d_logits.stride(0),
                    d_bias_arg,
                    1.0 / temperature,
                    COMPUTE_BIAS_GRAD=need_bias_grad,
                    BLOCK=scatter_block,
                )

        with _PreferRocblas(use_rocblas):
            for split_idx in range(num_splits):
                launch_d_logits(split_idx)
                left = split_idx * vocab_per_split
                right = min(left + vocab_per_split, vocab_size)
                # tail chunk: strided view of the buffer (no contiguous copy)
                d_chunk = _d_logits if right - left == vocab_per_split else _d_logits[:, : right - left]
                weight_chunk = weight[left:right]
                if weight_t_buf is not None:
                    wt_view = weight_t_buf[:, : right - left]
                    _transpose_into(weight_chunk, wt_view)
                    weight_chunk = wt_view.T
                if accumulate_chunks_fp32:
                    torch.addmm(d_hidden, d_chunk, weight_chunk, out_dtype=torch.float32, out=d_hidden)
                elif split_idx == 0:
                    torch.matmul(d_chunk, weight_chunk, out=d_hidden)
                else:
                    d_hidden.add_(torch.matmul(d_chunk, weight_chunk))
                if _SPLIT_N_DW_T and hidden_t is not None and weight_t_buf is not None:
                    dw_t = weight_t_buf[:, : right - left]
                    torch.matmul(hidden_t, d_chunk, out=dw_t)
                    _transpose_into(dw_t, d_weight[left:right])
                else:
                    torch.matmul(d_chunk.T, hidden if hidden_t is None else hidden_t.T, out=d_weight[left:right])
        if accumulate_chunks_fp32:
            d_hidden = d_hidden.to(hidden.dtype)

    elif _config._backward == BackwardEnum._Split_Dlogits_M:
        raise NotImplementedError("BackwardEnum._Split_Dlogits_M is not implemented yet")

    if d_bias is not None and d_bias.dtype != target_bias_dtype:
        d_bias = d_bias.to(target_bias_dtype)

    return d_hidden, d_weight, d_bias
