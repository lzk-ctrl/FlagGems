# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_gems.ops.zeros import zero_
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from .mm_w8a8_int8 import _prequant_vector

logger = logging.getLogger(__name__)

MAX_INT32_REDUCTION = (2**31 - 1) // (128 * 128)


# Hygon DCU, torch 2.9.0 (ROCm, HIP 6.3.26045) / Triton 3.6.0, 2026-10-23.
# Values: BLOCK_M, BLOCK_N, num_warps, num_stages, GROUP_M, ACC_FP32, SWAP_AB,
# optionally TILE_K (defaults to min(128, max(32, next_power_of_2(K)))) and UNROLL
# (K-loop unroll factor for K > 256, defaults to 1).
EXACT_CONFIGS = {
    (8, 8, 1024, 4096): (16, 64, 4, 2, 8, False, False, 64, 4),
    (8, 32, 1024, 4096): (32, 64, 8, 2, 1, False, False, 128, 1),
}


def _get_int8_config(batch, m, n, k):
    key = (batch, m, n, k)
    acc_fp32, swap_ab, tile_k, unroll = False, False, None, 1
    if key in EXACT_CONFIGS:
        values = EXACT_CONFIGS[key]
        bm, bn, warps, stages, group, acc_fp32, swap_ab, tile_k, unroll = (
            *values,
            None,
            1,
        )[:9]
    elif n == 1024 and k >= 4096:
        if batch == 1:
            if k == 4096 and (4096 <= m <= 5120 or m >= 12288):
                bm, bn, warps, stages, group = 128, 256, 4, 1, 4
            elif m <= 32:
                bm, bn, warps, stages, group = 16, 32, 4, 2, 1
            elif m <= 224:
                bm, bn, warps, stages, group = 32, 32, 4, 2, 1
            elif m <= 320:
                bm, bn, warps, stages, group = 64, 64, 8, 2, 1
            elif m <= 512:
                bm, bn, warps, stages, group = 64, 64, 4, 2, 1
            else:
                bm, bn, warps, stages, group = 128, 128, 8, 2, 1
        elif m <= 64:
            bm = min(64, max(16, triton.next_power_of_2(m)))
            bn = 64 if k <= 4096 else 128
            warps = 4 if k <= 4096 else 8
            stages, group = 2, 1
            unroll = 2 if k <= 4096 else 1
        else:
            bm, bn, stages = 128, 128, 2
            warps = 8 if k <= 4096 else 4
            group = 1 if k <= 4096 and m > 128 else 8
            unroll = 2 if k <= 4096 and m <= 128 else 1
    elif n >= 2048 and m >= 128:
        if k <= 256:
            bm, bn, warps, stages, group = 64, 64, 4, 2, 1
        elif m >= 12288 and n >= 4096 and n % 256 == 0 and k <= 1024:
            bm, bn, warps, stages, group = 128, 256, 4, 1, 8
        else:
            bm, bn, warps, stages = 128, 128, 4, 2
            group = 8 if n >= 4096 else 1
    elif m <= 64 and n <= 128 and 128 < k <= 256:
        # Keep short reductions in one tile and expose more output tiles.
        bm, bn, warps, stages, group = 16, 16, 2, 1, 1
        tile_k = 256
    elif m <= 64:
        bm, bn, warps, stages, group = 32, 64, 4, 2, 1
    elif k >= 4096:
        bm, bn, warps, stages, group = 128, 128, 8, 1, 8
    else:
        bm, bn, warps, stages, group = 64, 64, 4, 2, 4
    result = dict(
        BLOCK_M=bm,
        BLOCK_N=bn,
        num_warps=warps,
        num_stages=stages,
        GROUP_M=group,
        ACC_FP32=acc_fp32,
        SWAP_AB=swap_ab,
        TILE_K=tile_k,
        UNROLL=unroll,
    )
    return result


@libentry()
@triton.jit
def bmm_channel_int8_kernel(
    A,
    W,
    AS,
    WS,
    O,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SA: tl.constexpr,
    SW: tl.constexpr,
    SAS: tl.constexpr,
    SWS: tl.constexpr,
    SO: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_M: tl.constexpr,
    ALIGNED: tl.constexpr,
    TILE_K: tl.constexpr,
    UNROLL: tl.constexpr = 1,
    SWAP_AB: tl.constexpr = False,
):
    batch = tl.program_id(1).to(tl.int64)
    pid = tl.program_id(0)
    nm = tl.cdiv(M, BLOCK_M)
    nn = tl.cdiv(N, BLOCK_N)
    group = pid // (GROUP_M * nn)
    first_m = group * GROUP_M
    size_m = tl.minimum(nm - first_m, GROUP_M)
    local = pid % (GROUP_M * nn)
    pm = first_m + local % size_m
    pn = local // size_m
    rm = pm * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pn * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, TILE_K)
    if (
        max(M * SA[1] + K * SA[2], K * SW[1] + N * SW[2], M * SO[1] + N * SO[2])
        >= 2**31
    ):
        rm = rm.to(tl.int64)
        rn = rn.to(tl.int64)
        rk = rk.to(tl.int64)
    if SWAP_AB:
        acc = tl.zeros((BLOCK_N, BLOCK_M), tl.int32)
    else:
        acc = tl.zeros((BLOCK_M, BLOCK_N), tl.int32)
    for kb in tl.range(
        tl.cdiv(K, TILE_K),
        loop_unroll_factor=((K + TILE_K - 1) // TILE_K if K <= 256 else UNROLL),
    ):
        kk = kb * TILE_K + rk
        ap = A + batch * SA[0] + rm[:, None] * SA[1] + kk[None, :] * SA[2]
        wp = W + batch * SW[0] + kk[:, None] * SW[1] + rn[None, :] * SW[2]
        if ALIGNED:
            a = tl.load(ap)
            w = tl.load(wp)
        else:
            a = tl.load(ap, (rm[:, None] < M) & (kk[None, :] < K), other=0)
            w = tl.load(wp, (kk[:, None] < K) & (rn[None, :] < N), other=0)
        if SWAP_AB:
            acc = tl.dot(tl.trans(w), tl.trans(a), acc, out_dtype=tl.int32)
        else:
            acc = tl.dot(a, w, acc, out_dtype=tl.int32)
    if SWAP_AB:
        acc = tl.trans(acc)
    a_scale = tl.load(AS + batch * SAS[0] + rm * SAS[1], rm < M, other=0)
    w_scale = tl.load(WS + batch * SWS[0] + rn * SWS[2], rn < N, other=0)
    acc = acc.to(tl.float32) * a_scale[:, None]
    acc = acc * w_scale[None, :]
    op = O + batch * SO[0] + rm[:, None] * SO[1] + rn[None, :] * SO[2]
    if ALIGNED:
        tl.store(op, acc)
    else:
        tl.store(op, acc, (rm[:, None] < M) & (rn[None, :] < N))


def bmm_w8a8(
    activation: torch.Tensor,
    weight: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Channel-scaled INT8 BMM with INT32 accumulation on Hygon.

    A[B,M,K] is contiguous; W[B,K,N] is a transpose view of [B,N,K].
    FP32 scales have shapes [B,M] / [B,N], optionally [B,M,1] / [B,1,N].
    Inputs are prequantized; batch broadcasting and autograd are unsupported.
    """
    logger.debug("GEMS_HYGON BMM_W8A8")
    if activation.ndim != 3 or weight.ndim != 3:
        raise ValueError("expected activation[B,M,K] and weight[B,K,N]")
    batch, rows, reduction = activation.shape
    columns = weight.shape[2]
    if weight.shape[:2] != (batch, reduction):
        raise ValueError("batch and reduction dimensions must match")
    if activation.dtype != torch.int8 or weight.dtype != torch.int8:
        raise TypeError("activation and weight must be signed INT8 tensors")
    if activation.device.type != "cuda" or any(
        tensor.device != activation.device
        for tensor in (weight, activation_scale, weight_scale)
    ):
        raise ValueError("inputs and scales must be on the same Hygon device")
    if not activation.is_contiguous() or not weight.transpose(1, 2).is_contiguous():
        raise ValueError("expected contiguous activation and column-major weight")
    if activation_scale.shape not in ((batch, rows), (batch, rows, 1)):
        raise ValueError("activation_scale must have shape [B,M] or [B,M,1]")
    if weight_scale.shape not in ((batch, columns), (batch, 1, columns)):
        raise ValueError("weight_scale must have shape [B,N] or [B,1,N]")
    if any(
        scale.dtype != torch.float32 or not scale.is_contiguous()
        for scale in (activation_scale, weight_scale)
    ):
        raise TypeError("scales must be contiguous FP32 tensors")
    if any(scale.requires_grad for scale in (activation_scale, weight_scale)):
        raise NotImplementedError("bmm_w8a8 is forward-only")
    if out_dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError("output dtype must be bfloat16, float16 or float32")
    if out is None:
        out = torch.empty(
            (batch, rows, columns), dtype=out_dtype, device=activation.device
        )
    elif (
        out.shape != (batch, rows, columns)
        or out.dtype != out_dtype
        or out.device != activation.device
        or not out.is_contiguous()
        or out.requires_grad
    ):
        raise ValueError("out must be contiguous with matching shape, dtype and device")
    elif out.numel() and any(
        out.untyped_storage().data_ptr() == tensor.untyped_storage().data_ptr()
        for tensor in (activation, weight, activation_scale, weight_scale)
    ):
        raise ValueError("out must not share storage with an input")
    if out.numel() == 0:
        return out
    if reduction > MAX_INT32_REDUCTION:
        raise NotImplementedError("reduction may overflow signed INT32 accumulation")
    with torch_device_fn.device(activation.device):
        if reduction == 0:
            return zero_(out)
        if batch == 1 and rows <= 512 and columns == 1024 and reduction == 4096:
            return launch_projection(
                activation, weight, activation_scale, weight_scale, out
            )
        config = _get_int8_config(batch, rows, columns, reduction)
        block_m, block_n = config["BLOCK_M"], config["BLOCK_N"]
        block_k = config["TILE_K"] or min(
            128, max(32, triton.next_power_of_2(reduction))
        )
        bmm_channel_int8_kernel[
            (triton.cdiv(rows, block_m) * triton.cdiv(columns, block_n), batch)
        ](
            activation,
            weight,
            activation_scale,
            weight_scale,
            out,
            rows,
            columns,
            reduction,
            activation.stride(),
            weight.stride(),
            (activation_scale.stride(0), activation_scale.stride(1), 0),
            (weight_scale.stride(0), 0, weight_scale.stride(-1)),
            out.stride(),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            ALIGNED=rows % block_m == 0
            and columns % block_n == 0
            and reduction % block_k == 0,
            TILE_K=block_k,
            GROUP_M=config["GROUP_M"],
            UNROLL=config["UNROLL"],
            SWAP_AB=config["SWAP_AB"],
            num_warps=config["num_warps"],
            num_stages=config["num_stages"],
        )
    return out


@lru_cache(maxsize=8)
def projection_tickets(device: torch.device, stream: torch.cuda.Stream) -> torch.Tensor:
    # Stream ordering protects the counters between launches. At most 8 x 16 tiles.
    return torch.zeros(128, dtype=torch.int32, device=device)


@triton.jit
def projection_dot(A, B, rows, cols, step, acc, BK: tl.constexpr):
    offsets = step * BK + tl.arange(0, BK)
    weights = tl.load(B + cols[None, :] * 4096 + offsets[:, None])
    activations = tl.load(A + rows[:, None] * 4096 + offsets[None, :])
    return tl.dot(activations, weights, acc, out_dtype=tl.int32)


@libentry()
@triton.jit(do_not_specialize=["M"])
def projection_bmm(
    A,
    B,
    SA,
    SB,
    Out,
    Sums,
    Tickets,
    M,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SLICES: tl.constexpr,
):
    tile = tl.program_id(0)
    part = tl.program_id(1)
    row = tile // (1024 // BN) * BM + tl.arange(0, BM)
    col = tile % (1024 // BN) * BN + tl.arange(0, BN)
    # Keep full-width loads on the last row tile. Only valid rows are stored.
    load_row = tl.minimum(row, M - 1)
    steps: tl.constexpr = 4096 // BK // SLICES
    extra: tl.constexpr = 4096 // BK % SLICES
    acc = tl.zeros((BM, BN), tl.int32)
    if extra and part < extra:
        acc = projection_dot(A, B, load_row, col, SLICES * steps + part, acc, BK)
    for step in tl.static_range(steps):
        acc = projection_dot(A, B, load_row, col, part * steps + step, acc, BK)

    # Pack each MMAC register quartet contiguously for the partial sum exchange.
    size: tl.constexpr = BM * BN
    span: tl.constexpr = 32 if BM == 64 else BN
    blocks = tl.reshape(acc, (BM // 16, 16, BN // span, span // 16, 4, 4))
    partial = tl.reshape(tl.trans(blocks, 2, 0, 3, 5, 1, 4), (size,))
    address = Sums + tile * (SLICES * size) + tl.arange(0, size)
    # The last arrival reduces its peers without spinning on unscheduled work.
    if part == SLICES - 1:
        ready = tl.atomic_add(Tickets + tile, 0, sem="acquire") == SLICES - 1
    else:
        ready = False
    if not ready:
        tl.store(address + part * size, partial)
        tl.debug_barrier()
        ticket = tl.atomic_add(Tickets + tile, 1, sem="acq_rel")
        if ticket != SLICES - 1:
            return
    tl.store(Tickets + tile, 0)
    for peer in tl.static_range(1, SLICES):
        partial += tl.load(address + ((part + peer) % SLICES) * size)
    blocks = tl.reshape(partial, (BN // span, BM // 16, span // 16, 4, 16, 4))
    acc = tl.reshape(tl.trans(blocks, 1, 4, 0, 2, 5, 3), (BM, BN))
    sa = tl.load(SA + load_row)
    sb = tl.load(SB + col)
    tl.store(
        Out + row[:, None] * 1024 + col[None, :],
        acc.to(tl.float32) * sa[:, None] * sb[None, :],
        row[:, None] < M,
    )


def launch_projection(
    activation: torch.Tensor,
    weight: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    rows = activation.shape[1]
    if rows == 1:
        _prequant_vector[(1024,)](
            activation,
            weight,
            activation_scale,
            weight_scale,
            out,
            1,
            1024,
            4096,
            1,
            4096,
            Bias=None,
            HAS_BIAS=False,
            A_SCALAR=True,
            B_SCALAR=False,
            enable_fp_fusion=False,
            num_warps=1,
            num_stages=1,
        )
        return out

    # Smaller grids need more K partitions to keep the compute units busy.
    if rows <= 16:
        bm, bn, bk, slices, warps = 16, 16, 256, 3, 1
    elif rows <= 64:
        bm, bn, bk, slices, warps = 16, 32, 256, 4, 2
    elif rows <= 160:
        bm, bn, bk, slices, warps = 32, 64, 256, 5 if rows <= 128 else 4, 4
    elif rows <= 224:
        bm, bn, bk, slices, warps = 32, 64, 128, 4, 2
    elif rows <= 384:
        bm, bn, bk, slices, warps = 64, 64, 256, 3, 4
    elif rows <= 448:
        bm, bn, bk, slices, warps = 64, 64, 256, 2, 4
    else:
        bm, bn, bk, slices, warps = 64, 64, 128, 3, 4
    tiles = triton.cdiv(rows, bm) * (1024 // bn)
    device = activation.device
    sums = torch.empty(tiles * bm * bn * slices, dtype=torch.int32, device=device)
    if torch_device_fn.is_current_stream_capturing():
        # Captured graphs can replay on a different stream after cache eviction.
        tickets = torch.zeros(tiles, dtype=torch.int32, device=device)
    else:
        tickets = projection_tickets(device, torch_device_fn.current_stream(device))
    projection_bmm[(tiles, slices)](
        activation,
        weight,
        activation_scale,
        weight_scale,
        out,
        sums,
        tickets,
        rows,
        bm,
        bn,
        bk,
        slices,
        num_warps=warps,
        num_stages=1,
        kpack=2,
        enable_fp_fusion=False,
    )
    return out
