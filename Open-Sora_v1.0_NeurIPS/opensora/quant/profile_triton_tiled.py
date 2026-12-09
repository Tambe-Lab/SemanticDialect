import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from typing import Optional, List

@triton.jit
def _profile_quant_tiled_kernel(
    A_ptr, OUT_ptr,
    QV_ptr, QE_ptr, MAX_CONV_ptr, TYPE_START_ptr, TYPE_COUNT_ptr,
    total_blocks,
    scale_bits: tl.constexpr,
    BS: tl.constexpr,          # 16
    CHUNK_SIZE: tl.constexpr,  # 2
    TILE_BLOCKS: tl.constexpr, # 64 or 128
):
    pid = tl.program_id(0)

    block_ids = pid * TILE_BLOCKS + tl.arange(0, TILE_BLOCKS)   # [T]
    valid = block_ids < total_blocks                              # [T]

    elem_offs = block_ids[:, None] * BS + tl.arange(0, BS)[None, :]  # [T, BS]
    a = tl.load(A_ptr + elem_offs, mask=valid[:, None], other=0.0).to(tl.float32)

    abs_a = tl.abs(a)
    max_val = tl.max(abs_a, axis=1)  # [T]

    FP16_MIN_NORMAL: tl.constexpr = 6.103515625e-05
    safe_max = max_val + FP16_MIN_NORMAL * (max_val == 0.0).to(tl.float32)
    _bits = safe_max.to(tl.int32, bitcast=True)
    shared_exp = ((_bits >> 23) & 0xFF).to(tl.float32) - 127.0  # [T]

    a = a * (shared_exp[:, None] > -18.0).to(tl.float32)

    shared_exp = shared_exp - 3.0
    SCALE_EMAX: tl.constexpr = (1 << (scale_bits - 1)) - 1
    shared_exp = tl.minimum(tl.maximum(shared_exp, -SCALE_EMAX + 0.0),
                            SCALE_EMAX + 0.0)

    scale = tl.math.exp2(shared_exp)  # [T]
    a_div = tl.where(a != 0.0, a / scale[:, None], 0.0)
    sign = tl.where(a_div > 0.0, 1.0, tl.where(a_div < 0.0, -1.0, 0.0))
    abs_div = tl.abs(a_div)
    int_idx = tl.minimum(tl.math.floor(abs_div * 2.0), 31.0).to(tl.int32)  # [T, BS]

    cid = tl.arange(0, BS)[None, :] // CHUNK_SIZE  # [1, BS]
    cm0 = tl.max(tl.where(cid == 0, int_idx, 0), axis=1)
    cm1 = tl.max(tl.where(cid == 1, int_idx, 0), axis=1)
    cm2 = tl.max(tl.where(cid == 2, int_idx, 0), axis=1)
    cm3 = tl.max(tl.where(cid == 3, int_idx, 0), axis=1)
    cm4 = tl.max(tl.where(cid == 4, int_idx, 0), axis=1)
    cm5 = tl.max(tl.where(cid == 5, int_idx, 0), axis=1)
    cm6 = tl.max(tl.where(cid == 6, int_idx, 0), axis=1)
    cm7 = tl.max(tl.where(cid == 7, int_idx, 0), axis=1)

    block_max = tl.maximum(
        tl.maximum(tl.maximum(cm0, cm1), tl.maximum(cm2, cm3)),
        tl.maximum(tl.maximum(cm4, cm5), tl.maximum(cm6, cm7)),
    )  # [T]

    type_idx = tl.load(MAX_CONV_ptr + block_max, mask=valid, other=0)

    fi = tl.arange(0, 32)  # [32]
    err = tl.load(QE_ptr + fi[:, None] * 32 + cm0[None, :], mask=valid[None, :], other=0)
    err = err + tl.load(QE_ptr + fi[:, None] * 32 + cm1[None, :], mask=valid[None, :], other=0)
    err = err + tl.load(QE_ptr + fi[:, None] * 32 + cm2[None, :], mask=valid[None, :], other=0)
    err = err + tl.load(QE_ptr + fi[:, None] * 32 + cm3[None, :], mask=valid[None, :], other=0)
    err = err + tl.load(QE_ptr + fi[:, None] * 32 + cm4[None, :], mask=valid[None, :], other=0)
    err = err + tl.load(QE_ptr + fi[:, None] * 32 + cm5[None, :], mask=valid[None, :], other=0)
    err = err + tl.load(QE_ptr + fi[:, None] * 32 + cm6[None, :], mask=valid[None, :], other=0)
    err = err + tl.load(QE_ptr + fi[:, None] * 32 + cm7[None, :], mask=valid[None, :], other=0)

    t_start = tl.load(TYPE_START_ptr + type_idx, mask=valid, other=0)  # [T]
    t_count = tl.load(TYPE_COUNT_ptr + type_idx, mask=valid, other=1)  # [T]

    valid_fmt = (fi[:, None] >= t_start[None, :]) & (fi[:, None] < t_start[None, :] + t_count[None, :])
    masked_err = tl.where(valid_fmt, err, 2147483647)  # [32, T]

    min_e = tl.min(masked_err, axis=0)  # [T]
    best_fmt = tl.max(tl.where(masked_err == min_e[None, :], fi[:, None], -1), axis=0)  # [T]

    qv_offs = best_fmt[:, None] * 32 + int_idx  # [T, BS]
    qv = tl.load(QV_ptr + qv_offs, mask=valid[:, None], other=0.0).to(tl.float32)
    out = qv * scale[:, None] * sign
    tl.store(OUT_ptr + elem_offs, out, mask=valid[:, None])


@triton.jit
def _profile_format_tiled_kernel(
    A_ptr,
    BEST_FMT_ptr, SHARED_EXP_ptr,
    PREV_EXP_ptr,
    QE_ptr, MAX_CONV_ptr, TYPE_START_ptr, TYPE_COUNT_ptr,
    total_blocks,
    has_prev: tl.constexpr,
    scale_bits: tl.constexpr,
    BS: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    TILE_BLOCKS: tl.constexpr,
):
    pid = tl.program_id(0)
    block_ids = pid * TILE_BLOCKS + tl.arange(0, TILE_BLOCKS)
    valid = block_ids < total_blocks

    elem_offs = block_ids[:, None] * BS + tl.arange(0, BS)[None, :]
    a = tl.load(A_ptr + elem_offs, mask=valid[:, None], other=0.0).to(tl.float32)

    abs_a = tl.abs(a)
    max_val = tl.max(abs_a, axis=1)
    FP16_MIN_NORMAL: tl.constexpr = 6.103515625e-05
    safe_max = max_val + FP16_MIN_NORMAL * (max_val == 0.0).to(tl.float32)
    _bits = safe_max.to(tl.int32, bitcast=True)
    shared_exp = ((_bits >> 23) & 0xFF).to(tl.float32) - 127.0

    if has_prev:
        prev_exp = tl.load(PREV_EXP_ptr + block_ids, mask=valid, other=0.0)
        shared_exp = tl.minimum(shared_exp, prev_exp)

    a = a * (shared_exp[:, None] > -18.0).to(tl.float32)
    shared_exp = shared_exp - 3.0
    SCALE_EMAX: tl.constexpr = (1 << (scale_bits - 1)) - 1
    shared_exp = tl.minimum(tl.maximum(shared_exp, -SCALE_EMAX + 0.0), SCALE_EMAX + 0.0)

    scale = tl.math.exp2(shared_exp)
    a_div = tl.where(a != 0.0, a / scale[:, None], 0.0)
    abs_div = tl.abs(a_div)
    int_idx = tl.minimum(tl.math.floor(abs_div * 2.0), 31.0).to(tl.int32)

    cid = tl.arange(0, BS)[None, :] // CHUNK_SIZE
    cm0 = tl.max(tl.where(cid == 0, int_idx, 0), axis=1)
    cm1 = tl.max(tl.where(cid == 1, int_idx, 0), axis=1)
    cm2 = tl.max(tl.where(cid == 2, int_idx, 0), axis=1)
    cm3 = tl.max(tl.where(cid == 3, int_idx, 0), axis=1)
    cm4 = tl.max(tl.where(cid == 4, int_idx, 0), axis=1)
    cm5 = tl.max(tl.where(cid == 5, int_idx, 0), axis=1)
    cm6 = tl.max(tl.where(cid == 6, int_idx, 0), axis=1)
    cm7 = tl.max(tl.where(cid == 7, int_idx, 0), axis=1)

    block_max = tl.maximum(
        tl.maximum(tl.maximum(cm0, cm1), tl.maximum(cm2, cm3)),
        tl.maximum(tl.maximum(cm4, cm5), tl.maximum(cm6, cm7)),
    )

    type_idx = tl.load(MAX_CONV_ptr + block_max, mask=valid, other=0)
    fi = tl.arange(0, 32)

    err = tl.load(QE_ptr + fi[:, None] * 32 + cm0[None, :], mask=valid[None, :], other=0)
    err = err + tl.load(QE_ptr + fi[:, None] * 32 + cm1[None, :], mask=valid[None, :], other=0)
    err = err + tl.load(QE_ptr + fi[:, None] * 32 + cm2[None, :], mask=valid[None, :], other=0)
    err = err + tl.load(QE_ptr + fi[:, None] * 32 + cm3[None, :], mask=valid[None, :], other=0)
    err = err + tl.load(QE_ptr + fi[:, None] * 32 + cm4[None, :], mask=valid[None, :], other=0)
    err = err + tl.load(QE_ptr + fi[:, None] * 32 + cm5[None, :], mask=valid[None, :], other=0)
    err = err + tl.load(QE_ptr + fi[:, None] * 32 + cm6[None, :], mask=valid[None, :], other=0)
    err = err + tl.load(QE_ptr + fi[:, None] * 32 + cm7[None, :], mask=valid[None, :], other=0)

    t_start = tl.load(TYPE_START_ptr + type_idx, mask=valid, other=0)
    t_count = tl.load(TYPE_COUNT_ptr + type_idx, mask=valid, other=1)
    valid_fmt = (fi[:, None] >= t_start[None, :]) & (fi[:, None] < t_start[None, :] + t_count[None, :])
    masked_err = tl.where(valid_fmt, err, 2147483647)

    min_e = tl.min(masked_err, axis=0)
    best_fmt = tl.max(tl.where(masked_err == min_e[None, :], fi[:, None], -1), axis=0)

    tl.store(BEST_FMT_ptr + block_ids, best_fmt, mask=valid)
    tl.store(SHARED_EXP_ptr + block_ids, shared_exp, mask=valid)


@triton.jit
def _profile_quantize_tiled_kernel(
    A_ptr,
    BEST_FMT_ptr, SHARED_EXP_ptr,
    QV_ptr, OUT_ptr,
    total_blocks,
    scale_bits: tl.constexpr,
    BS: tl.constexpr,
    TILE_BLOCKS: tl.constexpr,
):
    pid = tl.program_id(0)
    block_ids = pid * TILE_BLOCKS + tl.arange(0, TILE_BLOCKS)
    valid = block_ids < total_blocks

    elem_offs = block_ids[:, None] * BS + tl.arange(0, BS)[None, :]
    a = tl.load(A_ptr + elem_offs, mask=valid[:, None], other=0.0).to(tl.float32)
    shared_exp = tl.load(SHARED_EXP_ptr + block_ids, mask=valid, other=0.0)
    best_fmt = tl.load(BEST_FMT_ptr + block_ids, mask=valid, other=0)

    # Recompute raw_exp for the >-18 mask
    abs_a = tl.abs(a)
    max_val = tl.max(abs_a, axis=1)
    FP16_MIN_NORMAL: tl.constexpr = 6.103515625e-05
    safe_max = max_val + FP16_MIN_NORMAL * (max_val == 0.0).to(tl.float32)
    _bits = safe_max.to(tl.int32, bitcast=True)
    raw_exp = ((_bits >> 23) & 0xFF).to(tl.float32) - 127.0
    a = a * (raw_exp[:, None] > -18.0).to(tl.float32)

    scale = tl.math.exp2(shared_exp)
    a_div = tl.where(a != 0.0, a / scale[:, None], 0.0)
    sign = tl.where(a_div > 0.0, 1.0, tl.where(a_div < 0.0, -1.0, 0.0))
    abs_div = tl.abs(a_div)
    int_idx = tl.minimum(tl.math.floor(abs_div * 2.0), 31.0).to(tl.int32)

    qv_offs = best_fmt[:, None] * 32 + int_idx
    qv = tl.load(QV_ptr + qv_offs, mask=valid[:, None], other=0.0).to(tl.float32)
    out = qv * scale[:, None] * sign
    tl.store(OUT_ptr + elem_offs, out, mask=valid[:, None])


@triton.jit
def _profile_format_emit_tiled_kernel(
    A_ptr,
    BEST_FMT_ptr, SHARED_EXP_ptr,
    INT_IDX_ptr,    # (total_blocks * BS,) int32 output
    SIGN_ptr,       # (total_blocks * BS,) float32 output
    PREV_EXP_ptr,
    QE_ptr, MAX_CONV_ptr, TYPE_START_ptr, TYPE_COUNT_ptr,
    total_blocks,
    has_prev: tl.constexpr,
    scale_bits: tl.constexpr,
    BS: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    TILE_BLOCKS: tl.constexpr,
):
    pid = tl.program_id(0)
    block_ids = pid * TILE_BLOCKS + tl.arange(0, TILE_BLOCKS)
    valid = block_ids < total_blocks

    elem_offs = block_ids[:, None] * BS + tl.arange(0, BS)[None, :]
    a = tl.load(A_ptr + elem_offs, mask=valid[:, None], other=0.0).to(tl.float32)

    abs_a = tl.abs(a)
    max_val = tl.max(abs_a, axis=1)
    FP16_MIN_NORMAL: tl.constexpr = 6.103515625e-05
    safe_max = max_val + FP16_MIN_NORMAL * (max_val == 0.0).to(tl.float32)
    _bits = safe_max.to(tl.int32, bitcast=True)
    shared_exp = ((_bits >> 23) & 0xFF).to(tl.float32) - 127.0

    if has_prev:
        prev_exp = tl.load(PREV_EXP_ptr + block_ids, mask=valid, other=0.0)
        shared_exp = tl.minimum(shared_exp, prev_exp)

    a = a * (shared_exp[:, None] > -18.0).to(tl.float32)
    shared_exp = shared_exp - 3.0
    SCALE_EMAX: tl.constexpr = (1 << (scale_bits - 1)) - 1
    shared_exp = tl.minimum(tl.maximum(shared_exp, -SCALE_EMAX + 0.0), SCALE_EMAX + 0.0)

    scale = tl.math.exp2(shared_exp)
    a_div = tl.where(a != 0.0, a / scale[:, None], 0.0)
    sign = tl.where(a_div > 0.0, 1.0, tl.where(a_div < 0.0, -1.0, 0.0))
    abs_div = tl.abs(a_div)
    int_idx = tl.minimum(tl.math.floor(abs_div * 2.0), 31.0).to(tl.int32)

    # Store intermediates for fused Phase 2
    tl.store(INT_IDX_ptr + elem_offs, int_idx, mask=valid[:, None])
    tl.store(SIGN_ptr + elem_offs, sign, mask=valid[:, None])

    # Chunk maxes + format selection (same as _profile_format_tiled_kernel)
    cid = tl.arange(0, BS)[None, :] // CHUNK_SIZE
    cm0 = tl.max(tl.where(cid == 0, int_idx, 0), axis=1)
    cm1 = tl.max(tl.where(cid == 1, int_idx, 0), axis=1)
    cm2 = tl.max(tl.where(cid == 2, int_idx, 0), axis=1)
    cm3 = tl.max(tl.where(cid == 3, int_idx, 0), axis=1)
    cm4 = tl.max(tl.where(cid == 4, int_idx, 0), axis=1)
    cm5 = tl.max(tl.where(cid == 5, int_idx, 0), axis=1)
    cm6 = tl.max(tl.where(cid == 6, int_idx, 0), axis=1)
    cm7 = tl.max(tl.where(cid == 7, int_idx, 0), axis=1)

    block_max = tl.maximum(
        tl.maximum(tl.maximum(cm0, cm1), tl.maximum(cm2, cm3)),
        tl.maximum(tl.maximum(cm4, cm5), tl.maximum(cm6, cm7)),
    )

    type_idx = tl.load(MAX_CONV_ptr + block_max, mask=valid, other=0)
    fi = tl.arange(0, 32)

    err = tl.load(QE_ptr + fi[:, None] * 32 + cm0[None, :], mask=valid[None, :], other=0)
    err = err + tl.load(QE_ptr + fi[:, None] * 32 + cm1[None, :], mask=valid[None, :], other=0)
    err = err + tl.load(QE_ptr + fi[:, None] * 32 + cm2[None, :], mask=valid[None, :], other=0)
    err = err + tl.load(QE_ptr + fi[:, None] * 32 + cm3[None, :], mask=valid[None, :], other=0)
    err = err + tl.load(QE_ptr + fi[:, None] * 32 + cm4[None, :], mask=valid[None, :], other=0)
    err = err + tl.load(QE_ptr + fi[:, None] * 32 + cm5[None, :], mask=valid[None, :], other=0)
    err = err + tl.load(QE_ptr + fi[:, None] * 32 + cm6[None, :], mask=valid[None, :], other=0)
    err = err + tl.load(QE_ptr + fi[:, None] * 32 + cm7[None, :], mask=valid[None, :], other=0)

    t_start = tl.load(TYPE_START_ptr + type_idx, mask=valid, other=0)
    t_count = tl.load(TYPE_COUNT_ptr + type_idx, mask=valid, other=1)
    valid_fmt = (fi[:, None] >= t_start[None, :]) & (fi[:, None] < t_start[None, :] + t_count[None, :])
    masked_err = tl.where(valid_fmt, err, 2147483647)

    min_e = tl.min(masked_err, axis=0)
    best_fmt = tl.max(tl.where(masked_err == min_e[None, :], fi[:, None], -1), axis=0)

    tl.store(BEST_FMT_ptr + block_ids, best_fmt, mask=valid)
    tl.store(SHARED_EXP_ptr + block_ids, shared_exp, mask=valid)


@triton.jit
def _profile_quantize_fused_tiled_kernel(
    INT_IDX_ptr,     # (total_blocks * BS,) int32  — from Phase 1
    SIGN_ptr,        # (total_blocks * BS,) float32 — from Phase 1
    BEST_FMT_ptr,    # (total_blocks,) int32 — possibly overridden
    SHARED_EXP_ptr,  # (total_blocks,) float32 — from Phase 1
    QV_ptr,
    OUT_ptr,
    total_blocks,
    BS: tl.constexpr,
    TILE_BLOCKS: tl.constexpr,
):
    """Lightweight Phase 2: QV lookup + scale * sign. No input reload,
    no raw_exp recomputation, no normalization."""
    pid = tl.program_id(0)
    block_ids = pid * TILE_BLOCKS + tl.arange(0, TILE_BLOCKS)
    valid = block_ids < total_blocks

    elem_offs = block_ids[:, None] * BS + tl.arange(0, BS)[None, :]

    int_idx = tl.load(INT_IDX_ptr + elem_offs, mask=valid[:, None], other=0)
    sign = tl.load(SIGN_ptr + elem_offs, mask=valid[:, None], other=0.0)
    shared_exp = tl.load(SHARED_EXP_ptr + block_ids, mask=valid, other=0.0)
    best_fmt = tl.load(BEST_FMT_ptr + block_ids, mask=valid, other=0)

    scale = tl.math.exp2(shared_exp)
    qv_offs = best_fmt[:, None] * 32 + int_idx
    qv = tl.load(QV_ptr + qv_offs, mask=valid[:, None], other=0.0).to(tl.float32)
    out = qv * scale[:, None] * sign
    tl.store(OUT_ptr + elem_offs, out, mask=valid[:, None])


def _flatten_to_blocks(A, BS):
    D = A.shape[-1]
    A_2d = A.reshape(-1, D)
    num_rows = A_2d.shape[0]
    D_padded = (D + BS - 1) // BS * BS
    if D_padded != D:
        A_2d = F.pad(A_2d, (0, D_padded - D), value=0.0)
    total_blocks = num_rows * (D_padded // BS)
    return A_2d.reshape(total_blocks, BS), num_rows, D, D_padded, total_blocks


def _unflatten(out_flat, num_rows, D, D_padded, orig_shape):
    out_2d = out_flat.reshape(num_rows, D_padded)
    if D_padded != D:
        out_2d = out_2d[:, :D].contiguous()
    return out_2d.reshape(orig_shape)


@torch.no_grad()
def profile_activation_triton_tiled(
    ind: torch.Tensor,
    scale_bits: int = 5,
    block_size: Optional[List[int]] = None,
    axes: Optional[List[int]] = None,
) -> torch.Tensor:
    """Tiled Triton kernel for the simple (no semantic/decomp) path."""
    if block_size is None:
        block_size = [1, 16]
    if axes is None:
        axes = [-2, -1]

    device = ind.device
    from .profile_triton_full import _ensure_tables
    _ensure_tables(device)
    from .profile_triton_full import _QV_FLAT, _QE_FLAT, _MAX_CONV, _TYPE_START, _TYPE_COUNT

    A = ind.to(torch.float16)
    BS = block_size[-1]
    A_flat, num_rows, D, D_padded, total_blocks = _flatten_to_blocks(A, BS)

    assert BS % 8 == 0
    CHUNK_SIZE = BS // 8
    TILE_BLOCKS = 128

    out_flat = torch.empty(total_blocks, BS, dtype=torch.float32, device=device)
    grid = (triton.cdiv(total_blocks, TILE_BLOCKS),)

    _profile_quant_tiled_kernel[grid](
        A_flat, out_flat,
        _QV_FLAT, _QE_FLAT, _MAX_CONV, _TYPE_START, _TYPE_COUNT,
        total_blocks,
        scale_bits=scale_bits, BS=BS, CHUNK_SIZE=CHUNK_SIZE,
        TILE_BLOCKS=TILE_BLOCKS,
    )

    return _unflatten(out_flat, num_rows, D, D_padded, ind.shape)
