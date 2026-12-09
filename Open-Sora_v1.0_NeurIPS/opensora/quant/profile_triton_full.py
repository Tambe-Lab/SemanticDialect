import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from typing import Optional, List
from functools import partial

#from .profile_triton import (
#    _ensure_tables, _QV_FLAT, _QE_FLAT, _MAX_CONV, _TYPE_START, _TYPE_COUNT,
#)
from .profile_triton_tiled import (
    _profile_quant_tiled_kernel,
    _profile_format_tiled_kernel,
    _profile_quantize_tiled_kernel,
    _profile_format_emit_tiled_kernel,
    _profile_quantize_fused_tiled_kernel,
)
_MAX_CONV_CPU = torch.tensor(
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
     0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 7],
    dtype=torch.int32,
)
_TYPE_START_CPU = torch.tensor([0, 2, 4, 7, 10, 14, 19, 25], dtype=torch.int32)
_TYPE_COUNT_CPU = torch.tensor([2, 2, 3, 3,  4,  5,  6,  7], dtype=torch.int32)

_QV_FLAT: torch.Tensor | None = None
_QE_FLAT: torch.Tensor | None = None
_MAX_CONV: torch.Tensor | None = None
_TYPE_START: torch.Tensor | None = None
_TYPE_COUNT: torch.Tensor | None = None


def _ensure_tables(device: torch.device):
    global _QV_FLAT, _QE_FLAT, _MAX_CONV, _TYPE_START, _TYPE_COUNT
    if _QV_FLAT is not None and _QV_FLAT.device == device:
        return
    from .profile import ActivationProfiler
    prof = ActivationProfiler(device=torch.device("cpu"))
    names = list(prof.formatbook.keys())
    qv = torch.stack([prof.qvalue[n] for n in names], dim=0)
    qe = torch.stack([prof.qerror[n] for n in names], dim=0)
    _QV_FLAT = qv.reshape(-1).to(device=device, dtype=torch.float32)
    _QE_FLAT = qe.reshape(-1).to(device=device, dtype=torch.int32)
    _MAX_CONV = _MAX_CONV_CPU.to(device=device)
    _TYPE_START = _TYPE_START_CPU.to(device=device)
    _TYPE_COUNT = _TYPE_COUNT_CPU.to(device=device)




@triton.jit
def _profile_format_kernel(
    A_ptr,
    BEST_FMT_ptr,    # (total_blocks,) int32 output
    SHARED_EXP_ptr,  # (total_blocks,) float32 output
    PREV_EXP_ptr,    # (total_blocks,) float32 input (ignored when has_prev==0)
    QE_ptr, MAX_CONV_ptr, TYPE_START_ptr, TYPE_COUNT_ptr,
    total_blocks,
    has_prev: tl.constexpr,
    scale_bits: tl.constexpr,
    BLOCK_ELEMS: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    BLOCKS_PER_PG: tl.constexpr,
):
    pid = tl.program_id(0)
    base_block = pid * BLOCKS_PER_PG
    for bi in range(BLOCKS_PER_PG):
        block_id = base_block + bi
        if block_id < total_blocks:
            offs = block_id * BLOCK_ELEMS + tl.arange(0, BLOCK_ELEMS)
            a = tl.load(A_ptr + offs).to(tl.float32)

            abs_a = tl.abs(a)
            max_val = tl.max(abs_a)
            FP16_MIN_NORMAL: tl.constexpr = 6.103515625e-05
            safe_max = max_val + FP16_MIN_NORMAL * (max_val == 0.0).to(tl.float32)
            _bits = safe_max.to(tl.int32, bitcast=True)
            shared_exp = ((_bits >> 23) & 0xFF).to(tl.float32) - 127.0

            if has_prev:
                prev_exp = tl.load(PREV_EXP_ptr + block_id)
                shared_exp = tl.minimum(shared_exp, prev_exp)

            a = a * (shared_exp > -18.0).to(tl.float32)
            shared_exp = shared_exp - 3.0
            SCALE_EMAX: tl.constexpr = (1 << (scale_bits - 1)) - 1
            shared_exp = tl.minimum(tl.maximum(shared_exp, -SCALE_EMAX + 0.0),
                                    SCALE_EMAX + 0.0)

            scale = tl.math.exp2(shared_exp)
            a_div = tl.where(a != 0.0, a / scale, 0.0)
            abs_div = tl.abs(a_div)
            int_idx = tl.minimum(tl.math.floor(abs_div * 2.0), 31.0).to(tl.int32)

            cid = tl.arange(0, BLOCK_ELEMS) // CHUNK_SIZE
            cm0 = tl.max(tl.where(cid == 0, int_idx, 0))
            cm1 = tl.max(tl.where(cid == 1, int_idx, 0))
            cm2 = tl.max(tl.where(cid == 2, int_idx, 0))
            cm3 = tl.max(tl.where(cid == 3, int_idx, 0))
            cm4 = tl.max(tl.where(cid == 4, int_idx, 0))
            cm5 = tl.max(tl.where(cid == 5, int_idx, 0))
            cm6 = tl.max(tl.where(cid == 6, int_idx, 0))
            cm7 = tl.max(tl.where(cid == 7, int_idx, 0))
            block_max = tl.maximum(
                tl.maximum(tl.maximum(cm0, cm1), tl.maximum(cm2, cm3)),
                tl.maximum(tl.maximum(cm4, cm5), tl.maximum(cm6, cm7)),
            )

            type_idx = tl.load(MAX_CONV_ptr + block_max)
            fi = tl.arange(0, 32)
            err = (
                tl.load(QE_ptr + fi * 32 + cm0) + tl.load(QE_ptr + fi * 32 + cm1)
              + tl.load(QE_ptr + fi * 32 + cm2) + tl.load(QE_ptr + fi * 32 + cm3)
              + tl.load(QE_ptr + fi * 32 + cm4) + tl.load(QE_ptr + fi * 32 + cm5)
              + tl.load(QE_ptr + fi * 32 + cm6) + tl.load(QE_ptr + fi * 32 + cm7)
            )
            t_start = tl.load(TYPE_START_ptr + type_idx)
            t_count = tl.load(TYPE_COUNT_ptr + type_idx)
            valid = (fi >= t_start) & (fi < t_start + t_count)
            masked_err = tl.where(valid, err, 2147483647)
            min_e = tl.min(masked_err)
            best_fmt = tl.max(tl.where(masked_err == min_e, fi, -1))

            tl.store(BEST_FMT_ptr + block_id, best_fmt)
            tl.store(SHARED_EXP_ptr + block_id, shared_exp)

@triton.jit
def _profile_quantize_kernel(
    A_ptr,
    BEST_FMT_ptr,
    SHARED_EXP_ptr,
    QV_ptr,
    OUT_ptr,
    total_blocks,
    scale_bits: tl.constexpr,
    BLOCK_ELEMS: tl.constexpr,
    BLOCKS_PER_PG: tl.constexpr,
):
    pid = tl.program_id(0)
    base_block = pid * BLOCKS_PER_PG
    for bi in range(BLOCKS_PER_PG):
        block_id = base_block + bi
        if block_id < total_blocks:
            offs = block_id * BLOCK_ELEMS + tl.arange(0, BLOCK_ELEMS)
            a = tl.load(A_ptr + offs).to(tl.float32)
            shared_exp = tl.load(SHARED_EXP_ptr + block_id)
            best_fmt = tl.load(BEST_FMT_ptr + block_id)

            # Recompute raw_exp for the >-18 mask (cheap, avoids storing it)
            abs_a = tl.abs(a)
            max_val = tl.max(abs_a)
            FP16_MIN_NORMAL: tl.constexpr = 6.103515625e-05
            safe_max = max_val + FP16_MIN_NORMAL * (max_val == 0.0).to(tl.float32)
            _bits = safe_max.to(tl.int32, bitcast=True)
            raw_exp = ((_bits >> 23) & 0xFF).to(tl.float32) - 127.0
            a = a * (raw_exp > -18.0).to(tl.float32)

            scale = tl.math.exp2(shared_exp)
            a_div = tl.where(a != 0.0, a / scale, 0.0)
            sign = tl.where(a_div > 0.0, 1.0, tl.where(a_div < 0.0, -1.0, 0.0))
            abs_div = tl.abs(a_div)
            int_idx = tl.minimum(tl.math.floor(abs_div * 2.0), 31.0).to(tl.int32)

            qv = tl.load(QV_ptr + best_fmt * 32 + int_idx).to(tl.float32)
            out = qv * scale * sign
            tl.store(OUT_ptr + offs, out)


def _flatten_to_blocks(A, BS):
    orig_shape = A.shape
    D = orig_shape[-1]
    A_2d = A.reshape(-1, D)
    num_rows = A_2d.shape[0]
    D_padded = (D + BS - 1) // BS * BS
    if D_padded != D:
        A_2d = F.pad(A_2d, (0, D_padded - D), value=0.0)
    total_blocks = num_rows * (D_padded // BS)
    A_flat = A_2d.reshape(total_blocks, BS)
    return A_flat, num_rows, D, D_padded, total_blocks


def _unflatten(out_flat, num_rows, D, D_padded, orig_shape):
    out_2d = out_flat.reshape(num_rows, D_padded)
    if D_padded != D:
        out_2d = out_2d[:, :D].contiguous()
    return out_2d.reshape(orig_shape)


_VALUE_TO_CATEGORY = None

def _ensure_category_table(device):
    global _VALUE_TO_CATEGORY
    if _VALUE_TO_CATEGORY is not None and _VALUE_TO_CATEGORY.device == device:
        return
    categories = [
        [0, 1], [2, 3], [4, 5, 6], [7, 8, 9],
        [10, 11, 12, 13], [14, 15, 16, 17, 18],
        [19, 20, 21, 22, 23, 24], [25, 26, 27, 28, 29, 30, 31],
    ]
    tbl = torch.zeros(sum(len(c) for c in categories), dtype=torch.long, device=device)
    for cat_idx, cat_list in enumerate(categories):
        for val in cat_list:
            tbl[val] = cat_idx
    _VALUE_TO_CATEGORY = tbl


def _apply_semantic_replacement(best_fmt, profiler, B, L, blocks_per_row):
    """Apply semantic format replacement. Must run under
    torch.use_deterministic_algorithms(True) to match the Python reference
    (duplicate-index assignment semantics differ between modes)."""
    device = best_fmt.device
    _ensure_category_table(device)

    imp_tokens = profiler.semantic_important_tokens
    if imp_tokens is None:
        return
    formatbooks = profiler.semantic_important_formatbooks  # (B, num_imp, 8)

    prev_det = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    best_fmt_3d = best_fmt.reshape(B, L, blocks_per_row)

    # anchor tokens
    valid_mask = (imp_tokens >= 0) & (imp_tokens < L)
    b_idx, imp_idx = torch.where(valid_mask)
    if len(b_idx) > 0:
        local_tok = imp_tokens[b_idx, imp_idx]
        cur_fmts = best_fmt_3d[b_idx, local_tok]
        cat_idx = _VALUE_TO_CATEGORY[cur_fmts.long()]
        fb = formatbooks[b_idx, imp_idx]
        best_fmt_3d[b_idx, local_tok] = fb.gather(1, cat_idx).to(best_fmt.dtype)

    # correlated tokens
    rel_tokens = profiler.semantic_correlated_tokens
    if rel_tokens is None:
        torch.use_deterministic_algorithms(prev_det)
        return
    rel_valid = (rel_tokens >= 0) & (rel_tokens < L)
    self_mask = rel_tokens != imp_tokens.unsqueeze(-1)
    valid_all = rel_valid & self_mask
    b_idx2, imp_seq_idx, corr_idx = torch.where(valid_all)
    if len(corr_idx) > 0:
        local_tok2 = rel_tokens[b_idx2, imp_seq_idx, corr_idx]
        cur_fmts2 = best_fmt_3d[b_idx2, local_tok2]
        cat_idx2 = _VALUE_TO_CATEGORY[cur_fmts2.long()]
        fb2 = formatbooks[b_idx2, imp_seq_idx]
        best_fmt_3d[b_idx2, local_tok2] = fb2.gather(1, cat_idx2).to(best_fmt.dtype)

    torch.use_deterministic_algorithms(prev_det)

@torch.no_grad()
def profile_activation_triton_full(
    ind: torch.Tensor,
    scale_bits: int = 5,
    block_size: Optional[List[int]] = None,
    axes: Optional[List[int]] = None,
    weight: bool = False,
    proj_num: int = 0,
    decomposition_vector: bool = False,
    decomposition_matrix: bool = False,
    decomposition_matrix_by_batch: bool = False,
    semantic_aware: bool = False,
    profiler=None,
) -> torch.Tensor:
    """Triton-accelerated profile_activation for semantic + decomposition paths.

    Bit-exact with ActivationProfiler.profile_activation.
    """
    if block_size is None:
        block_size = [1, 16]
    if axes is None:
        axes = [-2, -1]

    device = ind.device
    _ensure_tables(device)
    # Re-import cached tables (populated by _ensure_tables)
    #from .profile_triton import _QV_FLAT, _QE_FLAT, _MAX_CONV, _TYPE_START, _TYPE_COUNT

    BS = block_size[-1]
    BLOCK_ELEMS = BS
    assert BLOCK_ELEMS % 8 == 0
    CHUNK_SIZE = BLOCK_ELEMS // 8
    TILE_BLOCKS_FMT = 32    # format kernel: heavier → small tile optimal (sweep result)
    TILE_BLOCKS_QUANT = 64   # fused quantize kernel: 64 optimal (sweep result)
    TILE_BLOCKS_ONESHOT = 128  # one-shot kernel: moderate

    A_orig = ind.to(torch.float32)
    orig_shape = A_orig.shape
    B = orig_shape[0]
    L = orig_shape[1] if A_orig.ndim >= 3 else orig_shape[0]
    D = orig_shape[-1]
    D_padded = (D + BS - 1) // BS * BS
    blocks_per_row = D_padded // BS

    need_decomp = (
        decomposition_vector
        or (decomposition_matrix and profiler is not None
            and getattr(profiler, 'decomp_token', None) is not None)
        or (decomposition_matrix_by_batch and profiler is not None
            and getattr(profiler, 'decomp_batch', None) is not None)
    )
    num_iters = 2 if need_decomp else 1

    A_flat, num_rows, _, _, total_blocks = _flatten_to_blocks(A_orig, BS)

    best_fmt = torch.empty(total_blocks, dtype=torch.int32, device=device)
    shared_exp = torch.empty(total_blocks, dtype=torch.float32, device=device)

    acc = torch.empty(orig_shape, dtype=torch.float32, device=device)
    acc2 = None

    prev_exp = None
    A_current_flat = A_flat  # fp32

    need_semantic = (
        semantic_aware and profiler is not None
        and getattr(profiler, 'semantic_important_tokens', None) is not None
    )

    is_token_subset = (decomposition_matrix and profiler is not None
                       and getattr(profiler, 'decomp_token', None) is not None)
    is_batch_subset = (decomposition_matrix_by_batch and profiler is not None
                       and getattr(profiler, 'decomp_batch', None) is not None)

    use_two_phase = need_semantic
    if not use_two_phase:
        grid_oneshot = (triton.cdiv(total_blocks, TILE_BLOCKS_ONESHOT),)
        out_flat = torch.empty(
            total_blocks, BLOCK_ELEMS, dtype=torch.float32, device=device,
        )
        _profile_quant_tiled_kernel[grid_oneshot](
            A_current_flat, out_flat,
            _QV_FLAT, _QE_FLAT, _MAX_CONV, _TYPE_START, _TYPE_COUNT,
            total_blocks,
            scale_bits=scale_bits, BS=BLOCK_ELEMS,
            CHUNK_SIZE=CHUNK_SIZE, TILE_BLOCKS=TILE_BLOCKS_ONESHOT,
        )
        if num_iters == 2:
            grid_fmt = (triton.cdiv(total_blocks, TILE_BLOCKS_FMT),)
            _profile_format_tiled_kernel[grid_fmt](
                A_current_flat, best_fmt, shared_exp,
                best_fmt,
                _QE_FLAT, _MAX_CONV, _TYPE_START, _TYPE_COUNT,
                total_blocks,
                has_prev=0,
                scale_bits=scale_bits, BS=BLOCK_ELEMS,
                CHUNK_SIZE=CHUNK_SIZE, TILE_BLOCKS=TILE_BLOCKS_FMT,
            )
    else:
        grid_fmt = (triton.cdiv(total_blocks, TILE_BLOCKS_FMT),)
        int_idx_flat = torch.empty(total_blocks * BLOCK_ELEMS, dtype=torch.int32, device=device)
        sign_flat = torch.empty(total_blocks * BLOCK_ELEMS, dtype=torch.float32, device=device)
        _profile_format_emit_tiled_kernel[grid_fmt](
            A_current_flat, best_fmt, shared_exp,
            int_idx_flat, sign_flat,
            best_fmt,
            _QE_FLAT, _MAX_CONV, _TYPE_START, _TYPE_COUNT,
            total_blocks,
            has_prev=0,
            scale_bits=scale_bits, BS=BLOCK_ELEMS,
            CHUNK_SIZE=CHUNK_SIZE, TILE_BLOCKS=TILE_BLOCKS_FMT,
        )
        _apply_semantic_replacement(best_fmt, profiler, B, L, blocks_per_row)
        grid_quant = (triton.cdiv(total_blocks, TILE_BLOCKS_QUANT),)
        out_flat = torch.empty(
            total_blocks, BLOCK_ELEMS, dtype=torch.float32, device=device,
        )
        _profile_quantize_fused_tiled_kernel[grid_quant](
            int_idx_flat, sign_flat, best_fmt, shared_exp,
            _QV_FLAT, out_flat,
            total_blocks,
            BS=BLOCK_ELEMS, TILE_BLOCKS=TILE_BLOCKS_QUANT,
        )
        del int_idx_flat, sign_flat

    result = _unflatten(out_flat, num_rows, D, D_padded, orig_shape)
    acc.copy_(result)

    if num_iters == 2:
        prev_exp_full = shared_exp.clone() - 1.0

        if is_token_subset:
            # Only quantize decomp_token positions (e.g. 25% of L)
            decomp_idx = torch.as_tensor(profiler.decomp_token, device=device, dtype=torch.long)
            K = decomp_idx.shape[1]
            b_idx = torch.arange(B, device=device)[:, None]

            residual = A_orig[b_idx, decomp_idx] - acc[b_idx, decomp_idx]  # (B, K, D)

            # Extract prev_exp for subset blocks
            full_rows = (b_idx * L + decomp_idx).reshape(-1)  # (B*K,)
            blk_off = torch.arange(blocks_per_row, device=device)
            full_block_idx = (full_rows[:, None] * blocks_per_row + blk_off).reshape(-1)
            prev_exp_sub = prev_exp_full[full_block_idx]

            # Quantize subset
            res_flat, res_nr, _, res_Dp, res_tb = _flatten_to_blocks(residual, BS)
            grid_fmt_s = (triton.cdiv(res_tb, TILE_BLOCKS_FMT),)
            best_fmt_sub = torch.empty(res_tb, dtype=torch.int32, device=device)
            shared_exp_sub = torch.empty(res_tb, dtype=torch.float32, device=device)

            if need_semantic:
                # Phase-fused with semantic: emit intermediates for fused quantize
                int_idx_sub = torch.empty(res_tb * BLOCK_ELEMS, dtype=torch.int32, device=device)
                sign_sub = torch.empty(res_tb * BLOCK_ELEMS, dtype=torch.float32, device=device)
                _profile_format_emit_tiled_kernel[grid_fmt_s](
                    res_flat, best_fmt_sub, shared_exp_sub,
                    int_idx_sub, sign_sub,
                    prev_exp_sub,
                    _QE_FLAT, _MAX_CONV, _TYPE_START, _TYPE_COUNT,
                    res_tb, has_prev=1, scale_bits=scale_bits, BS=BLOCK_ELEMS,
                    CHUNK_SIZE=CHUNK_SIZE, TILE_BLOCKS=TILE_BLOCKS_FMT,
                )

                # Remap semantic tokens: global L-indices → local K-indices
                global_to_local = torch.full((B, L), -1, dtype=torch.long, device=device)
                local_k = torch.arange(K, device=device)[None, :].expand(B, -1)
                global_to_local[b_idx, decomp_idx] = local_k

                saved_imp = profiler.semantic_important_tokens
                saved_corr = profiler.semantic_correlated_tokens
                profiler.semantic_important_tokens = global_to_local.gather(
                    1, saved_imp.clamp(min=0, max=L - 1))
                if saved_corr is not None:
                    cf = saved_corr.reshape(B, -1)
                    rc = global_to_local.gather(1, cf.clamp(min=0, max=L - 1))
                    profiler.semantic_correlated_tokens = rc.reshape(saved_corr.shape)

                _apply_semantic_replacement(best_fmt_sub, profiler, B, K, blocks_per_row)

                profiler.semantic_important_tokens = saved_imp
                profiler.semantic_correlated_tokens = saved_corr
                del global_to_local

                grid_q_s = (triton.cdiv(res_tb, TILE_BLOCKS_QUANT),)
                out_flat_sub = torch.empty(res_tb, BLOCK_ELEMS, dtype=torch.float32, device=device)
                _profile_quantize_fused_tiled_kernel[grid_q_s](
                    int_idx_sub, sign_sub, best_fmt_sub, shared_exp_sub,
                    _QV_FLAT, out_flat_sub,
                    res_tb, BS=BLOCK_ELEMS, TILE_BLOCKS=TILE_BLOCKS_QUANT,
                )
                del int_idx_sub, sign_sub
            else:
                # Two-phase without semantic
                _profile_format_tiled_kernel[grid_fmt_s](
                    res_flat, best_fmt_sub, shared_exp_sub, prev_exp_sub,
                    _QE_FLAT, _MAX_CONV, _TYPE_START, _TYPE_COUNT,
                    res_tb, has_prev=1, scale_bits=scale_bits, BS=BLOCK_ELEMS,
                    CHUNK_SIZE=CHUNK_SIZE, TILE_BLOCKS=TILE_BLOCKS_FMT,
                )
                grid_q_s = (triton.cdiv(res_tb, TILE_BLOCKS_QUANT),)
                out_flat_sub = torch.empty(res_tb, BLOCK_ELEMS, dtype=torch.float32, device=device)
                _profile_quantize_tiled_kernel[grid_q_s](
                    res_flat, best_fmt_sub, shared_exp_sub, _QV_FLAT, out_flat_sub,
                    res_tb, scale_bits=scale_bits, BS=BLOCK_ELEMS,
                    TILE_BLOCKS=TILE_BLOCKS_QUANT,
                )

            acc2 = _unflatten(out_flat_sub, res_nr, D, res_Dp, residual.shape)

        elif is_batch_subset:
            # Only quantize decomp_batch positions
            db = profiler.decomp_batch  # 1D
            residual = A_orig[db] - acc[db]  # (K_batch, T, D)

            T_dim = A_orig.shape[1]
            bpb = T_dim * blocks_per_row
            batch_starts = db * bpb
            batch_offs = torch.arange(bpb, device=device)
            full_block_idx = (batch_starts[:, None] + batch_offs).reshape(-1)
            prev_exp_sub = prev_exp_full[full_block_idx]

            res_flat, res_nr, _, res_Dp, res_tb = _flatten_to_blocks(residual, BS)
            grid_fmt_s = (triton.cdiv(res_tb, TILE_BLOCKS_FMT),)
            best_fmt_sub = torch.empty(res_tb, dtype=torch.int32, device=device)
            shared_exp_sub = torch.empty(res_tb, dtype=torch.float32, device=device)

            _profile_format_tiled_kernel[grid_fmt_s](
                res_flat, best_fmt_sub, shared_exp_sub, prev_exp_sub,
                _QE_FLAT, _MAX_CONV, _TYPE_START, _TYPE_COUNT,
                res_tb, has_prev=1, scale_bits=scale_bits, BS=BLOCK_ELEMS,
                CHUNK_SIZE=CHUNK_SIZE, TILE_BLOCKS=TILE_BLOCKS_FMT,
            )
            grid_q_s = (triton.cdiv(res_tb, TILE_BLOCKS_QUANT),)
            out_flat_sub = torch.empty(res_tb, BLOCK_ELEMS, dtype=torch.float32, device=device)
            _profile_quantize_tiled_kernel[grid_q_s](
                res_flat, best_fmt_sub, shared_exp_sub, _QV_FLAT, out_flat_sub,
                res_tb, scale_bits=scale_bits, BS=BLOCK_ELEMS,
                TILE_BLOCKS=TILE_BLOCKS_QUANT,
            )

            acc2 = _unflatten(out_flat_sub, res_nr, D, res_Dp, residual.shape)

        else:
            # Full residual (decomposition_vector)
            A_current = A_orig - result
            A_current_flat, _, _, _, _ = _flatten_to_blocks(A_current, BS)

            grid_fmt = (triton.cdiv(total_blocks, TILE_BLOCKS_FMT),)
            _profile_format_tiled_kernel[grid_fmt](
                A_current_flat, best_fmt, shared_exp,
                prev_exp_full,
                _QE_FLAT, _MAX_CONV, _TYPE_START, _TYPE_COUNT,
                total_blocks, has_prev=1, scale_bits=scale_bits, BS=BLOCK_ELEMS,
                CHUNK_SIZE=CHUNK_SIZE, TILE_BLOCKS=TILE_BLOCKS_FMT,
            )
            grid_quant = (triton.cdiv(total_blocks, TILE_BLOCKS_QUANT),)
            out_flat2 = torch.empty(total_blocks, BLOCK_ELEMS, dtype=torch.float32, device=device)
            _profile_quantize_tiled_kernel[grid_quant](
                A_current_flat, best_fmt, shared_exp, _QV_FLAT, out_flat2,
                total_blocks, scale_bits=scale_bits, BS=BLOCK_ELEMS,
                TILE_BLOCKS=TILE_BLOCKS_QUANT,
            )
            acc2 = _unflatten(out_flat2, num_rows, D, D_padded, orig_shape)

    out_dtype = ind.dtype
    if acc2 is not None:
        return acc.to(out_dtype), acc2.to(out_dtype)
    return acc.to(out_dtype)


def make_triton_full_quant(profiler, scale_bits=5, block_size=None, axes=None,
                           semantic_aware=False,
                           decomposition_matrix=False,
                           decomposition_matrix_by_batch=False):
    """Return a callable with the same signature as profiler.profile_activation."""
    return partial(
        profile_activation_triton_full,
        scale_bits=scale_bits,
        block_size=block_size,
        axes=axes,
        weight=False,
        semantic_aware=semantic_aware,
        decomposition_matrix=decomposition_matrix,
        decomposition_matrix_by_batch=decomposition_matrix_by_batch,
        profiler=profiler,
    )
