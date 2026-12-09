import torch
import triton
import triton.language as tl
from typing import Optional, List

from .quantization.bd_ops import _reshape_to_blocks, _undo_reshape_to_blocks


############## Precomputed constant tables ###############
_MAX_CONV_CPU = torch.tensor(
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
     0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 7],
    dtype=torch.int32,
)
_TYPE_START_CPU = torch.tensor([0, 2, 4, 7, 10, 14, 19, 25], dtype=torch.int32)
_TYPE_COUNT_CPU = torch.tensor([2, 2, 3, 3,  4,  5,  6,  7], dtype=torch.int32)

# value_to_category: maps format index (0-31) → category index (0-7)
_VALUE_TO_CATEGORY_CPU = torch.tensor(
    [0, 0, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4, 5, 5,
     5, 5, 5, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7],
    dtype=torch.long,
)

_QV_FLAT: torch.Tensor | None = None
_QE_FLAT: torch.Tensor | None = None
_MAX_CONV: torch.Tensor | None = None
_TYPE_START: torch.Tensor | None = None
_TYPE_COUNT: torch.Tensor | None = None
_VALUE_TO_CATEGORY: torch.Tensor | None = None


def _ensure_tables(device: torch.device):
    global _QV_FLAT, _QE_FLAT, _MAX_CONV, _TYPE_START, _TYPE_COUNT, _VALUE_TO_CATEGORY
    if _QV_FLAT is not None and _QV_FLAT.device == device:
        return

    from .profile import ActivationProfiler

    prof = ActivationProfiler(device=torch.device("cpu"))
    names = list(prof.formatbook.keys())

    qv = torch.stack([prof.qvalue[n] for n in names], dim=0)  # (32, 32) fp16
    qe = torch.stack([prof.qerror[n] for n in names], dim=0)  # (32, 32) int

    _QV_FLAT = qv.reshape(-1).to(device=device, dtype=torch.float16)
    _QE_FLAT = qe.reshape(-1).to(device=device, dtype=torch.int32)
    _MAX_CONV = _MAX_CONV_CPU.to(device=device)
    _TYPE_START = _TYPE_START_CPU.to(device=device)
    _TYPE_COUNT = _TYPE_COUNT_CPU.to(device=device)
    _VALUE_TO_CATEGORY = _VALUE_TO_CATEGORY_CPU.to(device=device)


@triton.jit
def _profile_quant_ext_kernel(
    A_ptr,
    OUT_ptr,
    BEST_FMT_ptr,        
    RAW_EXP_ptr,         
    INT_IDX_ptr,         
    SIGN_ptr,            
    ADJ_EXP_ptr,         
    QV_ptr,
    QE_ptr,
    MAX_CONV_ptr,
    TYPE_START_ptr,
    TYPE_COUNT_ptr,
    num_blocks,
    scale_bits: tl.constexpr,
    BLOCK_ELEMS: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    HAS_PREV_EXP: tl.constexpr,
    PREV_EXP_ptr,        
    EMIT_INTERMEDIATES: tl.constexpr,  # True for semantic path
    TILE_BLOCKS: tl.constexpr,         # blocks processed per program
):
    pid = tl.program_id(0)
    block_ids = pid * TILE_BLOCKS + tl.arange(0, TILE_BLOCKS)
    vmask = block_ids < num_blocks

    elem_offs = block_ids[:, None] * BLOCK_ELEMS + tl.arange(0, BLOCK_ELEMS)[None, :]
    a = tl.load(A_ptr + elem_offs, mask=vmask[:, None], other=0.0).to(tl.float32)

    #Shared exponent
    abs_a = tl.abs(a)
    max_val = tl.max(abs_a, axis=1)

    FP16_MIN_NORMAL: tl.constexpr = 6.103515625e-05
    safe_max = max_val + FP16_MIN_NORMAL * (max_val == 0.0).to(tl.float32)

    _bits = safe_max.to(tl.int32, bitcast=True)
    raw_exp = ((_bits >> 23) & 0xFF).to(tl.float32) - 127.0

    # Decomposition iter=1
    if HAS_PREV_EXP:
        prev_e = tl.load(PREV_EXP_ptr + block_ids, mask=vmask, other=0.0)
        raw_exp = tl.minimum(raw_exp, prev_e)

    # Store raw exponent (after min w/ prev, before -3 adjustment)
    tl.store(RAW_EXP_ptr + block_ids, raw_exp, mask=vmask)

    # Numerical-stability mask
    a = a * (raw_exp[:, None] > -18.0).to(tl.float32)

    # Adjust exponent (offset 3 to make [0,16) from [0,2))
    shared_exp = raw_exp - 3.0
    SCALE_EMAX: tl.constexpr = (1 << (scale_bits - 1)) - 1
    shared_exp = tl.minimum(tl.maximum(shared_exp, -SCALE_EMAX + 0.0),
                            SCALE_EMAX + 0.0)

    # Normalization
    scale = tl.math.exp2(shared_exp)
    a_div = tl.where(a != 0.0, a / scale[:, None], 0.0)

    # Find the corresponding 0.5-wide bin for each normalized value
    sign = tl.where(a_div > 0.0, 1.0,
           tl.where(a_div < 0.0, -1.0, 0.0))
    abs_div = tl.abs(a_div)
    int_idx = tl.minimum(tl.math.floor(abs_div * 2.0), 31.0).to(tl.int32)

    # Store intermediates for semantic re-quantization
    if EMIT_INTERMEDIATES:
        tl.store(INT_IDX_ptr + elem_offs, int_idx, mask=vmask[:, None])
        tl.store(SIGN_ptr + elem_offs, sign, mask=vmask[:, None])
        tl.store(ADJ_EXP_ptr + block_ids, shared_exp, mask=vmask)

    # 8-group-wise maximum extraction
    cid = tl.arange(0, BLOCK_ELEMS)[None, :] // CHUNK_SIZE
    cm0 = tl.max(tl.where(cid == 0, int_idx, 0), axis=1)
    cm1 = tl.max(tl.where(cid == 1, int_idx, 0), axis=1)
    cm2 = tl.max(tl.where(cid == 2, int_idx, 0), axis=1)
    cm3 = tl.max(tl.where(cid == 3, int_idx, 0), axis=1)
    cm4 = tl.max(tl.where(cid == 4, int_idx, 0), axis=1)
    cm5 = tl.max(tl.where(cid == 5, int_idx, 0), axis=1)
    cm6 = tl.max(tl.where(cid == 6, int_idx, 0), axis=1)
    cm7 = tl.max(tl.where(cid == 7, int_idx, 0), axis=1)

    # block max
    block_max = tl.maximum(
        tl.maximum(tl.maximum(cm0, cm1), tl.maximum(cm2, cm3)),
        tl.maximum(tl.maximum(cm4, cm5), tl.maximum(cm6, cm7)),
    )

    # Type lookup based on dynamic range (block max)
    type_idx = tl.load(MAX_CONV_ptr + block_max, mask=vmask, other=0)

    # Error-based format selection 
    fi = tl.arange(0, 32)
    err = (
        tl.load(QE_ptr + fi[:, None] * 32 + cm0[None, :], mask=vmask[None, :], other=0)
      + tl.load(QE_ptr + fi[:, None] * 32 + cm1[None, :], mask=vmask[None, :], other=0)
      + tl.load(QE_ptr + fi[:, None] * 32 + cm2[None, :], mask=vmask[None, :], other=0)
      + tl.load(QE_ptr + fi[:, None] * 32 + cm3[None, :], mask=vmask[None, :], other=0)
      + tl.load(QE_ptr + fi[:, None] * 32 + cm4[None, :], mask=vmask[None, :], other=0)
      + tl.load(QE_ptr + fi[:, None] * 32 + cm5[None, :], mask=vmask[None, :], other=0)
      + tl.load(QE_ptr + fi[:, None] * 32 + cm6[None, :], mask=vmask[None, :], other=0)
      + tl.load(QE_ptr + fi[:, None] * 32 + cm7[None, :], mask=vmask[None, :], other=0)
    )

    t_start = tl.load(TYPE_START_ptr + type_idx, mask=vmask, other=0)
    t_count = tl.load(TYPE_COUNT_ptr + type_idx, mask=vmask, other=1)
    valid_fmt = (fi[:, None] >= t_start[None, :]) & (fi[:, None] < t_start[None, :] + t_count[None, :])
    masked_err = tl.where(valid_fmt, err, 2147483647)

    min_e = tl.min(masked_err, axis=0)
    best_fmt = tl.max(tl.where(masked_err == min_e[None, :], fi[:, None], -1), axis=0)

    # Store best format index
    tl.store(BEST_FMT_ptr + block_ids, best_fmt, mask=vmask)

    # Final LUT based quantization
    qv = tl.load(QV_ptr + best_fmt[:, None] * 32 + int_idx, mask=vmask[:, None], other=0.0).to(tl.float32)
    out = qv * scale[:, None] * sign
    tl.store(OUT_ptr + elem_offs, out, mask=vmask[:, None])

@triton.jit
def _requant_from_intermediates_kernel(
    OUT_ptr,
    INT_IDX_ptr,      
    SIGN_ptr,         
    ADJ_EXP_ptr,      
    BEST_FMT_ptr,     
    QV_ptr,
    num_blocks,
    BLOCK_ELEMS: tl.constexpr,
    TILE_BLOCKS: tl.constexpr,
):
    pid = tl.program_id(0)
    block_ids = pid * TILE_BLOCKS + tl.arange(0, TILE_BLOCKS)
    vmask = block_ids < num_blocks

    elem_offs = block_ids[:, None] * BLOCK_ELEMS + tl.arange(0, BLOCK_ELEMS)[None, :]

    int_idx = tl.load(INT_IDX_ptr + elem_offs, mask=vmask[:, None], other=0)
    sign = tl.load(SIGN_ptr + elem_offs, mask=vmask[:, None], other=0.0)
    adj_exp = tl.load(ADJ_EXP_ptr + block_ids, mask=vmask, other=0.0)
    best_fmt = tl.load(BEST_FMT_ptr + block_ids, mask=vmask, other=0)

    scale = tl.math.exp2(adj_exp)
    qv = tl.load(QV_ptr + best_fmt[:, None] * 32 + int_idx, mask=vmask[:, None], other=0.0).to(tl.float32)
    out = qv * scale[:, None] * sign
    tl.store(OUT_ptr + elem_offs, out, mask=vmask[:, None])


def _prepare_blocks(A, axes, block_size):
    A_blocked, new_axes, orig_shape, padded_shape = _reshape_to_blocks(
        A, axes, block_size
    )
    shared_exp_axes = [a + 1 for a in new_axes]

    all_dims = list(range(A_blocked.ndim))
    non_block_dims = [d for d in all_dims if d not in shared_exp_axes]
    block_dims = sorted(shared_exp_axes)

    perm = non_block_dims + block_dims
    A_perm = A_blocked.permute(perm).contiguous()

    block_total = 1
    for d in block_dims:
        block_total *= A_blocked.shape[d]

    num_blocks = A_perm.numel() // block_total
    A_flat = A_perm.reshape(num_blocks, block_total)

    BLOCK_ELEMS = triton.next_power_of_2(block_total)
    if BLOCK_ELEMS != block_total:
        A_flat = torch.nn.functional.pad(A_flat, (0, BLOCK_ELEMS - block_total), value=0.0)

    assert BLOCK_ELEMS % 8 == 0
    CHUNK_SIZE = BLOCK_ELEMS // 8

    reshape_info = dict(
        perm=perm,
        perm_shape=[A_perm.shape[i] for i in range(A_perm.ndim)],
        orig_shape=orig_shape,
        padded_shape=padded_shape,
        new_axes=new_axes,
        block_total=block_total,
    )
    return A_flat, num_blocks, block_total, BLOCK_ELEMS, CHUNK_SIZE, reshape_info


def _finish_blocks(out_flat, block_total, BLOCK_ELEMS, reshape_info, axes):
    if BLOCK_ELEMS != block_total:
        out_flat = out_flat[:, :block_total]

    out_perm = out_flat.reshape(reshape_info["perm_shape"])

    perm = reshape_info["perm"]
    inv_perm = [0] * len(perm)
    for i, p in enumerate(perm):
        inv_perm[p] = i
    A_out = out_perm.permute(inv_perm).contiguous()

    A_out = _undo_reshape_to_blocks(
        A_out, reshape_info["padded_shape"], reshape_info["orig_shape"],
        reshape_info["new_axes"]
    )
    return A_out

########### Main kernels ################

_EXT_TILE_BLOCKS = 32      # main quant kernel: heavy -> moderate tiling
_REQUANT_TILE_BLOCKS = 64  # requant/intermediates: lightweight -> aggressive tiling


def _run_ext_kernel(A_flat, num_blocks, BLOCK_ELEMS, CHUNK_SIZE,
                    scale_bits, device, prev_exp=None, emit_intermediates=False):

    out_flat = torch.empty(num_blocks, BLOCK_ELEMS, dtype=torch.float32, device=device)
    best_fmt = torch.empty(num_blocks, dtype=torch.int32, device=device)
    raw_exp  = torch.empty(num_blocks, dtype=torch.float32, device=device)

    if emit_intermediates:
        int_idx_flat = torch.empty(num_blocks * BLOCK_ELEMS, dtype=torch.int32, device=device)
        sign_flat    = torch.empty(num_blocks * BLOCK_ELEMS, dtype=torch.float32, device=device)
        adj_exp      = torch.empty(num_blocks, dtype=torch.float32, device=device)
    else:
        # dummy pointers
        int_idx_flat = out_flat.view(-1)[:1].to(torch.int32)
        sign_flat    = out_flat.view(-1)[:1]
        adj_exp      = raw_exp

    has_prev = prev_exp is not None
    prev_ptr = prev_exp if has_prev else raw_exp

    TILE = _EXT_TILE_BLOCKS
    grid = (triton.cdiv(num_blocks, TILE),)
    _profile_quant_ext_kernel[grid](
        A_flat, out_flat, best_fmt, raw_exp,
        int_idx_flat, sign_flat, adj_exp,
        _QV_FLAT, _QE_FLAT, _MAX_CONV, _TYPE_START, _TYPE_COUNT,
        num_blocks,
        scale_bits=scale_bits,
        BLOCK_ELEMS=BLOCK_ELEMS,
        CHUNK_SIZE=CHUNK_SIZE,
        HAS_PREV_EXP=has_prev,
        PREV_EXP_ptr=prev_ptr,
        EMIT_INTERMEDIATES=emit_intermediates,
        TILE_BLOCKS=TILE,
    )
    if emit_intermediates:
        return out_flat, best_fmt, raw_exp, int_idx_flat, sign_flat, adj_exp
    return out_flat, best_fmt, raw_exp



def _run_requant_from_intermediates(int_idx_flat, sign_flat, adj_exp,
                                    best_fmt, num_blocks, BLOCK_ELEMS, device):
    out_flat = torch.empty(num_blocks, BLOCK_ELEMS, dtype=torch.float32, device=device)
    TILE = _REQUANT_TILE_BLOCKS
    grid = (triton.cdiv(num_blocks, TILE),)
    _requant_from_intermediates_kernel[grid](
        out_flat,
        int_idx_flat, sign_flat, adj_exp, best_fmt,
        _QV_FLAT,
        num_blocks,
        BLOCK_ELEMS=BLOCK_ELEMS,
        TILE_BLOCKS=TILE,
    )
    return out_flat


def _apply_semantic_override(best_fmt_3d, profiler, start, end,
                              value_to_category):
    torch.use_deterministic_algorithms(True)
    imp_tokens = profiler.semantic_important_tokens  # (B, M)
    if imp_tokens is None:
        return None

    changed_set = set()

    # Anchor tokens
    valid_mask = (imp_tokens >= start) & (imp_tokens < end)
    b_indices, imp_indices = torch.where(valid_mask)
    if len(imp_indices) > 0:
        imp_tok_idx = imp_tokens[b_indices, imp_indices]
        local_idx = imp_tok_idx - start
        current_fmts = best_fmt_3d[b_indices, local_idx, :]        # (K, D_blocks)
        cat_indices = value_to_category[current_fmts]               # (K, D_blocks)
        formatbooks = profiler.semantic_important_formatbooks[
            b_indices, imp_indices, :
        ]                                                            # (K, 8)
        replacements = formatbooks.gather(1, cat_indices)           # (K, D_blocks)
        best_fmt_3d[b_indices, local_idx, :] = replacements
        for b_val, l_val in zip(b_indices.tolist(), local_idx.tolist()):
            changed_set.add((b_val, l_val))

    # Correlated tokens 
    rel_tokens = profiler.semantic_correlated_tokens  # (B, M, C)
    if rel_tokens is None:
        return changed_set if changed_set else None

    rel_valid = (rel_tokens >= start) & (rel_tokens < end)
    imp_expanded = imp_tokens.unsqueeze(-1)
    self_mask = (rel_tokens != imp_expanded)
    valid_all = rel_valid & self_mask

    b_indices, imp_seq_indices, corr_indices = torch.where(valid_all)
    if len(corr_indices) > 0:
        valid_rel = rel_tokens[b_indices, imp_seq_indices, corr_indices]
        local_indices = valid_rel - start
        current_fmts = best_fmt_3d[b_indices, local_indices, :]
        cat_indices = value_to_category[current_fmts]
        formatbooks = profiler.semantic_important_formatbooks[
            b_indices, imp_seq_indices, :
        ]
        replacements = formatbooks.gather(1, cat_indices)
        best_fmt_3d[b_indices, local_indices, :] = replacements
        for b_val, l_val in zip(b_indices.tolist(), local_indices.tolist()):
            changed_set.add((b_val, l_val))

    torch.use_deterministic_algorithms(False)
    return changed_set if changed_set else None


@torch.no_grad()
def profile_activation_triton_full(
    ind: torch.Tensor,
    profiler,
    scale_bits: int = 5,
    block_size: Optional[List[int]] = None,
    axes: Optional[List[int]] = None,
    decomposition_vector: bool = False,
    semantic_aware: bool = False,
):
    """Triton-accelerated profile_activation with decomposition and
    semantic-aware support.

    Bit-exact with ActivationProfiler.profile_activation(weight=False).

    Returns:
        (acc, acc2) if decomposition_vector else acc
    """
    if block_size is None:
        block_size = [1, 32]
    if axes is None:
        axes = [-2, -1]

    device = ind.device
    _ensure_tables(device)

    axes_list = [axes] if isinstance(axes, int) else list(axes)
    axes_list = [a + ind.ndim if a < 0 else a for a in axes_list]

    A = ind.to(torch.float16)
    is_2d = (A.ndim == 2)
    N = A.size(0) if is_2d else A.size(1)

    acc = torch.empty(ind.shape, dtype=ind.dtype, device=device)
    if decomposition_vector:
        acc2 = torch.empty(ind.shape, dtype=ind.dtype, device=device)

    chunk_size = 8900 # not important. arbitrary
    num_iters = 2 if decomposition_vector else 1

    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        x_chunk = A[start:end] if is_2d else A[:, start:end]

        x_flat, num_blocks, block_total, BLOCK_ELEMS, CHUNK_SIZE, rinfo = \
            _prepare_blocks(x_chunk, axes_list, block_size)

        if is_2d:
            B_chunk, L_chunk = 1, end - start
        else:
            B_chunk, L_chunk = x_chunk.shape[0], end - start
        D_blocks = num_blocks // (B_chunk * L_chunk) if B_chunk * L_chunk > 0 else 0

        # Keep original flat input for residual computation in decomp
        x_flat_orig = x_flat
        saved_raw_exp_iter0 = None
        out_flat_iter0 = None

        for it in range(num_iters):
            need_intermediates = (semantic_aware and
                                  profiler.semantic_important_tokens is not None and
                                  it == 0)

            if it == 0:
                if need_intermediates:
                    out_flat, best_fmt, raw_exp, int_idx_flat, sign_flat, adj_exp_flat = \
                        _run_ext_kernel(
                            x_flat, num_blocks, BLOCK_ELEMS, CHUNK_SIZE,
                            scale_bits, device, prev_exp=None,
                            emit_intermediates=True,
                        )
                else:
                    out_flat, best_fmt, raw_exp = _run_ext_kernel(
                        x_flat, num_blocks, BLOCK_ELEMS, CHUNK_SIZE,
                        scale_bits, device, prev_exp=None,
                    )
                saved_raw_exp_iter0 = raw_exp
            else:
                # Residual = masked_input(iter0) - quantized(iter0)
                mask = (saved_raw_exp_iter0 > -18.0).float().unsqueeze(-1)
                masked_input = x_flat_orig * mask
                residual_flat = masked_input - out_flat_iter0
                del masked_input, mask

                # prev_exp for iter=1: adjusted_exp_iter0 - 1
                scale_emax = 2 ** (scale_bits - 1) - 1
                adj_exp_0 = torch.clamp(
                    saved_raw_exp_iter0 - 3.0, -scale_emax, scale_emax
                )
                prev_exp = adj_exp_0 - 1.0

                out_flat, best_fmt, raw_exp = _run_ext_kernel(
                    residual_flat, num_blocks, BLOCK_ELEMS, CHUNK_SIZE,
                    scale_bits, device, prev_exp=prev_exp,
                )

            # Semantic override
            if need_intermediates:
                best_fmt_long = best_fmt.long()
                if is_2d:
                    best_fmt_3d = best_fmt_long.reshape(1, L_chunk, D_blocks)
                else:
                    best_fmt_3d = best_fmt_long.reshape(B_chunk, L_chunk, D_blocks)
                # We don't need changed_set anymore. Dummy variable
                changed_set = _apply_semantic_override(
                    best_fmt_3d, profiler, start, end, _VALUE_TO_CATEGORY,
                )

                new_best_fmt = best_fmt_3d.reshape(-1).int()
                out_flat = _run_requant_from_intermediates(
                    int_idx_flat, sign_flat, adj_exp_flat,
                    new_best_fmt, num_blocks, BLOCK_ELEMS, device,
                )

                del int_idx_flat, sign_flat, adj_exp_flat

            # Save iter=0 output for residual computation
            if it == 0 and decomposition_vector:
                out_flat_iter0 = out_flat

            # Store result
            result = _finish_blocks(out_flat, block_total, BLOCK_ELEMS, rinfo, axes_list)

            if it == 0:
                if is_2d:
                    acc[start:end] = result.squeeze(-1)
                else:
                    acc[:, start:end] = result.squeeze(-1)
            else:
                if is_2d:
                    acc2[start:end] = result.squeeze(-1)
                else:
                    acc2[:, start:end] = result.squeeze(-1)

            del result
            if it == 1 and 'residual_flat' in dir():
                del residual_flat

        del x_flat, x_flat_orig

    if decomposition_vector:
        return acc, acc2
    return acc


@torch.no_grad()
def semantic_analysis_triton(
    ind: torch.Tensor,
    profiler,
    scale_bits: int = 5,
    block_size: Optional[List[int]] = None,
    axes: Optional[List[int]] = None,
):
    if block_size is None:
        block_size = [1, 32]
    if axes is None:
        axes = [-2, -1]

    device = ind.device
    _ensure_tables(device)

    axes_list = [axes] if isinstance(axes, int) else list(axes)
    axes_list = [a + ind.ndim if a < 0 else a for a in axes_list]

    #  Extract important token activations 
    b = torch.arange(ind.shape[0], device=device)[:, None]
    x = ind[b, profiler.semantic_important_tokens, :]  # (B, M, D)

    # Format selection via Triton 
    x_fp16 = x.to(torch.float16)
    x_flat, num_blocks, block_total, BLOCK_ELEMS, CHUNK_SIZE, rinfo = \
        _prepare_blocks(x_fp16, axes_list, block_size)

    _, best_fmt, _ = _run_ext_kernel(
        x_flat, num_blocks, BLOCK_ELEMS, CHUNK_SIZE,
        scale_bits, device, prev_exp=None,
    )
    del x_flat

    B = ind.shape[0]
    M = profiler.semantic_important_tokens.shape[1]
    D_blocks = num_blocks // (B * M)
    best_formats = best_fmt.reshape(B, M, D_blocks).long()

    categories = [
        [0, 1],
        [2, 3],
        [4, 5, 6],
        [7, 8, 9],
        [10, 11, 12, 13],
        [14, 15, 16, 17, 18],
        [19, 20, 21, 22, 23, 24],
        [25, 26, 27, 28, 29, 30, 31],
    ]
    num_formats = sum(len(cat) for cat in categories)  # 32
    K = len(categories)
    categories_tensor = [
        torch.as_tensor(cat, device=device, dtype=torch.long)
        for cat in categories
    ]
    default_vals = torch.stack([
        cat[(1 + cat.numel()) // 2] for cat in categories_tensor
    ])  # (K,)

    L = D_blocks
    cat_sizes = torch.tensor([len(c) for c in categories_tensor], device=device)
    max_cat_size = cat_sizes.max().item()
    categories_padded = torch.zeros(K, max_cat_size, dtype=torch.long, device=device)
    valid_mask = torch.zeros(K, max_cat_size, dtype=torch.bool, device=device)
    for i, cat in enumerate(categories_tensor):
        categories_padded[i, :len(cat)] = cat.long()
        valid_mask[i, :len(cat)] = True

    vals = best_formats.reshape(-1, L).long()
    BM = vals.shape[0]
    offsets = torch.arange(BM, device=device).view(BM, 1) * num_formats
    vals_offset = vals + offsets

    hist = torch.bincount(vals_offset.reshape(-1), minlength=BM * num_formats)
    counts_global = hist.view(B, M, num_formats)
    cat_counts = counts_global[:, :, categories_padded]  # (B, M, K, max_cat_size)
    cat_counts = cat_counts * valid_mask.float()
    max_count = cat_counts.max(dim=-1).values  # (B, M, K)
    has_any = max_count > 0

    tied_mask = (cat_counts == max_count.unsqueeze(-1)) & valid_mask
    tie_counts = tied_mask.sum(dim=-1)
    target_rank = tie_counts // 2

    cumsum = tied_mask.long().cumsum(dim=-1)
    rank = cumsum - 1

    selected_mask = tied_mask & (rank == target_rank.unsqueeze(-1))
    chosen_vals = (selected_mask * categories_padded).sum(dim=-1)

    results = torch.where(
        has_any,
        chosen_vals,
        default_vals.view(1, 1, K).expand(B, M, K),
    )

    profiler.semantic_important_formatbooks = results
