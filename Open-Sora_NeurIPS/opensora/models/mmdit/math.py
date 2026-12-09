import torch
import math
from einops import rearrange
from flash_attn import flash_attn_func as flash_attn_func_v2
from liger_kernel.ops.rope import LigerRopeFunction
from torch import Tensor
from typing import Tuple

try:
    from flash_attn_interface import flash_attn_func as flash_attn_func_v3

    SUPPORT_FA3 = True
except:
    SUPPORT_FA3 = False


def flash_attn_func(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    if SUPPORT_FA3:
        return flash_attn_func_v3(q, k, v)[0]
    return flash_attn_func_v2(q, k, v)


def attention(q: Tensor, k: Tensor, v: Tensor, pe) -> Tensor:
    if isinstance(pe, torch.Tensor):
        q, k = apply_rope(q, k, pe)
    else:
        cos, sin = pe
        q, k = LigerRopeFunction.apply(q, k, cos, sin)
    q = rearrange(q, "B H L D -> B L H D")
    k = rearrange(k, "B H L D -> B L H D")
    v = rearrange(v, "B H L D -> B L H D")
    x = flash_attn_func(q, k, v)
    x = rearrange(x, "B L H D -> B L (H D)")

    return x
def make_tiling_1d(L: int, base: int, device=None):
    nb = max(1, L // base)              
    rem = L - nb * base                 # remainder
    sizes = torch.full((nb,), base, device=device, dtype=torch.long)
    if rem > 0:
        sizes[-rem:] += 1
    starts = torch.cat([torch.zeros(1, device=device, dtype=torch.long),
                        sizes.cumsum(0)[:-1]])
    return sizes, starts, nb
def pick_tile_representatives_image(
    attn_score_mean: torch.Tensor,  # (B, H*W)
    H: int, W: int,
    bh: int, bw: int,
    exclude_edge: bool = True,
):
    """
    Selecting anchor tokens for each spatial tile
    returns: rep_idx (B, Hb*Wb) in [0, H*W)
    """
    B, S, _= attn_score_mean.shape
    assert S == H * W
    device = attn_score_mean.device

    h_sizes, h_starts, Hb = make_tiling_1d(H, bh, device=device)   # (Hb,)
    w_sizes, w_starts, Wb = make_tiling_1d(W, bw, device=device)   # (Wb,)

    n_blk = Hb * Wb # spatial tile count

    #  tile coordinates (br,bc)
    blk = torch.arange(n_blk, device=device)
    br = blk // Wb  
    bc = blk %  Wb

    r0 = h_starts[br]  
    c0 = w_starts[bc]  
    hlen = h_sizes[br] 
    wlen = w_sizes[bc] 

    # grid within tile
    max_h = bh + 1
    max_w = bw + 1
    lr = torch.arange(max_h, device=device)  
    lc = torch.arange(max_w, device=device)  
    lrr, lcc = torch.meshgrid(lr, lc, indexing="ij")
    lrr = lrr.reshape(-1)  
    lcc = lcc.reshape(-1)  
    P = lrr.numel()

    # global coordinate of tile grid
    gr = r0[:, None] + lrr[None, :]
    gc = c0[:, None] + lcc[None, :]
    torch.set_printoptions(profile="full")

    # valid mask
    valid = (lrr[None, :] < hlen[:, None]) & (lcc[None, :] < wlen[:, None])
    valid = valid & (gr >= 0) & (gr < H) & (gc >= 0) & (gc < W)

    if exclude_edge:
        valid = valid & (gr > 0) & (gr < H - 1) & (gc > 0) & (gc < W - 1)

    idx = (gr * W + gc).clamp(0, H * W - 1).long()  # (n_blk, P)
    v = valid  # (n_blk, P)
    
    q_idx = idx  
    k_idx = idx  
    
    # (query dimension = P, key dimension = P)
    # attn_score_mean (B,L,L)
    A_blk = attn_score_mean[:, q_idx[:, :, None], k_idx[:, None, :]]  # (B, n_blk, P, P)
    
    A_blk = A_blk.masked_fill(~v[None, :, None, :], 0.0)  
    
    # score per  key (B, n_blk, P)
    scores = A_blk.sum(dim=3)
    
    # invalid key handling
    scores = scores.masked_fill(~v[None, :, :], float("-inf"))
    
    _, argmax_p = scores.max(dim=-1)  # (B, n_blk)
    rep_idx = idx.unsqueeze(0).expand(B, -1, -1).gather(dim=-1, index=argmax_p.unsqueeze(-1)).squeeze(-1)  # (B, n_blk)

    return rep_idx  # (B, Hb*Wb)

def pick_tile_representatives_video(attn_score_mean: torch.Tensor, T: int, H: int, W: int, bh: int, bw: int, exclude_edge: bool=True):
    device = attn_score_mean.device
    N = H * W

    B, T2, N2 = attn_score_mean.shape

    # spatial tiling with remainder distribution
    h_sizes, h_starts, Hb = make_tiling_1d(H, bh, device=device)
    w_sizes, w_starts, Wb = make_tiling_1d(W, bw, device=device)
    n_blk = Hb * Wb

    blk = torch.arange(n_blk, device=device)
    br = blk // Wb
    bc = blk %  Wb

    r0 = h_starts[br]     # (n_blk,)
    c0 = w_starts[bc]
    hlen = h_sizes[br]
    wlen = w_sizes[bc]

    # local grid up to (base+1) because remainder can add +1
    max_h = bh + 1
    max_w = bw + 1
    lr = torch.arange(max_h, device=device)
    lc = torch.arange(max_w, device=device)
    lrr, lcc = torch.meshgrid(lr, lc, indexing="ij")
    lrr = lrr.reshape(-1)  # (P,)
    lcc = lcc.reshape(-1)
    P = lrr.numel()

    # spatial coords per tile: (n_blk, P)
    gr = r0[:, None] + lrr[None, :]
    gc = c0[:, None] + lcc[None, :]

    valid = (lrr[None, :] < hlen[:, None]) & (lcc[None, :] < wlen[:, None])
    valid = valid & (gr >= 0) & (gr < H) & (gc >= 0) & (gc < W)

    if exclude_edge:
        valid = valid & (gr > 0) & (gr < H - 1) & (gc > 0) & (gc < W - 1)

    spatial_idx = (gr * W + gc).clamp(0, N - 1).long()    # (n_blk, P)

    # expand to frames: global_idx = t*N + spatial_idx
    t_ids = torch.arange(T, device=device).view(1, 1, T)  # (1,1,T)
    global_idx = spatial_idx[:, :, None] + t_ids * N      # (n_blk, P, T)
    global_idx_flat = global_idx.reshape(n_blk, P * T).long()            # (n_blk,PT)
    
    # expand spatial valid along temporal axis: (n_blk, P, T) -> (n_blk, PT)
    valid_flat = valid[:, :, None].expand(n_blk, P, T).reshape(n_blk, P * T)  # (n_blk,PT)
    
    # per tile score (B, n_blk, PT, PT)
    A_blk = attn_score_mean[:, global_idx_flat[:, :, None], global_idx_flat[:, None, :]]
    key_mask = valid_flat[None, :, None, :].to(A_blk.dtype)             # (1,n_blk,1,PT)
    A_blk = A_blk * key_mask
    
    # score per query & find max
    scores_q = A_blk.sum(dim=-1)
    scores_q = scores_q.masked_fill(~valid_flat[None, :, :], float("-inf"))
    argmax_pt = scores_q.argmax(dim=-1)  # (B, n_blk)
    
    rep_idx = global_idx_flat.unsqueeze(0).expand(B, -1, -1).gather(
        dim=-1, index=argmax_pt.unsqueeze(-1)
    ).squeeze(-1)  # (B, n_blk)

    return rep_idx

def build_correlated_indices_image(
    attn_score_mean: torch.Tensor,      # (B, N, N)  query x key
    center_idx: torch.Tensor,           # (B, K)
    H: int, W: int,
    bh: int, bw: int,
    threshold: float,
    radius: int,
):
    """
    returns: correlated tokens (B, K, N) where invalid/unqualified keys are replaced by center idx
    """
    B, Nq, Nk = attn_score_mean.shape
    assert Nq == Nk == H * W

    B2, K = center_idx.shape
    assert B2 == B

    device = attn_score_mean.device
    R = radius
    dr, dc = torch.meshgrid(
        torch.arange(-R, R+1, device=device),
        torch.arange(-R, R+1, device=device),
        indexing="ij",
    )
    dr = dr.reshape(1, 1, -1)  # (1,1,M)
    dc = dc.reshape(1, 1, -1)
    M = dr.size(-1)
    
    cr = (center_idx // W)  # (B,K)
    cc = (center_idx %  W)
    
    wr = cr.unsqueeze(-1) + dr  # (B,K,M)
    wc = cc.unsqueeze(-1) + dc  # (B,K,M)
    
    inside = (wr >= 0) & (wr < H) & (wc >= 0) & (wc < W)  # (B,K,M)
    
    wr_c = wr.clamp(0, H-1)
    wc_c = wc.clamp(0, W-1)
    all_keys = (wr_c * W + wc_c).long()  # (B,K,M)
    
    batch = torch.arange(B, device=device).view(B, 1, 1)
    q = center_idx.unsqueeze(-1)  # (B,K,1)
    scores = attn_score_mean[batch, q, all_keys]  # (B,K,M)
    # find tokens whose score exceeds threshold
    valid = inside & (scores >= threshold)        # (B,K,M)


    # final correlated indices: keep key if valid else center
    center_expand = center_idx.unsqueeze(-1)  # (B,K,1)
    correlated_idx = torch.where(valid, all_keys, center_expand.expand_as(all_keys))  # (B,K,M)

    return correlated_idx  # (B,K,N)


def build_correlated_indices_video_temp_bound(
    attn_score_mean: torch.Tensor,    # (B, NT, NT), NT=T*H*W
    center_idx_global: torch.Tensor,  # (B, K), global idx in [0, NT)
    T: int, H: int, W: int,
    bh: int, bw: int,
    threshold: float,
    radius: int,
    t_radius: int,
):
    B, NTq, NTk = attn_score_mean.shape
    N = H * W
    assert NTq == NTk == T * N
    B2, K = center_idx_global.shape
    assert B2 == B

    device = attn_score_mean.device
    R = radius
    dr, dc = torch.meshgrid(
        torch.arange(-R, R+1, device=device),
        torch.arange(-R, R+1, device=device),
        indexing="ij",
    )
    dr = dr.reshape(1, 1, -1)  # (1,1,M)
    dc = dc.reshape(1, 1, -1)
    M = dr.size(-1)
    
    #  global_idx = center_t * (H*W) + center_r * W + center_c
    # center idx tile
    center_s = (center_idx_global % N)  # (B,K)
    center_r = (center_s // W)
    center_c = (center_s %  W)
    center_t = (center_idx_global // N)  # frame idx (B,K)
    
    wr = center_r.unsqueeze(-1) + dr  # (B,K,M)
    wc = center_c.unsqueeze(-1) + dc  # (B,K,M)
    inside = (wr >= 0) & (wr < H) & (wc >= 0) & (wc < W)  # (B,K,M)
    
    # window key indices in the SAME frame as center - seems redundant?
    wr_c = wr.clamp(0, H-1)
    wc_c = wc.clamp(0, W-1)
    key_s = (wr_c * W + wc_c).long()             # (B,K,M)
    # temporal window around center frame: [t-Rt, ..., t+Rt]
    Rt = t_radius
    dt = torch.arange(-Rt, Rt + 1, device=device).view(1, 1, 1, -1)   # (1,1,1,Tw)
    Tw = dt.size(-1)

    wt = center_t.unsqueeze(-1).unsqueeze(-1) + dt   # (B,K,1,Tw)
    t_inside = (wt >= 0) & (wt < T)                  # (B,K,1,Tw)

    wt_c = wt.clamp(0, T - 1)                        # safe gather index
    all_keys = key_s.unsqueeze(-1) + wt_c * N        # (B,K,M,Tw)
    all_keys = all_keys.reshape(B, K, M * Tw)        # (B,K,M*Tw)

    # checkc both temporal bound and spatial tile boundary
    inside = (
                inside.unsqueeze(-1).expand(B, K, M, Tw) &
                    t_inside.expand(B, K, M, Tw)
                    ).reshape(B, K, M * Tw)    
    
    batch = torch.arange(B, device=device).view(B, 1, 1)
    q = center_idx_global.unsqueeze(-1)  # (B,K,1)
    scores = attn_score_mean[batch, q, all_keys]  # (B,K,M*T) or (B,K,M*Tw)
    valid = inside & (scores >= threshold)        # (B,K,M*T) or (B,K,M*Tw)

    center_expand = center_idx_global.unsqueeze(-1)  # (B,K,1)
    correlated_idx = torch.where(valid, all_keys, center_expand.expand_as(all_keys))  # (B,K,M*Tw)
    return correlated_idx  # (B,K,M*Tw)


def attention_with_both_img_score(q: Tensor, k: Tensor, v: Tensor, pe, grid=None) -> Tensor:
    # grid: latent token grid (T, H, W) of the image/video tokens (set in MMDiTModel.prepare_block_inputs)
    if grid is None:
        raise ValueError("SeDA needs the latent token grid (T, H, W); "
                         "it is set by MMDiTModel.prepare_block_inputs")
    if isinstance(pe, torch.Tensor):
        q, k = apply_rope(q, k, pe)
    else:
        cos, sin = pe
        q, k = LigerRopeFunction.apply(q, k, cos, sin)
        # to compare with the original implementation
        # k = reverse_rearrange_tensor(k)
    # (B, H, L, D) @ (B, H, D, L) → (B, H, L, L)
    batch_size, num_heads, seq_len, head_dim = q.shape
    scale = head_dim ** -0.5
    txt_len = 512

    img_seq_len = seq_len-txt_len # txt token length=512
    T, H, W = grid
    if T * H * W != img_seq_len:
        raise ValueError(f"token grid {grid} does not match {img_seq_len} image tokens")

    # Calculate pre-softmax attention score separately
    q_img = q[:, :, txt_len:, :]
    k_img = k[:, :, txt_len:, :]
    scores = torch.matmul(q_img, k_img.transpose(-2, -1)) * scale  # (B, H, L_img, L_img)
    attn_score_mean = torch.mean(scores, dim=-3)  # (B, L_img, L_img)
    del scores

    B = batch_size
    S = img_seq_len
    
    is_video = T > 1
    if not is_video:
        # -------- Image (H x W token grid) --------
        bh, bw = 4, 4
        threshold = 5.0
        radius=2
    
        important_indices_seman = pick_tile_representatives_image(attn_score_mean, H, W, bh, bw)  # anchor tokens
    
        important_indices_corr = build_correlated_indices_image( # correlated tokens
            attn_score_mean=attn_score_mean,
            center_idx=important_indices_seman,
            H=H, W=W,
            bh=bh, bw=bw,
            threshold=threshold,
            radius=radius,
        )  # (B, K, N)
    
    else:
        # -------- Video (T x H x W token grid) --------
        bh, bw = 4, 4
        threshold = 5.0
        radius=2
        t_radius=1
    
        important_indices_seman = pick_tile_representatives_video(attn_score_mean, T, H, W, bh, bw)  # (B, T, K)
    
        important_indices_corr = build_correlated_indices_video_temp_bound(
            attn_score_mean=attn_score_mean,
            center_idx_global=important_indices_seman,
            T=T, H=H, W=W,
            bh=bh, bw=bw,
            threshold=threshold,
            radius=radius,
            t_radius=t_radius,
        )  # (B, T*K, NT)

    q = rearrange(q, "B H L D -> B L H D")
    k = rearrange(k, "B H L D -> B L H D")
    v = rearrange(v, "B H L D -> B L H D")
    x = flash_attn_func(q, k, v)
    del q,k,v
    x = rearrange(x, "B L H D -> B L (H D)")
    batch_idx = torch.arange(x.shape[0])[:, None]  # [3, 1]

    important_indices_comp=important_indices_seman
    return x, important_indices_comp+txt_len, important_indices_seman+txt_len, important_indices_corr+txt_len


def liger_rope(pos: Tensor, dim: int, theta: int) -> Tuple:
    assert dim % 2 == 0
    scale = torch.arange(0, dim, 2, dtype=torch.float32, device=pos.device) / dim
    omega = 1.0 / (theta**scale)
    out = torch.einsum("...n,d->...nd", pos, omega)  # (b, seq, dim//2)
    cos = out.cos()
    sin = out.sin()

    return (cos, sin)


def rope(pos: Tensor, dim: int, theta: int) -> Tuple:
    assert dim % 2 == 0
    scale = torch.arange(0, dim, 2, dtype=torch.float64, device=pos.device) / dim
    omega = 1.0 / (theta**scale)
    out = torch.einsum("...n,d->...nd", pos, omega)
    out = torch.stack([torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1)
    out = rearrange(out, "b n d (i j) -> b n d i j", i=2, j=2)
    return out.float()


def apply_rope(xq: Tensor, xk: Tensor, freqs_cis: Tensor) -> tuple[Tensor, Tensor]:
    xq_ = xq.float().reshape(*xq.shape[:-1], -1, 1, 2)
    xk_ = xk.float().reshape(*xk.shape[:-1], -1, 1, 2)
    xq_out = freqs_cis[..., 0] * xq_[..., 0] + freqs_cis[..., 1] * xq_[..., 1]
    xk_out = freqs_cis[..., 0] * xk_[..., 0] + freqs_cis[..., 1] * xk_[..., 1]
    return xq_out.reshape(*xq.shape).type_as(xq), xk_out.reshape(*xk.shape).type_as(xk)


def rearrange_tensor(tensor):
    """
    Rearranges the last dimension (D) of the input tensor based on the specified mapping:
    2d -> d, 2d+1 -> D/2 + d.

    Args:
        tensor (torch.Tensor): Input tensor of shape [B, H, L, D], where D is even.

    Returns:
        torch.Tensor: Tensor with rearranged last dimension, same shape as input.
    """
    B, H, L, D = tensor.shape
    if D % 2 != 0:
        raise ValueError("The last dimension D must be even.")

    half_D = D // 2
    indices = torch.empty(D, dtype=torch.long, device=tensor.device)

    # Fill the indices based on the mapping rule
    indices[:half_D] = torch.arange(0, D, 2, device=tensor.device)
    indices[half_D:] = torch.arange(1, D, 2, device=tensor.device)

    # Rearrange the tensor based on the computed indices
    return tensor.index_select(dim=-1, index=indices)


def reverse_rearrange_tensor(tensor):
    """
    Restores the original order of the last dimension (D) of the input tensor based on the reverse mapping:
    d -> 2d, D/2 + d -> 2d + 1.

    Args:
        tensor (torch.Tensor): Input tensor of shape [B, H, L, D], where D is even.

    Returns:
        torch.Tensor: Tensor with restored original last dimension order, same shape as input.
    """
    B, H, L, D = tensor.shape
    if D % 2 != 0:
        raise ValueError("The last dimension D must be even.")

    half_D = D // 2
    reverse_indices = torch.empty(D, dtype=torch.long, device=tensor.device)

    # Fill the reverse indices to restore the original order
    reverse_indices[::2] = torch.arange(half_D, device=tensor.device)
    reverse_indices[1::2] = torch.arange(half_D, D, device=tensor.device)

    # Rearrange the tensor based on the reverse indices
    return tensor.index_select(dim=-1, index=reverse_indices)
