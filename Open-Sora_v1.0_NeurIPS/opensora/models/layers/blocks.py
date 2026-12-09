# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# PixArt: https://github.com/PixArt-alpha/PixArt-alpha
# Latte:  https://github.com/Vchitect/Latte
# DiT:    https://github.com/facebookresearch/DiT/tree/main
# GLIDE:  https://github.com/openai/glide-text2im
# MAE:    https://github.com/facebookresearch/mae/blob/main/models_mae.py
# --------------------------------------------------------

import math

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
import xformers.ops
from einops import rearrange
from timm.models.vision_transformer import Mlp

from opensora.acceleration.communications import all_to_all, split_forward_gather_backward
from opensora.acceleration.parallel_states import get_sequence_parallel_group

approx_gelu = lambda: nn.GELU(approximate="tanh")


def get_layernorm(hidden_size: torch.Tensor, eps: float, affine: bool, use_kernel: bool):
    if use_kernel:
        try:
            from apex.normalization import FusedLayerNorm

            return FusedLayerNorm(hidden_size, elementwise_affine=affine, eps=eps)
        except ImportError:
            raise RuntimeError("FusedLayerNorm not available. Please install apex.")
    else:
        return nn.LayerNorm(hidden_size, eps, elementwise_affine=affine)


def modulate(norm_func, x, shift, scale):
    # Suppose x is (B, N, D), shift is (B, D), scale is (B, D)
    dtype = x.dtype
    x = norm_func(x.to(torch.float32)).to(dtype)
    x = x * (scale.unsqueeze(1) + 1) + shift.unsqueeze(1)
    x = x.to(dtype)
    return x


def t2i_modulate(x, shift, scale):
    return x * (1 + scale) + shift


# ===============================================
# General-purpose Layers
# ===============================================


class PatchEmbed3D(nn.Module):
    """Video to Patch Embedding.

    Args:
        patch_size (int): Patch token size. Default: (2,4,4).
        in_chans (int): Number of input video channels. Default: 3.
        embed_dim (int): Number of linear projection output channels. Default: 96.
        norm_layer (nn.Module, optional): Normalization layer. Default: None
    """

    def __init__(
        self,
        patch_size=(2, 4, 4),
        in_chans=3,
        embed_dim=96,
        norm_layer=None,
        flatten=True,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.flatten = flatten

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        """Forward function."""
        # padding
        _, _, D, H, W = x.size()
        if W % self.patch_size[2] != 0:
            x = F.pad(x, (0, self.patch_size[2] - W % self.patch_size[2]))
        if H % self.patch_size[1] != 0:
            x = F.pad(x, (0, 0, 0, self.patch_size[1] - H % self.patch_size[1]))
        if D % self.patch_size[0] != 0:
            x = F.pad(x, (0, 0, 0, 0, 0, self.patch_size[0] - D % self.patch_size[0]))

        x = self.proj(x)  # (B C T H W)
        if self.norm is not None:
            D, Wh, Ww = x.size(2), x.size(3), x.size(4)
            x = x.flatten(2).transpose(1, 2)
            x = self.norm(x)
            x = x.transpose(1, 2).view(-1, self.embed_dim, D, Wh, Ww)
        if self.flatten:
            x = x.flatten(2).transpose(1, 2)  # BCTHW -> BNC
        return x

class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        norm_layer: nn.Module = nn.LayerNorm,
        enable_flashattn: bool = False,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim should be divisible by num_heads"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.enable_flashattn = enable_flashattn

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        H=W=32
        all_tokens = torch.arange(H*W).view(1, -1)  # (1,S)
        neighbor_lut = self.get_7x7_neighbors_oob_to_center(all_tokens, H=H, W=W, radius=2)[0]  # (S,25)
        self.register_buffer("neighbor_lut_r2", neighbor_lut, persistent=False)


    def get_7x7_neighbors_oob_to_center(self, important_idx: torch.Tensor, H: int = 32, W: int = 32, radius: int = 3):
        """
        important_idx: (B, K), indices in [0, H*W-1] (row-major)
        returns: (B, K, 49)
        Rule: out-of-bound neighbors are replaced with the center important token index.
        """
        B, K = important_idx.shape
        device = important_idx.device
    
        r0 = important_idx // W  # (B,K)
        c0 = important_idx % W   # (B,K)
    
        offs = torch.arange(-radius, radius + 1, device=device)  # (7,)
        dr, dc = torch.meshgrid(offs, offs, indexing="ij")       # (7,7)
        dr = dr.reshape(1, 1, -1)  # (1,1,49)
        dc = dc.reshape(1, 1, -1)  # (1,1,49)
    
        rr = r0.unsqueeze(-1) + dr  # (B,K,49)
        cc = c0.unsqueeze(-1) + dc  # (B,K,49)
    
        # out-of-bound mask
        oob = (rr < 0) | (rr >= H) | (cc < 0) | (cc >= W)
    
        # compute indices (temporary clamp to avoid invalid mult); will overwrite oob later
        rr_clamped = rr.clamp(0, H - 1)
        cc_clamped = cc.clamp(0, W - 1)
        neighbor_idx = rr_clamped * W + cc_clamped  # (B,K,49)
    
        # replace oob positions with center token index
        neighbor_idx = torch.where(oob, important_idx.unsqueeze(-1), neighbor_idx)
    
        return neighbor_idx

    def forward(self, x: torch.Tensor, with_score=False, with_batch=False, org_batch_size=1, timestep=0, important_indices_seman=None, important_indices_corr=None, frame_cnt=16, spatial_token_cnt=1024,B_cfg=2, seda_timestep_start=20, seda_timestep_period=10, seda_timestep_periodic_end=90) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x)
        qkv_shape = (B, N, 3, self.num_heads, self.head_dim)
        if self.enable_flashattn:
            qkv_permute_shape = (2, 0, 1, 3, 4)
        else:
            qkv_permute_shape = (2, 0, 3, 1, 4)
        qkv = qkv.view(qkv_shape).permute(qkv_permute_shape)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        if self.enable_flashattn:
            from flash_attn import flash_attn_func

            x = flash_attn_func(
                q,
                k,
                v,
                dropout_p=self.attn_drop.p if self.training else 0.0,
                softmax_scale=self.scale,
            )
        else: # Naively we take this path but we can parallelize flash_attn & score calculation as in our Open-Sora 2.0 implementation
            dtype = q.dtype
            q = q * self.scale
            attn1 = q @ k.transpose(-2, -1)  # translate attn to float32
            attn = attn1.to(torch.float32)
            attn2 = attn.softmax(dim=-1)
            attn2 = attn2.to(dtype)  # cast back attn to original dtype
            attn = self.attn_drop(attn2)
            x = attn @ v
        #==================== SemanticDialect ====================
        if with_batch:
            attn1_raw = attn1
            attn1 = torch.relu(attn1)
            #-------batch axis selection
            attn_score_mean = attn1.mean(dim=(-1, -2, -3))          # (B*S, )
            attn_score_mean = attn_score_mean.view(org_batch_size, -1)  #(B,S)              
            #=================Prune Frames==================
            # Semantic analysis time interval definition (2/3): for temporal dimension
            if important_indices_corr is not None and important_indices_seman is not None and (timestep>=seda_timestep_start) and (timestep%seda_timestep_period==0 or timestep>=seda_timestep_periodic_end):
                th = 3
                device = important_indices_seman.device

                Bt, Ptot = important_indices_seman.shape          # (Bt, d_t*num_imp)
                L = important_indices_corr.shape[-1]              # correlated length
                d_t = frame_cnt                                   # 16
                d_s = spatial_token_cnt                           # 1024
                num_imp = Ptot // d_t
                assert Ptot == d_t * num_imp

                imp = important_indices_seman.long()              # (Bt, d_t*num_imp), global idx [0..d_t*d_s)
                corr = important_indices_corr.long()              # (Bt, d_t*num_imp, L), global idx
                # ---- reshape to (Bt, d_t, num_imp) ----
                imp_tp = imp.view(Bt, d_t, num_imp)               # (Bt,16,num_imp)
                corr_tp = corr.view(Bt, d_t, num_imp, L)          # (Bt,16,num_imp,L)
                # same-spatial index per candidate (Bt,16,num_imp)
                s_q_tp = (imp_tp % d_s).clamp(0, d_s - 1)
                # b_temp index into attn_mean: (Bt,16,num_imp) in [0..Bt*d_s)
                b_temp_tp = (torch.arange(Bt, device=device)[:, None, None] * d_s + s_q_tp).long()
                # temporal attn mean over heads
                attn_mean = attn1_raw.mean(dim=1)
                attn_mean_post = attn2.mean(dim=1)
                attn_qmean = attn_mean.mean(dim=-1)  # (Bt*d_s, d_t)  sum over keys (temporal)
                # b_temp_tp: (Bt, d_t, num_imp)  (각 candidate의 (batch*spatial) index)
                t_idx = torch.arange(d_t, device=device).view(1, d_t, 1).expand(Bt, d_t, num_imp)  # (Bt,d_t,num_imp)
                score_tp = attn_qmean[b_temp_tp, t_idx]  # (Bt,d_t,num_imp)
                best_t = score_tp.argmax(dim=1)          # (Bt,num_imp)
                # ---- pick final important token (Bt,num_imp) ----
                g_t = best_t.unsqueeze(1)                          # (Bt,1,num_imp)
                imp_best = imp_tp.gather(dim=1, index=g_t).squeeze(1)         # (Bt,num_imp)
                # ---- pick correlated candidates of that best frame (Bt,num_imp,L) ----
                corr_all = corr_tp.permute(0, 2, 1, 3).contiguous()   # (Bt, num_imp, d_t, L)
                # ---- temporal prune using best_t as query frame ----
                b_temp_best = (torch.arange(Bt, device=device)[:, None] * d_s + (imp_best % d_s)).long()  # (Bt,num_imp)
                temp_scores_best = attn_mean[b_temp_best, best_t]                                         # (Bt,num_imp,16)

                keep = (temp_scores_best >= th)                    # (Bt,num_imp,16)
                keep.scatter_(dim=-1, index=best_t.unsqueeze(-1), value=True)  # best frame always kept
                keep_exp = keep.unsqueeze(-1)  # (Bt, num_imp, d_t, 1) -> broadcast to L
                imp_exp  = imp_best[:, :, None, None].expand_as(corr_all)
                
                corr_pruned_all = torch.where(keep_exp, corr_all, imp_exp)          # (Bt, num_imp, d_t, L)
                corr_pruned = corr_pruned_all.reshape(Bt, num_imp, d_t * L)         # (Bt, num_imp, L*16)

                important_indices_seman = imp_best
                important_indices_corr  = corr_pruned

            #==========================================
            H = W = 32
            #1x2 tile for only conditional branch
            bh = 1
            bw = 2

            rm2d = attn_score_mean.view(org_batch_size, H, W)  # (B0, H, W)
            even = torch.arange(0, org_batch_size, 2, device=attn_score_mean.device)
            rm2d_e = rm2d.index_select(0, even)                # (Be,H,W)

            blocks = rm2d_e.view(rm2d_e.size(0), H // bh, bh, W // bw, bw)
            blocks = blocks.permute(0, 1, 3, 2, 4).contiguous()  # (B0, Hb, Wb, bh, bw)
            blocks_flat = blocks.view(rm2d_e.size(0), (H // bh) * (W // bw), bh * bw)  # (B0, K, bh*bw)

            block_max, block_argmax_local = blocks_flat.max(dim=-1)  # (B0, K), local idx in [0, bh*bw)

            K = (H // bh) * (W // bw)
            block_id = torch.arange(K, device=attn_score_mean.device).view(1, -1).expand(rm2d_e.size(0), -1)
            n_blk_w = W // bw
            br = block_id // n_blk_w
            bc = block_id %  n_blk_w

            lr = block_argmax_local // bw
            lc = block_argmax_local %  bw
            global_r = br * bh + lr
            global_c = bc * bw + lc

            important_batches_comp = global_r * W + global_c  # (org_batch_size//2, K)

        elif with_score:
            batch_size, head_num, seq_len, _ = attn1.shape
            attn_score_mean_raw = torch.mean(attn1, dim=[-3])#B,L,L
            attn1 = torch.abs(attn1)
            attn_score_mean = torch.mean(attn1, dim=[-3])#B,L,L

            # attn_score_mean: (B, S, S), S=H*W
            B, S, _ = attn_score_mean.shape
            H = W = 32
            bh = 1
            bw = 4
            tileh = 4
            tilew = 4
            
            assert (H % bh == 0) and (W % bw == 0)
            assert (tileh % bh == 0) and (tilew % bw == 0)
            assert S == H * W
            
            attn=attn_score_mean
            Be = attn.shape[0]
            
            # ---- strip( bh x bw ) block indexing ----
            n_blk_h = H // bh
            n_blk_w = W // bw
            n_blk = n_blk_h * n_blk_w
            
            block_id = torch.arange(n_blk, device=attn.device).view(1, -1).expand(Be, -1)
            br = block_id // n_blk_w                 # (Be, n_blk) block-row
            bc = block_id %  n_blk_w                 # (Be, n_blk) block-col
            
            pos = torch.arange(bh * bw, device=attn.device)
            lr_all = (pos // bw).view(1, 1, -1)      # (1,1,bh*bw)
            lc_all = (pos %  bw).view(1, 1, -1)
            
            global_r_all = br.unsqueeze(-1) * bh + lr_all
            global_c_all = bc.unsqueeze(-1) * bw + lc_all
            
            ratio_h = tileh // bh
            ratio_w = tilew // bw
            
            tile_br = br // ratio_h                  # (Be,n_blk) tile row in block-grid
            tile_bc = bc // ratio_w                  # (Be,n_blk) tile col in block-grid
            
            r0 = (tile_br * tileh).unsqueeze(-1)     # (Be,n_blk,1)
            c0 = (tile_bc * tilew).unsqueeze(-1)
            
            rr = torch.arange(tileh, device=attn.device).view(1, 1, tileh, 1)
            cc = torch.arange(tilew, device=attn.device).view(1, 1, 1, tilew)
            
            tile_r_idx = (r0.unsqueeze(-1) + rr).expand(Be, n_blk, tileh, tilew)
            tile_c_idx = (c0.unsqueeze(-1) + cc).expand(Be, n_blk, tileh, tilew)
            tile_token_idx = (tile_r_idx * W + tile_c_idx).reshape(Be, n_blk, tileh * tilew)  # (Be,n_blk,tileh*tilew)
            
            q_global_idx = (global_r_all * W + global_c_all).long()   # (Be,n_blk,bh*bw)
            batch = torch.arange(Be, device=attn.device)[:, None, None, None]
            
            #-----outgoing----
            score = attn[batch, q_global_idx[:, :, :, None], tile_token_idx[:, :, None, :]].sum(dim=-1)  # (Be,n_blk,bh*bw)
            best_local = score.argmax(dim=-1)         # (Be,n_blk) in [0..bh*bw-1]
            
            lr = best_local // bw
            lc = best_local %  bw
            
            global_r = br * bh + lr
            global_c = bc * bw + lc
            block_rep_token_idx = (global_r * W + global_c).long()    # (Be,n_blk)
            important_indices_comp = block_rep_token_idx

            important_indices_seman = important_indices_comp
            important_indices_corr = important_indices_comp
            #======================== SEMAN ======================
            # Semantic analysis time interval definition (3/3): for spatial dimension
            if timestep >=seda_timestep_start and (timestep%seda_timestep_period==0 or timestep>=seda_timestep_periodic_end):
                dev = attn_score_mean.device
                if (not hasattr(self, "_neighbor_lut_r2_dev")) or (self._neighbor_lut_r2_dev.device != dev):
                    self._neighbor_lut_r2_dev = self.neighbor_lut_r2.to(dev)
                lut = self._neighbor_lut_r2_dev  # (S, 25)

                B, S, _ = attn_score_mean.shape
                H=W=32
                bh=4
                bw=4
                threshold=8
                radius=2
                block_id = torch.arange((H // bh) * (W // bw), device=attn_score_mean.device).view(1, -1).expand(B, -1)  # (B, 16)
                n_blk_w = W // bw  # 4
                br = block_id // n_blk_w
                bc = block_id % n_blk_w
                pos = torch.arange(bh * bw, device=attn_score_mean.device)
                lr_all = (pos // bw).view(1, 1, -1)  # (1,1,64)
                lc_all = (pos %  bw).view(1, 1, -1)  # (1,1,64)

                global_r_all = (br.unsqueeze(-1) * bh + lr_all)  # (B,n_blk,64)
                global_c_all = (bc.unsqueeze(-1) * bw + lc_all)  # (B,n_blk,64)

                valid = (global_r_all > 0) & (global_r_all < H - 1 ) & (global_c_all > 0) & (global_c_all < W - 1)


                tile_token_idx = (global_r_all * W + global_c_all).long()          
                q_idx = tile_token_idx                                             

                batch = torch.arange(B, device=attn_score_mean.device)[:, None, None, None]  # (B,1,1,1)

                # vals: (B,n_blk,16,16) = s_{q -> b}  (q in tile, b in tile)
                # score_q: (B,n_blk,16) = sum_b ReLU(s_{q->b})
                vals = attn_score_mean_raw[batch, q_idx[:, :, :, None], tile_token_idx[:, :, None, :]]
                score_q = vals.sum(dim=-1)

                score_q = score_q.masked_fill(~valid, float("-inf"))

                block_argmax_local = score_q.argmax(dim=-1)   # (B,n_blk) in [0..15]

                lr = block_argmax_local // bw
                lc = block_argmax_local % bw

                global_r = br * bh + lr
                global_c = bc * bw + lc
                block_rep_token_idx = global_r * W + global_c  # (B, 16), indices into seq_len(1024)
                important_indices_seman = block_rep_token_idx
                neighbor_idx = lut[important_indices_seman]

                batch_idx = torch.arange(x.shape[0])[:, None]  # [3, 1]
                important_seman_score = attn_score_mean_raw[batch_idx, important_indices_seman] # (B,K,N)
                neighbor_scores = important_seman_score.gather(dim=-1, index=neighbor_idx)

                low = neighbor_scores < threshold  # (B, K, 49) boolean

                center_idx = important_indices_seman.unsqueeze(-1)  # (B, K, 1) -> broadcast to (B, K, 49)

                important_indices_corr = torch.where(low, center_idx, neighbor_idx)  # (B, K, 49)
        #=========================================================

        x_output_shape = (B, N, C)
        if not self.enable_flashattn:
            x = x.transpose(1, 2)
        x = x.reshape(x_output_shape)
        x = self.proj(x)
        x = self.proj_drop(x)
        if with_batch:
            return x, important_batches_comp, important_indices_seman, important_indices_corr
        elif with_score:
            return x, important_indices_comp, important_indices_seman, important_indices_corr
        else:
            return x


class SeqParallelAttention(Attention):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        norm_layer: nn.Module = nn.LayerNorm,
        enable_flashattn: bool = False,
    ) -> None:
        super().__init__(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            norm_layer=norm_layer,
            enable_flashattn=enable_flashattn,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape  # for sequence parallel here, the N is a local sequence length
        qkv = self.qkv(x)
        qkv_shape = (B, N, 3, self.num_heads, self.head_dim)

        qkv = qkv.view(qkv_shape)

        sp_group = get_sequence_parallel_group()

        # apply all_to_all to gather sequence and split attention heads
        # [B, SUB_N, 3, NUM_HEAD, HEAD_DIM] -> [B, N, 3, NUM_HEAD_PER_DEVICE, HEAD_DIM]
        qkv = all_to_all(qkv, sp_group, scatter_dim=3, gather_dim=1)

        if self.enable_flashattn:
            qkv_permute_shape = (2, 0, 1, 3, 4)  # [3, B, N, NUM_HEAD_PER_DEVICE, HEAD_DIM]
        else:
            qkv_permute_shape = (2, 0, 3, 1, 4)  # [3, B, NUM_HEAD_PER_DEVICE, N, HEAD_DIM]
        qkv = qkv.permute(qkv_permute_shape)

        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        if self.enable_flashattn:
            from flash_attn import flash_attn_func

            x = flash_attn_func(
                q,
                k,
                v,
                dropout_p=self.attn_drop.p if self.training else 0.0,
                softmax_scale=self.scale,
            )
        else:
            dtype = q.dtype
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)  # translate attn to float32
            attn = attn.to(torch.float32)
            attn = attn.softmax(dim=-1)
            attn = attn.to(dtype)  # cast back attn to original dtype
            attn = self.attn_drop(attn)
            x = attn @ v

        if not self.enable_flashattn:
            x = x.transpose(1, 2)

        # apply all to all to gather back attention heads and split sequence
        # [B, N, NUM_HEAD_PER_DEVICE, HEAD_DIM]  -> [B, SUB_N, NUM_HEAD, HEAD_DIM]
        x = all_to_all(x, sp_group, scatter_dim=1, gather_dim=2)

        # reshape outputs back to [B, N, C]
        x_output_shape = (B, N, C)
        x = x.reshape(x_output_shape)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class MultiHeadCrossAttention(nn.Module):
    def __init__(self, d_model, num_heads, attn_drop=0.0, proj_drop=0.0):
        super(MultiHeadCrossAttention, self).__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_linear = nn.Linear(d_model, d_model)
        self.kv_linear = nn.Linear(d_model, d_model * 2)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(d_model, d_model)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, cond, mask=None, with_score=False, per_frame=False):
        # query/value: img tokens; key: condition; mask: if padding tokens
        B, N, C = x.shape
        #print(f"x cond {x.shape}. {cond.shape}")
        #x cond torch.Size([6, 16384, 1152]). torch.Size([1, 58, 1152])
        #torch.Size([1, 98304, 16, 72]) torch.Size([1, 58, 16, 72])

        q = self.q_linear(x).view(1, -1, self.num_heads, self.head_dim)
        kv = self.kv_linear(cond).view(1, -1, 2, self.num_heads, self.head_dim)
        k, v = kv.unbind(2)

        attn_bias = None
        if mask is not None:
            attn_bias = xformers.ops.fmha.BlockDiagonalMask.from_seqlens([N] * B, mask)
        x = xformers.ops.memory_efficient_attention(q, k, v, p=self.attn_drop.p, attn_bias=attn_bias)
        x = x.view(B, -1, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        if with_score:
            return x, important_indices_comp, important_indices_seman, important_seman_score
        else:
            return x


class SeqParallelMultiHeadCrossAttention(MultiHeadCrossAttention):
    def __init__(
        self,
        d_model,
        num_heads,
        attn_drop=0.0,
        proj_drop=0.0,
    ):
        super().__init__(d_model=d_model, num_heads=num_heads, attn_drop=attn_drop, proj_drop=proj_drop)

    def forward(self, x, cond, mask=None):
        # query/value: img tokens; key: condition; mask: if padding tokens
        sp_group = get_sequence_parallel_group()
        sp_size = dist.get_world_size(sp_group)
        B, SUB_N, C = x.shape
        N = SUB_N * sp_size

        # shape:
        # q, k, v: [B, SUB_N, NUM_HEADS, HEAD_DIM]
        q = self.q_linear(x).view(B, -1, self.num_heads, self.head_dim)
        kv = self.kv_linear(cond).view(B, -1, 2, self.num_heads, self.head_dim)
        k, v = kv.unbind(2)

        # apply all_to_all to gather sequence and split attention heads
        q = all_to_all(q, sp_group, scatter_dim=2, gather_dim=1)

        k = split_forward_gather_backward(k, get_sequence_parallel_group(), dim=2, grad_scale="down")
        v = split_forward_gather_backward(v, get_sequence_parallel_group(), dim=2, grad_scale="down")

        q = q.view(1, -1, self.num_heads // sp_size, self.head_dim)
        k = k.view(1, -1, self.num_heads // sp_size, self.head_dim)
        v = v.view(1, -1, self.num_heads // sp_size, self.head_dim)

        # compute attention
        attn_bias = None
        if mask is not None:
            attn_bias = xformers.ops.fmha.BlockDiagonalMask.from_seqlens([N] * B, mask)
        x = xformers.ops.memory_efficient_attention(q, k, v, p=self.attn_drop.p, attn_bias=attn_bias)
        
        # apply all to all to gather back attention heads and scatter sequence
        x = x.view(B, -1, self.num_heads // sp_size, self.head_dim)
        x = all_to_all(x, sp_group, scatter_dim=1, gather_dim=2)

        # apply output projection
        x = x.view(B, -1, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class FinalLayer(nn.Module):
    """
    The final layer of DiT.
    """

    def __init__(self, hidden_size, num_patch, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, num_patch * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=True))

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final, x, shift, scale)
        x = self.linear(x)
        return x


class T2IFinalLayer(nn.Module):
    """
    The final layer of PixArt.
    """

    def __init__(self, hidden_size, num_patch, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, num_patch * out_channels, bias=True)
        self.scale_shift_table = nn.Parameter(torch.randn(2, hidden_size) / hidden_size**0.5)
        self.out_channels = out_channels

    def forward(self, x, t):
        shift, scale = (self.scale_shift_table[None] + t[:, None]).chunk(2, dim=1)
        x = t2i_modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


# ===============================================
# Embedding Layers for Timesteps and Class Labels
# ===============================================


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """

    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half)
        freqs = freqs.to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t, dtype):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        if t_freq.dtype != dtype:
            t_freq = t_freq.to(dtype)
        t_emb = self.mlp(t_freq)
        return t_emb


class LabelEmbedder(nn.Module):
    """
    Embeds class labels into vector representations. Also handles label dropout for classifier-free guidance.
    """

    def __init__(self, num_classes, hidden_size, dropout_prob):
        super().__init__()
        use_cfg_embedding = dropout_prob > 0
        self.embedding_table = nn.Embedding(num_classes + use_cfg_embedding, hidden_size)
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob

    def token_drop(self, labels, force_drop_ids=None):
        """
        Drops labels to enable classifier-free guidance.
        """
        if force_drop_ids is None:
            drop_ids = torch.rand(labels.shape[0]).cuda() < self.dropout_prob
        else:
            drop_ids = force_drop_ids == 1
        labels = torch.where(drop_ids, self.num_classes, labels)
        return labels

    def forward(self, labels, train, force_drop_ids=None):
        use_dropout = self.dropout_prob > 0
        if (train and use_dropout) or (force_drop_ids is not None):
            labels = self.token_drop(labels, force_drop_ids)
        return self.embedding_table(labels)


class SizeEmbedder(TimestepEmbedder):
    """
    Embeds scalar timesteps into vector representations.
    """

    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__(hidden_size=hidden_size, frequency_embedding_size=frequency_embedding_size)
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size
        self.outdim = hidden_size

    def forward(self, s, bs):
        if s.ndim == 1:
            s = s[:, None]
        assert s.ndim == 2
        if s.shape[0] != bs:
            s = s.repeat(bs // s.shape[0], 1)
            assert s.shape[0] == bs
        b, dims = s.shape[0], s.shape[1]
        s = rearrange(s, "b d -> (b d)")
        s_freq = self.timestep_embedding(s, self.frequency_embedding_size).to(self.dtype)
        s_emb = self.mlp(s_freq)
        s_emb = rearrange(s_emb, "(b d) d2 -> b (d d2)", b=b, d=dims, d2=self.outdim)
        return s_emb

    @property
    def dtype(self):
        return next(self.parameters()).dtype


class CaptionEmbedder(nn.Module):
    """
    Embeds class labels into vector representations. Also handles label dropout for classifier-free guidance.
    """

    def __init__(self, in_channels, hidden_size, uncond_prob, act_layer=nn.GELU(approximate="tanh"), token_num=120):
        super().__init__()
        self.y_proj = Mlp(
            in_features=in_channels, hidden_features=hidden_size, out_features=hidden_size, act_layer=act_layer, drop=0
        )
        self.register_buffer("y_embedding", nn.Parameter(torch.randn(token_num, in_channels) / in_channels**0.5))
        self.uncond_prob = uncond_prob

    def token_drop(self, caption, force_drop_ids=None):
        """
        Drops labels to enable classifier-free guidance.
        """
        if force_drop_ids is None:
            drop_ids = torch.rand(caption.shape[0]).cuda() < self.uncond_prob
        else:
            drop_ids = force_drop_ids == 1
        caption = torch.where(drop_ids[:, None, None, None], self.y_embedding, caption)
        return caption

    def forward(self, caption, train, force_drop_ids=None):
        if train:
            assert caption.shape[2:] == self.y_embedding.shape
        use_dropout = self.uncond_prob > 0
        if (train and use_dropout) or (force_drop_ids is not None):
            caption = self.token_drop(caption, force_drop_ids)
        caption = self.y_proj(caption)
        return caption


# ===============================================
# Sine/Cosine Positional Embedding Functions
# ===============================================
# https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py


def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0, scale=1.0, base_size=None):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    if not isinstance(grid_size, tuple):
        grid_size = (grid_size, grid_size)

    grid_h = np.arange(grid_size[0], dtype=np.float32) / scale
    grid_w = np.arange(grid_size[1], dtype=np.float32) / scale
    if base_size is not None:
        grid_h *= base_size / grid_size[0]
        grid_w *= base_size / grid_size[1]
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size[1], grid_size[0]])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1)  # (H*W, D)
    return emb


def get_1d_sincos_pos_embed(embed_dim, length, scale=1.0):
    pos = np.arange(0, length)[..., None] / scale
    return get_1d_sincos_pos_embed_from_grid(embed_dim, pos)


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum("m,d->md", pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out)  # (M, D/2)
    emb_cos = np.cos(out)  # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb
