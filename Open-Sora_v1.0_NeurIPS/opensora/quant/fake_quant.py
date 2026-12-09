import torch
from torch import nn
from functools import partial
from functools import reduce

ProfileTritonFull = None

def _ensure_triton_imports():
    global ProfileTritonFull
    from .profile_triton_full import make_triton_full_quant as _PTF
    ProfileTritonFull = _PTF


class W4A4Linear(nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        w_block_size,
        a_block_size,
        w_axes,
        a_axes,
        full_precision=False,
        down_proj_size=None,
        down_proj_axes=None,
        bias=True,
        act_quant=None,
        semantic_anal=None,
        proj_num=0,
        profiler=None,
        name=None,
        profile_triton_full = False,
        use_seda=True,
        use_decomposition=True,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.name = name
        self.profiler = profiler
        self.semantic_mask=None
        self.full_precision=full_precision
        self.semantic_aware = use_seda and name in {"mlp.fc1", "mlp.fc2"}
        self.decomposition_matrix = use_decomposition and name == "mlp.fc2"
        self.decomposition_matrix_by_batch = use_decomposition and name == "attn_temp.qkv"

        self.register_buffer(
            "weight",
            torch.randn(
                self.out_features,
                self.in_features,
                dtype=torch.float16,
                requires_grad=False,
            ),
        )
        if bias:
            self.register_buffer(
                "bias",
                torch.zeros(
                    (1, self.out_features), dtype=torch.float16, requires_grad=False
                ),
            )
        else:
            self.register_buffer("bias", None)
        if self.full_precision: # or self.name in {"mlp.fc2"}:
            print("ACT full precision")
            return
        elif self.profiler is not None:
            flags = dict(
                semantic_aware=self.semantic_aware,
                decomposition_matrix=self.decomposition_matrix,
                decomposition_matrix_by_batch=self.decomposition_matrix_by_batch,
            )
            if profile_triton_full:
                _ensure_triton_imports()
                self.act_quant = ProfileTritonFull(
                    profiler, scale_bits=5, block_size=w_block_size, axes=w_axes, **flags,
                )
            else:
                self.act_quant = partial(
                    profiler.profile_activation, scale_bits=5, block_size=w_block_size,axes=w_axes, weight=False,proj_num=proj_num, **flags,
                )
            if self.semantic_aware:
                self.semantic_anal = partial(
                    profiler.semantic_analysis, scale_bits=5, block_size=w_block_size,axes=w_axes, weight=False,proj_num=proj_num
                )
            tag = " & ".join(t for t, on in (("SEMAN", self.semantic_aware), ("DECOMP", self.decomposition_matrix or self.decomposition_matrix_by_batch)) if on)
            print(f"{tag + ' ' if tag else ''}LAYER{' (Triton)' if profile_triton_full else ''} {self.name}")
        else:
            raise ValueError(f"profiler should be turned on")

    def to(self, *args, **kwargs):
        super(W4A4Linear, self).to(*args, **kwargs)
        self.weight = self.weight.to(*args, **kwargs)
        if self.bias is not None:
            self.bias = self.bias.to(*args, **kwargs)
        return self

    @torch.no_grad()
    def forward(self, x):
        x = x.to(torch.float16)
        if self.full_precision:# or self.name in {"mlp.fc2"}:
            y = torch.functional.F.linear(x.to(torch.float16), self.weight.to(torch.float16), self.bias.to(torch.float16))
        else:
            if self.profiler is not None:
                if self.semantic_aware and self.profiler.semantic_important_tokens_mlp is not None:
                    self.profiler.semantic_important_tokens = self.profiler.semantic_important_tokens_mlp
                    self.profiler.semantic_correlated_tokens = self.profiler.semantic_correlated_tokens_mlp

                    self.semantic_anal(x)
                if self.decomposition_matrix and (self.profiler.decomp_token_mlp is not None):
                    B, T, C = x.shape
                    self.profiler.decomp_token = self.profiler.decomp_token_mlp

                    q_x1, q_x2 = self.act_quant(x)
                    q_x1 = q_x1.to(torch.float16)
                    q_x2 = q_x2.to(torch.float16)
                    del x
                    w_fp16 = self.weight.to(torch.float16)
                    y = torch.functional.F.linear(q_x1, w_fp16, self.bias.to(torch.float16))
                    b_idx = torch.arange(B, device=y.device)[:, None]

                    # profiler: shared indices
                    decomp_indices = torch.as_tensor(self.profiler.decomp_token, device=y.device, dtype=torch.long)
                    if q_x2.shape[1] == q_x1.shape[1]:
                        q_x2_sub = q_x2[b_idx, decomp_indices]
                        y2_sub = torch.functional.F.linear(q_x2_sub, w_fp16, bias=None)
                        y[b_idx, decomp_indices] += y2_sub
                        del y2_sub, q_x2_sub
                    else:
                        y2_sub = torch.functional.F.linear(q_x2, w_fp16, bias=None)
                        y[b_idx, decomp_indices] += y2_sub
                        del y2_sub
                    del q_x1, q_x2
                elif self.decomposition_matrix_by_batch and (self.profiler.decomp_batch is not None):
                    # --- batch index selection ---
                    q_x1, q_x2 = self.act_quant(x)
                    q_x1 = q_x1.to(torch.float16)
                    q_x2 = q_x2.to(torch.float16)
                    del x
                    w_fp16 = self.weight.to(torch.float16)
                    y = torch.functional.F.linear(q_x1, w_fp16, self.bias.to(torch.float16))

                    decomp_batch = self.profiler.decomp_batch
                    if q_x2.shape[0] == q_x1.shape[0]:
                        q_x2_sub = q_x2[decomp_batch]
                        y2_sub = torch.functional.F.linear(q_x2_sub, w_fp16, bias=None)
                        y[decomp_batch] += y2_sub
                        del y2_sub, q_x2_sub
                    else:
                        y2_sub = torch.functional.F.linear(q_x2, w_fp16, bias=None)
                        y[decomp_batch] += y2_sub
                        del y2_sub
                    del q_x1, q_x2
                else:
                    q_x = self.act_quant(x).to(torch.float16)
                    del x
                    y = torch.functional.F.linear(q_x, self.weight.to(torch.float16), self.bias.to(torch.float16))
                    del q_x
            else:
                q_x = self.act_quant(x).to(torch.float16)
                del x
                y = torch.functional.F.linear(q_x, self.weight.to(torch.float16), self.bias.to(torch.float16))
                del q_x
        return y

    @staticmethod
    def from_float(
        module, w_block_size, a_block_size, w_axes, a_axes, proj_num=0, profiler=None, name=None, full_precision=False, profile_triton_full=False,
        use_seda=True, use_decomposition=True,
    ):
        assert isinstance(module, torch.nn.Linear)
        new_module = W4A4Linear(
            module.in_features,
            module.out_features,
            w_block_size=w_block_size,
            a_block_size=a_block_size,
            w_axes = w_axes,
            a_axes = a_axes,
            bias=(module.bias is not None),
            proj_num=proj_num,
            profiler=profiler,
            name=name,
            full_precision=full_precision,
            profile_triton_full=profile_triton_full,
            use_seda=use_seda,
            use_decomposition=use_decomposition,
        )
        print(name, module.weight.shape)
        if full_precision:
            new_module.weight = module.weight
            print("Full precision")
        elif profiler is not None:
            new_module.weight = profiler.profile_activation(
                module.weight, scale_bits=5, block_size=w_block_size,axes=w_axes, weight=True,proj_num=proj_num
            )
        else:
            raise ValueError(f"Profiler should be turned on")
        if module.bias is not None:
            new_module.bias = module.bias
        del module
        return new_module


@torch.no_grad()
def quantize_llama_like(
    model, blocksize, blockaxes, full_path, full_precision, layer_name, profile_triton_full=False,
    use_seda=True, use_decomposition=True,
):
    from opensora.models.stdit.stdit import STDiTBlock

    w_block_size=blocksize
    a_block_size=blocksize
    w_axes=blockaxes
    a_axes=blockaxes
    def _replace_recursive(module: nn.Module,
                       w_block_size, a_block_size,
                       w_axes, a_axes, profiler=None, prev_name=None, full_precision=False, layer_name=None, profile_triton_full=False):
        for name, child in list(module.named_children()):
            full_name = f"{prev_name}.{name}" if prev_name else name
            if isinstance(child, nn.Linear):
                new_layer = W4A4Linear.from_float(
                    child,
                    w_block_size=w_block_size,
                    a_block_size=a_block_size,
                    w_axes=w_axes,
                    a_axes=a_axes,
                    proj_num=0,
                    profiler = profiler,
                    name = full_name,
                    full_precision = full_precision,
                    profile_triton_full = profile_triton_full,
                    use_seda = use_seda,
                    use_decomposition = use_decomposition,
                )
                setattr(module, name, new_layer)
            else:
                _replace_recursive(child, w_block_size, a_block_size,
                                   w_axes, a_axes, profiler, full_name, full_precision, layer_name, profile_triton_full)

    for name, m in model.named_modules():
        if isinstance(m, STDiTBlock):
            _replace_recursive(m, w_block_size, a_block_size,
                           w_axes, a_axes, m.profiler, None, full_precision, layer_name, profile_triton_full)
    return model

def quantize_model(
    model, full_precision=False, blocksize=[1,32], blockaxes=[-2,-1], full_path=False, layer_name=None, profile_triton_full=False,
    use_seda=True, use_decomposition=True,
):
    from opensora.models.stdit.stdit import STDiT
    if isinstance(model, STDiT):
        return quantize_llama_like(model, blocksize, blockaxes, full_path, full_precision, layer_name, profile_triton_full=profile_triton_full,
                                   use_seda=use_seda, use_decomposition=use_decomposition)
    else:
        raise ValueError(f"Unsupported model type: {type(model)}")
