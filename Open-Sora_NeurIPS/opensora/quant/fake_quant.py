import torch
from torch import nn
from functools import partial

ProfileTritonFull = None
SemanticAnalysisTriton = None

def _ensure_triton_imports():
    global ProfileTritonFull, SemanticAnalysisTriton
    if ProfileTritonFull is None:
        from .profile_triton_full import profile_activation_triton_full as _PTF
        from .profile_triton_full import semantic_analysis_triton as _SAT
        ProfileTritonFull = _PTF
        SemanticAnalysisTriton = _SAT


class W4A4Linear(nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        w_block_size,
        a_block_size,
        w_axes,
        a_axes,
        bias=True,
        act_quant=None,
        proj_num=0,
        profiler=None,
        name=None,
        full_precision=False,
        profile_triton_full=False,
        use_seda=True,
        use_decomposition=True,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.name = name
        self.profiler = profiler
        self.full_precision = full_precision
        self.profile_triton_full = profile_triton_full
        self.semantic_mask = None
        self.use_decomposition_vector = False
        self.semantic_anal = None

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

        if self.full_precision:
            print("ACT full precision")
            return
        if self.profiler is None:
            raise ValueError(
                "Need to turn on the profiler @ opensora/utils/sampling.py"
            )
        # Fake quant acceleration w/ partial triton replacement (not fully optimized CUDA kernel)
        if self.profile_triton_full: 
            _ensure_triton_imports()
            if use_seda and self.name in {"q_proj", "linear1", "linear2"}:
                self.act_quant = partial(
                    ProfileTritonFull, profiler=profiler, scale_bits=5,
                    block_size=w_block_size, axes=w_axes, semantic_aware=True,
                )
                self.semantic_anal = partial(
                    SemanticAnalysisTriton, profiler=profiler, scale_bits=5,
                    block_size=w_block_size, axes=w_axes,
                )
                print(f"SEMAN TRITON LAYER {self.name}")
            elif use_decomposition and self.name in {"txt_mod.lin", "modulation.lin"}:
                self.act_quant = partial(
                    ProfileTritonFull, profiler=profiler, scale_bits=5,
                    block_size=w_block_size, axes=w_axes, decomposition_vector=True,
                )
                self.use_decomposition_vector = True
                print(f"DECOMP TRITON LAYER {self.name}")
            else:
                self.act_quant = partial(
                    ProfileTritonFull, profiler=profiler, scale_bits=5,
                    block_size=w_block_size, axes=w_axes,
                )
                print(f"FB4 TRITON LAYER {self.name}")
        # Base fake quant implementation
        else:
            if use_seda and self.name in {"q_proj", "linear1", "linear2"}:
                self.act_quant = partial(
                    profiler.profile_activation, scale_bits=5, block_size=w_block_size,
                    axes=w_axes, weight=False, proj_num=proj_num, semantic_aware=True,
                )
                self.semantic_anal = partial(
                    profiler.semantic_analysis, scale_bits=5, block_size=w_block_size,
                    axes=w_axes, weight=False, proj_num=proj_num,
                )
                print(f"SEMAN LAYER {self.name}")
            elif use_decomposition and self.name in {"txt_mod.lin", "modulation.lin"}:
                self.act_quant = partial(
                    profiler.profile_activation, scale_bits=5, block_size=w_block_size,
                    axes=w_axes, weight=False, proj_num=proj_num, decomposition_vector=True,
                )
                self.use_decomposition_vector = True
                print(f"DECOMP LAYER {self.name}")
            else:
                self.act_quant = partial(
                    profiler.profile_activation, scale_bits=5, block_size=w_block_size,
                    axes=w_axes, weight=False, proj_num=proj_num,
                )
                print(f"FB4 LAYER {self.name}")

    def to(self, *args, **kwargs):
        super(W4A4Linear, self).to(*args, **kwargs)
        self.weight = self.weight.to(*args, **kwargs)
        if self.bias is not None:
            self.bias = self.bias.to(*args, **kwargs)
        return self

    @torch.no_grad()
    def forward(self, x):
        src_key = (x.data_ptr(), tuple(x.shape))
        x = x.to(torch.float16)
        w = self.weight.to(torch.float16)
        b = self.bias.to(torch.float16) if self.bias is not None else None
        if self.full_precision:
            y = torch.functional.F.linear(x, w, b)
        else:
            if self.profiler is not None:
                if (self.name in {"q_proj", "linear1", "linear2"}
                    and self.semantic_anal is not None
                    and self.profiler.semantic_important_tokens is not None):
                    self.semantic_anal(x)

                if self.name in {"img_attn.q_proj", "txt_attn.q_proj", "q_proj"}:
                    q_x = self.act_quant(x).to(torch.float16)
                    self.profiler.quantized_activation=q_x
                    self.profiler.quantized_activation_key = src_key
                    del x
                    y = torch.functional.F.linear(q_x, w, b)
                    del q_x
                elif self.name in {"img_attn.k_proj", "txt_attn.k_proj","img_attn.v_proj", "txt_attn.v_proj","k_proj", "v_mlp"}:
                    if self.profiler.quantized_activation_key == src_key: # Actually we don't need to check as q->k->v sequence is fixed
                        q_x = self.profiler.quantized_activation
                        y = torch.functional.F.linear(q_x, w, b)
                        del q_x
                    else:
                        raise ValueError(f"wrong Q_X")
                elif self.use_decomposition_vector:
                    q_x1, q_x2 = self.act_quant(x)
                    q_x1 = q_x1.to(torch.float16)
                    q_x2 = q_x2.to(torch.float16)
                    del x
                    y1 = torch.functional.F.linear(q_x1, w, b)
                    y2 = torch.functional.F.linear(q_x2, w, bias=None)
                    y =y1+y2
                    del q_x1,q_x2,y1,y2
                else:
                    q_x = self.act_quant(x).to(torch.float16)
                    del x
                    y = torch.functional.F.linear(q_x, w, b)
                    del q_x
            else:
                q_x = self.act_quant(x).to(torch.float16)
                del x
                y = torch.functional.F.linear(q_x, w, b)
                del q_x
        del w
        y = y.to(torch.bfloat16) # running open-sora 2.0 with bf16 except for linear layers; otherwise it sometimes fails to produce discernible video
        return y

    @staticmethod
    def from_float(
        module, w_block_size, a_block_size, w_axes, a_axes,
        proj_num=0, profiler=None, name=None,
        full_precision=False, profile_triton_full=False,
        use_seda=True, use_decomposition=True,
    ):
        assert isinstance(module, torch.nn.Linear)
        new_module = W4A4Linear(
            module.in_features,
            module.out_features,
            w_block_size=w_block_size,
            a_block_size=a_block_size,
            w_axes=w_axes,
            a_axes=a_axes,
            bias=(module.bias is not None),
            proj_num=proj_num,
            profiler=profiler,
            name=name,
            full_precision=full_precision,
            profile_triton_full=profile_triton_full,
            use_seda=use_seda,
            use_decomposition=use_decomposition,
        )
        if full_precision:
            new_module.weight = module.weight
            print("Full precision")
        elif profiler is not None:
            new_module.weight = profiler.profile_activation(
                module.weight, scale_bits=5, block_size=w_block_size, axes=w_axes,
                weight=True, proj_num=proj_num,
            )
            print("Custom 4-bit weight")
        else:
            raise ValueError(
                "Weight quantization config error"
            )
        if module.bias is not None:
            new_module.bias = module.bias

        del module
        return new_module


@torch.no_grad()
def quantize_llama_like(
    model, blocksize, blockaxes, full_path, full_precision, layer_name,
    profile_triton_full=False, use_seda=True, use_decomposition=True,
):
    from opensora.models.mmdit.layers import SingleStreamBlock, DoubleStreamBlock

    w_block_size = blocksize
    a_block_size = blocksize
    w_axes = blockaxes
    a_axes = blockaxes
    def _replace_recursive(module: nn.Module,
                       w_block_size, a_block_size,
                       w_axes, a_axes, profiler=None, prev_name=None,
                       full_precision=False, layer_name=None,
                       profile_triton_full=False):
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
                    profiler=profiler,
                    name=full_name,
                    full_precision=full_precision,
                    profile_triton_full=profile_triton_full,
                    use_seda=use_seda,
                    use_decomposition=use_decomposition,
                )
                setattr(module, name, new_layer)
            else:
                _replace_recursive(child, w_block_size, a_block_size,
                                   w_axes, a_axes, profiler, full_name,
                                   full_precision, layer_name,
                                   profile_triton_full)

    import gc

    for name, m in model.named_modules():
        if isinstance(m, (SingleStreamBlock, DoubleStreamBlock)):
            _replace_recursive(m, w_block_size, a_block_size,
                           w_axes, a_axes, m.processor.profiler, None,
                           full_precision, layer_name,
                           profile_triton_full)
            gc.collect()
            torch.cuda.empty_cache()
    return model

def quantize_model(
    model, full_precision=False, blocksize=[1,32], blockaxes=[-2,-1],
    full_path=False, layer_name=None,
    profile_triton_full=False, use_seda=True, use_decomposition=True,
    # accept and ignore legacy kwargs from older configs
    **kwargs,
):
    print(f"precision {full_precision} blksize {blocksize} blkaxes {blockaxes} "
          f"profile_triton_full {profile_triton_full} use_seda {use_seda} use_decomposition {use_decomposition}")
    from opensora.models.mmdit.model import MMDiTModel
    if isinstance(model, MMDiTModel):
        return quantize_llama_like(
            model, blocksize, blockaxes, full_path, full_precision, layer_name,
            profile_triton_full, use_seda=use_seda, use_decomposition=use_decomposition,
        )
    else:
        raise ValueError(f"Unsupported model type: {type(model)}")
