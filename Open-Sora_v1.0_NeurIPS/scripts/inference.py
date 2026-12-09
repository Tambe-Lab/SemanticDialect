import os
import sys
import shutil
import torch
from torch import Tensor, nn
import torch.distributed as dist
from opensora.quant.profile import ActivationProfiler
import colossalai
import torch.distributed as dist
from mmengine.runner import set_random_seed

from opensora.datasets import save_sample
from opensora.registry import MODELS, SCHEDULERS, build_module
from opensora.utils.config_utils import parse_configs
from opensora.utils.misc import to_torch_dtype
from opensora.acceleration.parallel_states import set_sequence_parallel_group
from colossalai.cluster import DistCoordinator
from opensora.models.stdit.stdit import STDiT, STDiTBlock


def load_prompts(prompt_path):
    with open(prompt_path, "r") as f:
        prompts = [line.strip() for line in f.readlines()]
    return prompts


def main():
    # ======================================================
    # 1. cfg and init distributed env
    # ======================================================
    cfg = parse_configs(training=False)
    print(cfg)

    # init distributed
    colossalai.launch_from_torch({})
    coordinator = DistCoordinator()

    enable_sequence_parallelism = False

    # ======================================================
    # 2. runtime variables
    # ======================================================
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = to_torch_dtype(cfg.dtype)
    set_random_seed(seed=cfg.seed)
    prompts = load_prompts(cfg.prompt_path)

    # ======================================================
    # 3. build model & load weights
    # ======================================================
    # 3.1. build model
    input_size = (cfg.num_frames, *cfg.image_size)
    vae = build_module(cfg.vae, MODELS)
    latent_size = vae.get_latent_size(input_size)
    text_encoder = build_module(cfg.text_encoder, MODELS, device=device)  # T5 must be fp32
    model = build_module(
        cfg.model,
        MODELS,
        input_size=latent_size,
        in_channels=vae.out_channels,
        caption_channels=text_encoder.output_dim,
        model_max_length=text_encoder.model_max_length,
        dtype=dtype,
        enable_sequence_parallelism=enable_sequence_parallelism,
    )
    model = model.to(device)
    text_encoder.y_embedder = model.y_embedder  # hack for classifier-free guidance
    #====================== ADDED for SemanticDialect ==================================
    def attach_profilers(root: nn.Module, profilers: dict[str, ActivationProfiler]):
        for name, module in root.named_modules():
            if isinstance(module, (STDiTBlock)):
                profiler = ActivationProfiler()
                profiler.layer_name = name
                module.profiler = profiler
                profilers[name] = profiler
    profilers: dict[str, ActivationProfiler] = {}
    attach_profilers(model, profilers)
    if os.environ.get("ATTACH_PROFILERS", "0") == "1":
        attach_profilers(model, profilers)
    from opensora.quant.fake_quant import quantize_model

    quantized_model = quantize_model(model, model.full_precision, model.blocksize, model.blockaxes, model.full_path, profile_triton_full=getattr(model, 'profile_triton_full', False),
                                     use_seda=getattr(model, 'use_seda', True), use_decomposition=getattr(model, 'use_decomposition', True))

    model = quantized_model
    #=====================================================

    # 3.2. move to device & eval
    vae = vae.to(device, dtype).eval()
    model = model.to(device, dtype).eval()

    # 3.3. build scheduler
    scheduler = build_module(cfg.scheduler, SCHEDULERS)

    # 3.4. support for multi-resolution
    model_args = dict()
    if cfg.multi_resolution:
        image_size = cfg.image_size
        hw = torch.tensor([image_size], device=device, dtype=dtype).repeat(cfg.batch_size, 1)
        ar = torch.tensor([[image_size[0] / image_size[1]]], device=device, dtype=dtype).repeat(cfg.batch_size, 1)
        model_args["data_info"] = dict(ar=ar, hw=hw)

    # ======================================================
    # 4. inference
    # ======================================================
    if dist.is_available() and dist.is_initialized():
        rank = coordinator.rank
        world_size = coordinator.world_size
    else:
        rank = 0
        world_size = 1
    save_dir = cfg.save_dir
    os.makedirs(save_dir, exist_ok=True)
    num_sample = cfg.get("num_sample",1)
    for epoch in range(num_sample):  # generate multiple samples with different seeds
        sample_idx = 0
        set_random_seed(seed=cfg.seed+epoch)
        stride = world_size * cfg.batch_size
        start_idx = rank*cfg.batch_size
        for i in range(start_idx, len(prompts), stride):
            set_random_seed(seed=cfg.seed+epoch)
            print(cfg.seed+epoch)
            batch_end = min(i+cfg.batch_size, len(prompts))
            if i >= len(prompts):
                break
            batch_prompts = prompts[i : batch_end]
            print(batch_prompts)
            raw_latent = scheduler.sample(
                model,
                text_encoder,
                z_size=(vae.out_channels, *latent_size),
                prompts=batch_prompts,
                device=device,
                additional_args=model_args,
            )

            samples = vae.decode(raw_latent.to(dtype))

            #if coordinator.is_master():
            for idx, sample in enumerate(samples):
                #print(f"Prompt: {batch_prompts[idx]}")
                cleaned_prompt = batch_prompts[idx].strip(".")
                save_path = os.path.join(save_dir, f"{cleaned_prompt}-{epoch}")
                #save_path = os.path.join(save_dir, f"{cleaned_prompt[:100]}-{epoch}") when prompt is too long
                save_sample(sample, fps=cfg.fps, save_path=save_path)
                sample_idx += 1



if __name__ == "__main__":
    main()
