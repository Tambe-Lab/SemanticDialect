num_frames = 16
fps = 24 // 3
image_size = (512, 512)

# Define model
model = dict(
    type="STDiT-XL/2",
    space_scale=1.0,
    time_scale=1.0,
    enable_flashattn=False,
    enable_layernorm_kernel=False,
    from_pretrained="hpcai-tech/Open-Sora",
    full_precision=False,
    blocksize=[1,32],
    blockaxes=[-2,-1],
    profile_triton_full=True,
    use_decomposition=True,
    use_seda=True,
    seda_timestep_start=20,
    seda_timestep_period=10,
    seda_timestep_periodic_end=90,
)
vae = dict(
    type="VideoAutoencoderKL",
    from_pretrained="stabilityai/sd-vae-ft-ema",
    micro_batch_size=128,
)
text_encoder = dict(
    type="t5",
    from_pretrained="DeepFloyd",
    # or the path you downloaded T5: from_pretrained:"YOUR_PATH"
    model_max_length=120,
)
scheduler = dict(
    type="iddpm",
    num_sampling_steps=100,
    cfg_scale=4.0,
)
dtype = "fp16"
batch_size=1
seed=43
num_sample=1

# Others
prompt_path = "./assets/texts/merge_all.txt"
save_dir = "./tmp"

