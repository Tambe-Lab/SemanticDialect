## Installation
### 1. Create Conda Environment
```bash
conda create --prefix /path/to/env python=3.10
conda activate /path/to/env
```

### 2. Install PyTorch
```bash
pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
```
> **Note:** The module versions listed are those used in the paper experiments. You may substitute compatible versions for your CUDA version where necessary.

### 3. Install Requirements
```bash
pip install -r requirements.txt
```

> **Troubleshooting:** If you encounter permission or cross-device link errors, specify custom cache and temp directories:
> ```bash
> mkdir -p /path/to/env/tmp /path/to/env/pip-cache
> TMPDIR=/path/to/env/tmp pip install -r requirements.txt --cache-dir /path/to/env/pip-cache
> ```

### 4. Run Inference

**With a separately downloaded checkpoint** (following [Open-Sora 1.0](https://github.com/hpcaitech/Open-Sora/tree/opensora/v1.0)):
```bash
torchrun --standalone --nproc_per_node 1 scripts/inference.py configs/opensora/inference/16x512x512.py \
    --ckpt-path ckpt/OpenSora-v1-HQ-16x512x512.pth
```

**Without a pre-downloaded checkpoint** (auto-download):
```bash
torchrun --standalone --nproc_per_node 1 scripts/inference.py configs/opensora/inference/16x512x512.py
```

### Configuration

The following options can be set in `configs/opensora/inference/16x512x512.py`:

| Option | Description |
|--------|-------------|
| `full_precision=True` | FP16 baseline |
| `profile_triton_full` | Quantization emulation with Triton kernels (default: True); set False to use the PyTorch reference implementation (slower) |
| `blocksize=[1, <BLOCK_SIZE>]` | Control quantization block size |
| `use_decomposition` | Activation decomposition (default: True) |
| `use_seda` | SeDA (default: True); FB4 only when both are False |
| `seda_timestep_start` | First denoising step at which SeDA is applied (default: 20; 40 for block size 16) |
| `seda_timestep_period` | Update interval of anchor/correlated tokens in steps (default: 10; 5 for block size 16) |
| `seda_timestep_periodic_end` | Step from which anchor/correlated tokens are updated every step (default: 90) |
| `prompt_path` | Path to prompt file |
| `save_dir` | Output video directory |
| `num_sample` | Number of videos generated per prompt |

### Implementation Note
SemanticDialect framework is mainly implemented in opensora/quant & models/stdit/stdit.py & models/layers/blocks.py
The remaining codebase closely follows the original Open-Sora 1.0 repository.
