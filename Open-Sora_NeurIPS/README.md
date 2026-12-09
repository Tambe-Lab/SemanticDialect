## Installation

### 1. Create Conda Environment
```bash
conda create --prefix /path/to/env python=3.10
conda activate /path/to/env
```

### 2. Install PyTorch
```bash
pip install torch==2.5.1+cu124 torchvision==0.20.1+cu124 --index-url https://download.pytorch.org/whl/cu124
```
> Adjust `cu124` to match your CUDA version (`nvcc --version`).

### 3. Install Requirements
```bash
pip install -r requirements.txt
```

### 4. Install FlashAttention and ColossalAI
```bash
pip install xformers==0.0.27.post2 colossalai==0.5.0
```

For FlashAttention, download the prebuilt wheel directly to avoid cross-device link errors:
```bash
wget https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.5cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
pip install flash_attn-2.8.3+cu12torch2.5cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
```

**Troubleshooting:** If you encounter permission or cross-device link errors, specify custom cache and temp directories:
```bash
mkdir -p /path/to/env/tmp /path/to/env/pip-cache
TMPDIR=/path/to/env/tmp pip install -r requirements.txt --cache-dir /path/to/env/pip-cache
TMPDIR=/path/to/env/tmp pip install xformers==0.0.27.post2 colossalai==0.5.0 --cache-dir /path/to/env/pip-cache
wget https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.5cxx11abiFALSE-cp310-cp310-linux_x86_64.whl -P /path/to/env/tmp/
pip install /path/to/env/tmp/flash_attn-2.8.3+cu12torch2.5cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
```
### 5. Re-Install PyTorch (overrided by xformers)
pip install torch==2.5.1+cu124 torchvision==0.20.1+cu124 --index-url https://download.pytorch.org/whl/cu124 --force-reinstall

### Basic Configuration
#### Note: Should be applied to both 256px.py (I2V) and t2i2v.py (T2I)
| Option | Description |
|--------|-------------|
| `full_precision=True` | FP16 baseline |
| `profile_triton_full` | Quantization emulation with Triton kernels (default: True); set False to use the PyTorch reference implementation (slower) |
| `blocksize=[1, <BLOCK_SIZE>]` | Control quantization block size |
| `use_decomposition` | Activation decomposition (default: True) |
| `use_seda` | SeDA (default: True); FB4 only when both are False |
| `seda_timestep_start` | First denoising step at which SeDA is applied (default: 10; 20 for block size 16) |
| `seda_timestep_period` | Update interval of anchor/correlated tokens in steps (default: 10; 5 for block size 16) |
| `seda_timestep_periodic_end` | Step from which anchor/correlated tokens are updated every step (default: 45) |


### Command
```bash
torchrun --nproc_per_node 1 --standalone scripts/diffusion/inference.py configs/diffusion/inference/t2i2v_256px.py \
    --num-sample NUM_SAMPLE_PER_PROMPT --prompt-as-path [True/False] --save-dir [SAVE_DIR] \
    --dataset.data-path assets/texts/[PROMPT_NAME].csv
```

### Implementation Note
SemanticDialect framework is mainly implemented in opensora/quant/, opensora/models/mmdit/math.py, and opensora/models/mmdit/layers.py. The remaining codebase closely follows the original Open-Sora 2.0 repository.
