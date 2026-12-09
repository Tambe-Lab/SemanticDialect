# SemanticDialect: Semantic-Aware Mixed-Format Quantization for Video Diffusion Transformers

Official repository of **SemanticDialect** (NeurIPS 2026).

## Abstract

Diffusion Transformers (DiTs) achieve state-of-the-art video generation, but their substantial memory and computational footprints hinder edge deployment. Quantization can reduce these costs, yet existing methods often degrade video quality due to high activation variation and the difficulty of preserving semantic and temporal coherence. We propose SemanticDialect, advancing block-wise mixed-format quantization. In this framework, each block selects an optimal format (dialect) from a candidate set (formatbook), which is augmented with lookup tables that store quantization errors and quantized indices, enabling efficient per-block format selection and quantization with minimal online overhead. We further introduce attention-guided activation decomposition, which reduces quantization error via residual quantization, and semantic-aware dialect assignment (SeDA), which reduces cross-token quantization inconsistency by enforcing format uniformity among semantically correlated tokens. Experiments on multiple video diffusion models, including Open-Sora 1.0 and 2.0, show that SemanticDialect outperforms prior quantization methods and block-wise formats such as MXFP4 and NVFP4. We also validate hardware deployability via RTL design and GPU kernel implementation.

## Repository Structure

| Folder | Model | Environment |
|--------|-------|-------------|
| [`Open-Sora_v1.0_NeurIPS/`](Open-Sora_v1.0_NeurIPS) | Open-Sora 1.0 (STDiT, 16×512×512) | PyTorch 2.2.2, CUDA 12.1 |
| [`Open-Sora_NeurIPS/`](Open-Sora_NeurIPS) | Open-Sora 2.0 (MMDiT, 256px T2I2V) | PyTorch 2.5.1, CUDA 12.4 |

Each folder is a self-contained codebase with its own environment. **Installation, configuration, and inference instructions are in the `README.md` of each folder.**

Both codebases share the main SemanticDialect options (set in the inference config):

| Option | Description |
|--------|-------------|
| `full_precision=True` | FP16 baseline |
| `blocksize=[1, <BLOCK_SIZE>]` | Quantization block size |
| `use_decomposition` | Attention-guided activation decomposition (default: True) |
| `use_seda` | Semantic-aware dialect assignment (default: True) |

> **Note:** SeDA assumes the default number of sampling steps (100 for Open-Sora 1.0, 50 for Open-Sora 2.0), and the Open-Sora 1.0 implementation supports 16×512×512 generation only.

## Acknowledgements

This repository is built upon [Open-Sora](https://github.com/hpcaitech/Open-Sora) (1.0 and 2.0). We thank the Open-Sora authors for releasing their code and models.

## License

Both codebases are derived from Open-Sora and are released under the Apache License 2.0. See `LICENSE` in each folder, which also lists the licenses of third-party components.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{jang2026semanticdialect,
  title     = {SemanticDialect: Semantic-Aware Mixed-Format Quantization for Video Diffusion Transformers},
  author    = {Jang, Wonsuk and Tambe, Thierry},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```
