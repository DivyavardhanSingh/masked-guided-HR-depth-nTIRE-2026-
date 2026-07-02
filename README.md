<p align="center">
  <img src="assets/images/pipeline.png" alt="Mask-Guided HR Depth Pipeline" width="900"/>
</p>

<h1 align="center">Mask-Guided HR Depth</h1>

<p align="center">
  <strong>Supervision-Bias Correction for Transparent &amp; Mirror Surface Depth Estimation</strong><br/>
  NTIRE 2026 High-Resolution Depth Challenge — Monocular Track
</p>

<p align="center">
  <a href="#installation">Installation</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#method">Method</a> •
  <a href="#results">Results</a> •
  <a href="#project-structure">Structure</a> •
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-blue" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-red" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Challenge-NTIRE%202026-green" alt="NTIRE 2026"/>
  <img src="https://img.shields.io/badge/Rank-9th%20%2F%2010-orange" alt="Rank"/>
</p>

---

## Overview

Monocular depth estimation on **Transparent or Mirror (ToM)** surfaces remains difficult because specular reflections violate the photometric assumptions of RGB-only depth networks. Rather than adding auxiliary sensors or inference-time detectors, this project corrects **supervision bias** — a gradient imbalance where sparse ToM pixels receive insufficient training signal under pixel-uniform losses.

We fine-tune **Depth Anything V2 (ViT-L/14)** on the Booster Tabletop dataset using a lightweight **CombinedDepthLoss** that amplifies ToM-region gradients via training-time masks. No mask is required at inference.

| Key result | Value |
|---|---|
| Supervision gap \|Δ<sub>SB</sub>\| | **0.29 cm** |
| RMSE (ToM) | 47.37 cm |
| RMSE (Non-ToM) | 47.66 cm |
| NTIRE 2026 MONO rank | **9th / 10** |

<p align="center">
  <img src="assets/images/results_chart.png" alt="NTIRE 2026 Test Results" width="600"/>
</p>

### Team

Divyavardhan Singh · Hammad Mohammad · Hariom Thacker · Kishor Upla · Kiran Raja

### Links

- [Fine-tuned checkpoints (Google Drive)](https://drive.google.com/file/d/1DdHgyH8EvUapcacQfqX7ENlUjLn8sU3j/view?usp=drive_link)
- [Depth results (Google Drive)](https://drive.google.com/file/d/1S25T2b6PWIwrOlOZcVOu3rQ0QUJg6qyf/view?usp=drive_link)
- [NTIRE test dataset](https://onedrive.live.com/?redeem=aHR0cHM6Ly8xZHJ2Lm1zL3UvcyFBZ1Y0OUQxWjZybUdnWTFRWWRqVlR0OWpZV0FubHc%5FZT0xdm05YkQ&cid=86B9EA593DF47805&id=86B9EA593DF47805%2118128&parId=86B9EA593DF47805%2118122&o=OneUp)
- [Depth Anything V2 (official)](https://github.com/DepthAnything/Depth-Anything-V2)

---

## Method

### Problem decomposition

ToM depth error decomposes into two separable components:

1. **Supervision Bias (SB)** — ToM pixels are a spatial minority (~10–30%); pixel-uniform losses dilute their gradient contribution. Correctable via **loss re-weighting** at zero extra inference cost.
2. **Resolution-Capacity Limitation (RCL)** — Training at 518×518 cannot resolve 12 MP evaluation detail. Requires higher resolution or architectural changes.

We measure supervision quality independently via:

$$\Delta_{SB} = \mathrm{RMSE}(T) - \mathrm{RMSE}(N)$$

where *T* and *N* denote ToM and non-ToM pixel sets.

<p align="center">
  <img src="assets/images/loss_diagram.png" alt="CombinedDepthLoss" width="700"/>
</p>

### CombinedDepthLoss

```
L_total = α₁ · L_SILog  +  α₂ · L_Grad  +  α₃ · L_L1_weighted
```

| Term | Weight | Role |
|------|--------|------|
| Scale-Invariant Log Loss | α₁ = 1.0 | Global scale consistency |
| Multi-Scale Gradient Loss | α₂ = 0.8 | Sharp depth boundaries at specular edges |
| ToM-Weighted Smooth-L1 | α₃ = 0.2 | **3× gradient on ToM pixels** (wᵢ = m_valid + 2·m_ToM) |

The ToM mask is consumed **only during training** — no auxiliary network or mask is needed at inference.

### Training strategy

- **Patch extraction:** 1400×1400 overlapping windows (20% overlap) → resize to 518×518
- **Phase 1 (epochs 0–1):** Freeze ViT-L backbone; train DPT metric head
- **Phase 2 (epochs 2+):** Unfreeze backbone at η_backbone = 5×10⁻⁶, head at η_head = 1×10⁻⁴
- **Optimizer:** AdamW + CosineAnnealingWarmRestarts + ReduceLROnPlateau

### Inference

Three-view test-time augmentation fused in log-depth space:

1. Original input  
2. Horizontal flip  
3. 1.2× Lanczos upscale → downscale  

Output encoded as **uint16 PNG**: `depth_cm / 1000 × 65535` (official NTIRE spec).

<p align="center">
  <img src="assets/images/qualitative_preview.png" alt="Qualitative depth preview" width="800"/>
</p>

---

## Installation

### Requirements

- Python ≥ 3.9
- CUDA-capable GPU (≥ 15 GB VRAM recommended for ViT-L training)
- Git

### Setup

```bash
git clone https://github.com/<your-username>/mask-guided-hr-depth.git
cd mask-guided-hr-depth

python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt

# Install Depth Anything V2 metric backend + pretrained weights (~1.4 GB)
python scripts/setup_dav2.py
```

> **Note:** For CUDA 11.8 PyTorch wheels, install torch first:
> ```bash
> pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
> pip install -r requirements.txt
> ```

---

## Quick Start

### 1. Prepare test paths

Download `test_mono_nogt.zip` into `dataset/` and run:

```bash
python scripts/prepare_test_paths.py \
  --dataset_dir ./dataset/test_mono_nogt \
  --output ./dataset_paths/test.txt
```

### 2. Run inference

Place your fine-tuned checkpoint in `checkpoints/` (e.g. `model_best.pt`), then:

```bash
python run.py \
  --img-path ./dataset_paths/test.txt \
  --checkpoints ./checkpoints/model_best.pt \
  --outdir ./outputs/depth
```

### 3. Train from scratch

**Step A — Build patch dataset:**

```bash
python scripts/create_dataset.py \
  --dataset_txt ./dataset_paths/train_data.txt \
  --save_dir ./dataset/train \
  --output_txt ./dataset_paths/train_extended.txt
```

**Step B — Fine-tune:**

```bash
python train.py \
  --train_txt ./dataset_paths/train_extended.txt \
  --checkpoints_dir ./checkpoints \
  --pretrained_weights ./checkpoints/pretrained/depth_anything_v2_metric_hypersim_vitl.pth \
  --batch_size 2 \
  --epochs 25
```

All hyperparameters can also be set in [`config/default.yaml`](config/default.yaml).

---

## Project Structure

```
mask-guided-hr-depth/
├── README.md
├── requirements.txt
├── train.py                  # Training entry point
├── run.py                    # Inference entry point
├── config/
│   └── default.yaml          # All hyperparameters
├── src/
│   ├── config.py             # YAML config loader
│   ├── model.py              # DAV2 model factory
│   ├── losses.py             # CombinedDepthLoss
│   ├── dataset.py            # Booster dataset + augmentations
│   ├── trainer.py            # Training loop
│   ├── inference.py          # TTA inference engine
│   ├── patching.py           # EMPatches utilities
│   └── utils.py              # Metrics, seeding, alignment
├── scripts/
│   ├── setup_dav2.py         # One-time DAV2 setup
│   ├── create_dataset.py     # Patch dataset builder
│   └── prepare_test_paths.py # Test manifest generator
├── depth_anything/           # HuggingFace DAV fallback
├── assets/images/            # README figures
├── dataset/                  # Training & test data (gitignored)
├── dataset_paths/            # Image path manifests
└── checkpoints/              # Saved weights (gitignored)
```

---

## Configuration

Edit [`config/default.yaml`](config/default.yaml) or pass CLI flags:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model.encoder` | `vitl` | DAV2 backbone (vits / vitb / vitl) |
| `model.input_size` | `518` | Input resolution (÷ 14 for ViT) |
| `loss.tom_weight` | `5.0` | ToM pixel amplification (→ 3× effective) |
| `training.batch_size` | `2` | Per-GPU batch size |
| `training.epochs` | `25` | Total training epochs |
| `training.lr_backbone` | `5e-6` | Backbone learning rate |
| `training.lr_head` | `1e-4` | Head learning rate |
| `inference.scene_max_cm` | `200` | Scene depth scale (HF fallback only) |

---

## Inference Options

```bash
python run.py --help
```

| Flag | Description |
|------|-------------|
| `--img-path` | `.txt` manifest, directory, glob, or single image |
| `-p / --checkpoints` | Path to `.pt` state dict |
| `--outdir` | Output directory for uint16 PNGs |
| `--no_tta` | Disable test-time augmentation (3× faster) |
| `--no_amp` | Disable float16 (use if NaN on older GPUs) |
| `--scene_max_cm` | Tune output brightness (HF backend) |
| `-width`, `-height` | Force output resolution |

**Verify output encoding:**

```python
from PIL import Image
import numpy as np

img = np.array(Image.open("outputs/depth/scene/image.png"))
depth_cm = img.astype(np.float32) / 65535.0 * 1000.0
print(depth_cm.min(), depth_cm.max())  # expect 0 … ~1000 cm
```

---

## Results

### NTIRE 2026 MONO test set

| Pixel class | δ₁.₀₅ | δ₁.₁₅ | δ₁.₂₅ | MAE | AbsRel | RMSE |
|-------------|-------|-------|-------|-----|--------|------|
| All | 8.55 | 23.74 | 35.00 | 40.07 | 0.37 | 46.64 |
| **ToM (T)** | 4.99 | 15.36 | 26.34 | 42.17 | 0.45 | **47.37** |
| Other (N) | 9.57 | 24.69 | 34.50 | 43.20 | 0.38 | 47.66 |
| **\|Δ_SB\|** | | | | | | **0.29** |

Under pixel-uniform loss, \|Δ_SB\| = 11.50 cm. CombinedDepthLoss reduces it by **39.7×**, confirming supervision bias is fully corrected. Absolute RMSE remains ~47 cm due to the intentional 518 px training resolution (RCL).

---

## Citation

If you use this code in your research, please cite:

```bibtex
@inproceedings{maskguidedhrdepth2026,
  title     = {Mask-Guided Loss Re-Weighting for Supervision-Bias Correction
               in Foundation Model Depth Estimation on Specular Surfaces},
  booktitle = {CVPR Workshops — NTIRE 2026 HR Depth Challenge},
  year      = {2026}
}
```

```bibtex
@inproceedings{depthanythingv2,
  title     = {Depth Anything V2},
  author    = {Yang, Lihe and others},
  booktitle = {NeurIPS},
  year      = {2024}
}
```

```bibtex
@InProceedings{Ramirez_2024_CVPR,
  title     = {NTIRE 2024 Challenge on HR Depth from Images of Specular and Transparent Surfaces},
  author    = {Ramirez, Pierluigi Zama and others},
  booktitle = {CVPR Workshops},
  year      = {2024}
}
```

---

## License

This project is released under the [Apache License 2.0](LICENSE).

Depth Anything V2 weights and code are subject to their respective licenses. See the [official repository](https://github.com/DepthAnything/Depth-Anything-V2) for details.

---

## Acknowledgements

- [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) — foundation model backbone
- [NTIRE HR Depth Challenge](https://cvlai.net/ntire/) — benchmark and evaluation protocol
- [Booster Tabletop Dataset](https://github.com/hu-minghao/TransparentShape) — ToM depth annotations
- DVision open-source framework — patch tiling utilities
