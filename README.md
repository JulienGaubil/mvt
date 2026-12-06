<h1 align="center">MVT: Multi-View Transformers from Scratch</h1>

<div align="center">
  <strong>A unified codebase to train multi-view transformers for 3D reconstruction</strong>
</div>

---

## 📖 Overview

This repository provides a **unified multi-view transformer (MVT)** for feed-forward 3D reconstruction, combining design choices from [DUSt3R](https://github.com/naver/dust3r) and [VGGT](https://github.com/facebookresearch/vggt).

**Key Features:**
- 🖼️ **Frozen image encoders**: CroCoV2 or DINOv2.
- 🔀 **Configurable architecture**: cross-view or global attention, shared or separate view weights, and MLP-free variants.
- 🎯 **3D outputs**: pointmaps, depth and camera poses, or both, with linear or dense heads.

---

## 📑 Table of Contents

- [Quick Start](#-quick-start)
- [Dataset Preparation](#-dataset-preparation)
- [Training](#️-training)
- [Loading a Trained MVT](#-loading-a-trained-mvt)
- [Acknowledgements](#-acknowledgements)
- [Citation](#-citation)

---

## 🚀 Quick Start

**1. Clone the repository and submodules**
```bash
git clone --recursive https://github.com/JulienGaubil/mvt.git
cd mvt
```

**2. Build a conda environment and install dependencies**
```bash
conda create -n mvt python=3.10
conda activate mvt

pip install -r requirements.txt
```

**3. Download the CroCoV2 encoder**

For CroCoV2, download the encoder weights below (or set `model.crocov2_checkpoint`).

```bash
mkdir -p pretrained_models
wget https://download.europe.naverlabs.com/ComputerVision/CroCo/CroCo_V2_ViTLarge_BaseDecoder.pth -P pretrained_models/
```

**4. Optional: Connect to Weights & Biases**

We use Weights & Biases for experiment logging. Set your username in the `wandb.entity` field of [configs/config.yaml](configs/config.yaml), or run with `wandb.mode=offline`.

All commands below are run from the repository root.


## 📦 Dataset Preparation

All datasets are expected under `data/`; set `dataset.ROOT` for other locations.

| Dataset | Config | Default root |
|---------|--------|--------------|
| HM3D (Habitat) | `dataset=habitat` | `data/habitat` |
| BlendedMVS | `dataset=blendedmvs` | `data/blendedMVS` |

**HM3D.** Follow DUSt3R's [Habitat rendering instructions](https://github.com/naver/dust3r/tree/main/datasets_preprocess/habitat).

**BlendedMVS.** Follow DUSt3R's [preprocessing instructions](https://github.com/naver/dust3r/tree/main/datasets_preprocess).


## 🏋️ Training

### Basic Training

Training is configured with Hydra; see [configs/](configs/). To train a CroCoV2 MVT on HM3D with cross-attention and separate per-view weights:

```bash
python train.py model.encoder_init=crocov2 model.cva_param=cross_attn model.view_weight_sharing=false
```

### Architecture Options

**DINOv2, global attention and shared weights:**
```bash
python train.py model.encoder_init=dinov2 model.cva_param=global_attn model.view_weight_sharing=true
```

**Dense head:**
```bash
python train.py model.head_type=dense
```

**MLP-free variants:**
```bash
python train.py model.use_ffn_layers=false
```

**Depth and camera poses with VGGT losses:**
```bash
python train.py model.output_param=factorised loss=vggt_loss
```

**Other options:** `dataset=blendedmvs`, `dataset.num_views=4 model.num_views=4` (HM3D), `system.num_gpus=4`.


## 📂 Loading a Trained MVT

Load an experiment directory containing `config.yaml` and `ckpt.pth`:

```python
import torch
from mvt import MVT

model = MVT.from_pretrained("<ckpt>")  # eval mode

# Each view is a (B, 3, H, W) float tensor in [-1, 1], on the model's device.
with torch.no_grad():
    preds = model(view1_images, view2_images)

# For pointmap models, preds["pointmaps"] contains one dict per view:
# "pts3d" (B, H, W, 3) in the first-view frame and "conf" (B, H, W).
```


## 📝 Acknowledgements

This codebase builds upon [DUSt3R](https://github.com/naver/dust3r) and [VGGT](https://github.com/facebookresearch/vggt). We thank the authors for open-sourcing their great work.


## 📌 Citation

If you find this code useful in your research, please consider citing:

```bibtex
@inproceedings{gaubil2026mvt,
  title = {{Understanding Multi-View Transformers}},
  author = {Gaubil, Julien and Star{\'y}, Michal and Martinez, Louis and Geiger, Andreas and Ovsjanikov, Maks and Tewari, Ayush and Sitzmann, Vincent},
  year = {2026},
  booktitle = {NeurIPS},
}
```
