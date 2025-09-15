# IntuDiff-CIFAR10

Class-conditional **DDPM** (Denoising Diffusion Probabilistic Model) trained on **CIFAR-10 (32×32)** with a lightweight U-Net backbone, sinusoidal **time embeddings**, and **class embeddings** (10 labels). This repo is a clean, minimal implementation designed for study and quick tinkering.

> ⚠️ **Note on results & compute**  
> Due to **GPU constraints**, I could not implement the best model that I'd wanted. The code, configs, and sampling pipeline are complete and reproducible. See the *Limitations & TODO* section.

---

## ✨ Highlights
- Linear β-schedule (from 1e-4 → 2e-2) over **T=1000** steps.
- ε-prediction objective with mean squared error (standard DDPM training).
- **Class-conditional** U-Net via learnable label embeddings.
- **Sinusoidal positional embeddings** for time steps.
- Simple **CIFAR‑10** dataloader, normalization to [-1, 1].
- Minimal training & sampling APIs.


## 🧠 Method (Short)
We use the standard DDPM forward process by adding Gaussian noise to images with a **linear β schedule**. The model learns to predict the injected noise **ε** given the noised image *x_t*, the time step *t*, and the **class label** *y*. During sampling, we iterate from *t = T → 0* using the learned ε to progressively denoise.

**Key components**
- **Noise schedule**: linear β ∈ [1e−4, 2e−2], α = 1 − β, with cumulative products for q(x_t | x_0).
- **U‑Net**: down → bottleneck → up with skip connections; **GroupNorm** + ReLU; time and label embeddings added to feature blocks.
- **Objective**: MSE(ε_pred, ε_true).



## 🚀 Quickstart

### 1) Setup
```bash
# Python 3.10+ recommended
pip install torch torchvision tqdm matplotlib tensorboard
```

### 2) Train
Inside the notebook, run the cells in order. The default **CIFAR‑10** config uses 32×32 RGB images and 10 classes.



---

## 🛠️ Config (defaults)
```python
Config(
    dataset_name="CIFAR10",
    img_size=32,
    img_channels=3,
    num_classes=10,
    batch_size=128,
    timesteps=1000,
    learning_rate=2e-4,
    base_channels=64,
    time_emb_dim=256,
    class_emb_dim=128,
)
```
---

## 📊 Logging & Checkpoints
- **TensorBoard** logs go to `runs/`.
- Checkpoints are written to `checkpoints/` (e.g., `diffusion_model_epoch_200.pth`).
- A typical training loop logs step/epoch loss and saves samples periodically.

---

## ⚠️ Limitations & TODO
- **Compute**: Limited GPU meant fewer epochs / lower base channels than ideal.
- **Improvements**:
  - EMA weights for more stable sampling.
  - Cosine β schedule and/or v‑prediction objective.
  - Classifier‑free guidance for stronger conditional control.
  - Data augmentations & longer training.
  - Convert the notebook to a clean `src/` package with tests.
  - Add evaluation and pre‑trained weights.

---



## 🙌 Acknowledgements
Inspired by the original DDPM paper and open implementations in the community.
