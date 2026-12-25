<div align="center">

# 🔒 Unlearnable Priors Audit

### Can ImageNet pretraining break *Unlearnable Examples*?

An audit of Error-Minimizing noise against transfer learning on CIFAR-10

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Zero0311/unlearnable-priors-audit/blob/main/unlearnable_examples_audit.ipynb)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-CIFAR--10-blue)
![GPU](https://img.shields.io/badge/Runs%20on-Colab%20T4-F9AB00?logo=googlecolab&logoColor=white)

</div>

---

## TL;DR

> Imperceptible **class-wise Error-Minimizing noise** (ε = 8/255) drives the clean test accuracy of a ResNet-18 to chance level (**90.6% → 10.0%**).
> Starting from an **ImageNet-pretrained** backbone does **not** bypass the protection (**96.3% → 10.1%**).
> The **Privacy Bypass Gap is just +0.07 percentage points**.

<p align="center">
  <img src="fig1_perturbations.png" width="85%" alt="Original images, amplified class-wise EM noise, and the resulting unlearnable images">
</p>
<p align="center"><em>Top: original CIFAR-10 images. Middle: the class-wise noise, amplified 16× so it is visible. Bottom: the released "unlearnable" images, which look almost identical to the originals.</em></p>

---

## 📌 Table of contents

1. [Motivation](#-motivation)
2. [Research question](#-research-question)
3. [How Error-Minimizing noise works](#-how-error-minimizing-noise-works)
4. [Experimental design](#-experimental-design)
5. [Results](#-results)
6. [Key findings](#-key-findings)
7. [Reproduce it](#-reproduce-it)
8. [Repository structure](#-repository-structure)
9. [Implementation details](#-implementation-details)
10. [Limitations & future work](#-limitations--future-work)
11. [Citation](#-citation)

---

## 💡 Motivation

Photos posted online are routinely scraped to train machine-learning models, usually without the owner's consent.
**Unlearnable Examples** (Huang et al., ICLR 2021) give data owners a way to fight back. Before publishing, the owner adds a tiny, invisible perturbation to each image.
A model trained on the perturbed images reaches near-perfect training accuracy, yet learns almost nothing that works on real, clean images.

The original paper evaluates this defense against models trained **from scratch**. Real-world model builders, however, almost never start from random weights.
They take a backbone **pretrained on a large public dataset** such as ImageNet and fine-tune it.
That backbone already "knows" what edges, textures and object parts look like. So it is natural to ask whether it can see past the noise.

## ❓ Research question

> **Does a strong pretrained prior let an unauthorized trainer bypass Error-Minimizing noise?**

We measure this with a single number, the **Privacy Bypass Gap**:

$$\text{Gap} = \text{Acc}_{\text{clean test}}(\text{Pretrained on Unlearnable}) \;-\; \text{Acc}_{\text{clean test}}(\text{Scratch on Unlearnable})$$

A large positive gap would mean that pretraining **breaks** the protection. A gap near zero means the protection **survives** transfer learning.

## 🧠 How Error-Minimizing noise works

Adversarial examples *increase* a model's loss. Error-Minimizing (EM) noise does the opposite: it *decreases* the loss, so the model sees no reason to learn anything harder.
Training data and noise are optimized together as a **min-min** problem:

$$\min_{\theta}\; \mathbb{E}_{(x,y)\sim\mathcal{D}}\Big[\min_{\|\delta_y\|_\infty\le\epsilon}\; \mathcal{L}\big(f_\theta(x+\delta_y),\,y\big)\Big]$$

In the **class-wise** variant used here, every image of class $y$ receives the *same* perturbation $\delta_y$.
The network quickly discovers that "this faint pattern means *cat*". That is a shortcut, far easier than learning what a cat actually looks like.
On clean test images the pattern is missing, so the shortcut fails and accuracy collapses.

The noise is found with projected gradient **descent** (note the minus sign):

$$\delta \leftarrow \Pi_{\|\delta\|_\infty \le \epsilon}\Big(\delta - \alpha\,\mathrm{sign}\big(\nabla_\delta\, \mathcal{L}(f_\theta(x+\delta_y),\,y)\big)\Big)$$

| Noise generation setting | Value |
|---|---|
| Perturbation budget | ε = 8/255 (ℓ∞), class-wise: 10 tensors of size 3×32×32 |
| PGD | 10 steps, step size α = 0.8/255, random uniform start |
| Surrogate model | CIFAR-adapted ResNet-18, SGD (lr 0.1, momentum 0.9) |
| Schedule | 15 rounds of {train the model 1 epoch → update the noise} |
| Released data | x′ = clip(x + δ_y, 0, 1), saved as 8-bit images |

## 🧪 Experimental design

A **2×2 matrix**: two starting points × two versions of the training data. Every model is evaluated on the **clean** CIFAR-10 test set.

| | Clean CIFAR-10 | Unlearnable CIFAR-10 |
|---|:---:|:---:|
| **ResNet-18 from scratch** | Run 1 | Run 2 |
| **ResNet-18 ImageNet-pretrained** | Run 3 | Run 4 |

| | From scratch | ImageNet-pretrained |
|---|---|---|
| Architecture | ResNet-18 with a 3×3 stride-1 stem and no max-pool (keeps 32×32 resolution) | Standard ResNet-18 with `IMAGENET1K_V1` weights and a new 10-class head |
| Input size | 32×32 | Upsampled to 224×224 |
| Epochs | 20 | 10 |
| Batch size / LR | 512 / 1e-3 | 256 / 3e-4 |
| Optimizer | AdamW (wd 0.05) + cosine LR schedule | AdamW (wd 0.05) + cosine LR schedule |
| Augmentation | Random crop (pad 4) + horizontal flip | Random crop (pad 4) + horizontal flip |

All runs use mixed precision and `seed = 42`. The noise is added **before** augmentation, as it would be in a real released dataset.

## 📊 Results

Single run, `seed=42`, Google Colab Tesla T4.

| # | Model | Training data | Epochs | Train Acc (%) | Clean Test Acc (%) |
|---|---|---|:---:|:---:|:---:|
| 1 | ResNet-18 (scratch) | Clean | 20 | 97.53 | **90.55** |
| 2 | ResNet-18 (scratch) | Unlearnable | 20 | 100.00 | **9.99** |
| 3 | ResNet-18 (ImageNet-pretrained) | Clean | 10 | 99.96 | **96.26** |
| 4 | ResNet-18 (ImageNet-pretrained) | Unlearnable | 10 | 100.00 | **10.06** |

| Metric | Value |
|---|:---:|
| 🔑 **Privacy Bypass Gap** (Run 4 − Run 2) | **+0.07 pp** |
| Accuracy lost to the noise, from scratch (Run 1 − Run 2) | 80.56 pp |
| Accuracy lost to the noise, pretrained (Run 3 − Run 4) | 86.20 pp |

<p align="center">
  <img src="fig2_accuracy_curves.png" width="70%" alt="Clean test accuracy per epoch for all four runs">
</p>
<p align="center"><em>Clean test accuracy per epoch. Solid lines: models trained on unlearnable data, flat at chance. Dashed lines: clean-data references.</em></p>

## 🔍 Key findings

1. **The noise works.** Trained on unlearnable data, the from-scratch model fits the training set perfectly (100%), yet scores exactly at chance (10%) on clean images. It learned the shortcut, not the objects.
2. **Pretraining does not help the attacker.** The ImageNet-pretrained model reaches 96.3% on clean data. Trained on the protected data, it also collapses to 10.1%.
   Its test accuracy stays at about chance (roughly 10–12%) in every epoch, even the first one, when the network is still closest to its pretrained weights.
3. **The protection transfers.** The noise was crafted on a *different* model (from scratch, 32×32 inputs, CIFAR stem), yet it fully disables a standard ImageNet ResNet-18 that sees 224×224 inputs.
4. **Why?** A class-wise pattern is easier to fit than real features. During full fine-tuning, the network picks the easiest way to drive the training loss to zero. Rich pretrained features do not change that choice.

> **Bottom line:** in this setting, class-wise EM noise is robust to ImageNet pretraining with full fine-tuning.

## 🚀 Reproduce it

**On Google Colab (recommended):**

1. Click the **Open in Colab** badge at the top of this page.
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Select **Runtime → Run all**.

The experiments take about 40 minutes on a free T4, plus a few minutes for the first CIFAR-10 download.
The notebook saves its progress after every stage. If Colab disconnects, run all cells again and finished stages are loaded instead of recomputed.

**Locally:**

```bash
git clone https://github.com/Zero0311/unlearnable-priors-audit.git
cd unlearnable-priors-audit
pip install -r requirements.txt
jupyter notebook unlearnable_examples_audit.ipynb   # a CUDA GPU is strongly recommended
```

To shorten the run, lower `pretrained_res` (e.g. 160) or `noise_batches_per_round` in the configuration cell.

## 📁 Repository structure

```
unlearnable-priors-audit/
├── unlearnable_examples_audit.ipynb   # end-to-end notebook: noise generation → 2×2 runs → figures
├── README.md
├── requirements.txt
├── em_noise.pt                        # generated class-wise noise, shape [10, 3, 32, 32]
├── results.json                       # per-epoch history of all four runs
├── results_table.md                   # summary table printed by the notebook
├── fig1_perturbations.png             # original / noise / unlearnable images
└── fig2_accuracy_curves.png           # clean test accuracy vs. epoch
```

## ⚙️ Implementation details

- **Noise lives in pixel space.** Both models take images in [0, 1]; resizing and normalization happen inside the model. The noise is therefore bounded and applied to the 32×32 images themselves, exactly as a data owner would publish them.
- **Fast on a free GPU.** The whole dataset stays on the GPU as 8-bit tensors, and augmentation runs on the GPU too, so Colab's two CPU cores are never the bottleneck. Training uses mixed precision (AMP) and `channels_last`.
- **Efficient noise updates.** Each round updates the noise on 8 random mini-batches (about 4k images) rather than all 50k, which keeps generation within the Colab time budget. Class-wise noise has only 30k parameters and converges quickly.
- **Train accuracy** is measured at the end of training on each model's own training set (clean or unlearnable), without augmentation.
- **Built-in sanity checks.** A smoke-test cell runs a forward/backward pass through both architectures plus one PGD step before any long job starts.

## 🧭 Limitations & future work

- **Single seed, single architecture.** Repeating with multiple seeds (and ViTs) would give confidence intervals.
- **Full fine-tuning only.** **Linear probing**, which freezes the pretrained backbone and trains only the head, cannot reshape features to fit the shortcut. It is the most likely way to bypass the noise, and the most important next experiment.
- **Class-wise noise only.** Sample-wise EM noise, with a different pattern per image, is a harder and more realistic setting.
- **Other priors.** Self-supervised or vision-language backbones (e.g. DINO, CLIP) may behave differently from supervised ImageNet weights.
- **Stronger adversaries.** Sweeping ε and adding countermeasures such as heavy augmentation or JPEG compression would test how robust the protection really is.

## 📚 Citation

This project builds on:

```bibtex
@inproceedings{huang2021unlearnable,
  title     = {Unlearnable Examples: Making Personal Data Unexploitable},
  author    = {Huang, Hanxun and Ma, Xingjun and Erfani, Sarah Monazam and Bailey, James and Wang, Yisen},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2021}
}
```

<div align="center">

Made by [Zero0311](https://github.com/Zero0311)

</div>
