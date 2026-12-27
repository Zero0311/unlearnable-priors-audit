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

> Imperceptible **class-wise Error-Minimizing noise** (ε = 8/255) drives a ResNet-18 trained from scratch to chance level
> (**90.5% → 10.9%** clean test accuracy, 3 seeds).
> With **full fine-tuning**, an ImageNet-pretrained ResNet-18 is also stopped (**96.4% → 13.4%**; Privacy Bypass Gap **+2.6 ± 3.6 pp**).
> But a **linear probe on frozen ImageNet features** sees straight through the protection: **73.4 ± 2.2%** clean test accuracy from
> the "unlearnable" data, a **Privacy Bypass Gap of +62.5 ± 2.2 pp**. Pretraining priors break this defence when the backbone cannot adapt to the shortcut.

<p align="center">
  <img src="fig3_multiseed.png" width="75%" alt="Clean test accuracy for scratch, fine-tuned and linear-probe models on clean vs unlearnable data, 3 seeds">
</p>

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

### Follow-up: 3 seeds + linear probing (`unlearnable_multiseed.ipynb`)

For each seed (42, 1, 2) the class-wise noise was **regenerated from scratch**, then six models were trained with the
same recipe as below. The linear probe freezes the ImageNet backbone (BatchNorm statistics included) and trains only the
10-class head for 10 epochs (AdamW, lr 1e-3). NVIDIA L4, mean ± std over seeds.

| Model | Training data | Train acc (%) | Clean test acc (%) | Per seed (42, 1, 2) |
|---|---|:---:|:---:|---|
| ResNet-18 (scratch) | Clean | 97.36 ± 0.13 | **90.46 ± 0.08** | 90.50, 90.50, 90.37 |
| ResNet-18 (scratch) | Unlearnable | 100.00 ± 0.00 | **10.85 ± 1.01** | 10.03, 10.53, 11.98 |
| ResNet-18 (ImageNet, full fine-tune) | Clean | 99.94 ± 0.01 | **96.35 ± 0.04** | 96.31, 96.39, 96.35 |
| ResNet-18 (ImageNet, full fine-tune) | Unlearnable | 100.00 ± 0.00 | **13.43 ± 2.70** | 16.52, 12.27, 11.50 |
| ResNet-18 (ImageNet, linear probe) | Clean | 87.26 ± 0.06 | **86.01 ± 0.12** | 85.88, 86.04, 86.11 |
| ResNet-18 (ImageNet, linear probe) | Unlearnable | 87.72 ± 0.97 | **73.35 ± 2.15** | 74.78, 70.88, 74.38 |

| Metric | Value |
|---|:---:|
| 🔑 **Privacy Bypass Gap, full fine-tuning** (fine-tune on Unlearnable − scratch on Unlearnable) | **+2.58 ± 3.56 pp** |
| 🔑 **Privacy Bypass Gap, linear probe** (probe on Unlearnable − scratch on Unlearnable) | **+62.50 ± 2.20 pp** |
| Accuracy the probe keeps from its clean-data level (73.35 / 86.01) | 85% |

**What changed from the single run.** Re-running seed 42 gave 16.52% for the fine-tuned model on unlearnable data instead
of the original 10.06%, purely from GPU non-determinism (cuDNN autotuning). The original "+0.07 pp" gap was therefore
on the low side of a noisy quantity; across 3 seeds the full fine-tuning gap is +2.6 ± 3.6 pp, still small.

### Original single run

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

1. **The noise works against training from scratch.** The model fits the protected training set perfectly (100%) but scores
   at chance (10.9 ± 1.0%) on clean images. It learned the shortcut, not the objects.
2. **Full fine-tuning does not rescue the attacker much.** The pretrained network also fits the noise (100% train accuracy) and
   reaches only 13.4 ± 2.7% on clean images. When every layer can adapt, the easy class-wise pattern still wins.
3. **A frozen pretrained backbone breaks the protection.** With the backbone frozen, the network *cannot* reshape its features
   to encode the tiny 32×32 pattern, so the linear head has to rely on ImageNet's semantic features. It reaches **73.4 ± 2.2%**
   on clean images, 85% of what the same probe gets from clean data. Note its train accuracy on the protected set is only
   87.7%: the shortcut is no longer easy to fit.
4. **Implication for data owners.** Class-wise EM noise is only as strong as the adversary's training recipe. An attacker who
   simply freezes a public pretrained backbone recovers most of the accuracy. Protection mechanisms need to be evaluated, and
   designed, against pretrained feature extractors, not only against training from scratch.

> **Bottom line:** pretraining priors undermine class-wise Unlearnable Examples when the backbone is frozen (+62.5 pp gap),
> but not under full fine-tuning (+2.6 pp).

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
├── unlearnable_examples_audit.ipynb   # original single-seed notebook: noise generation → 2×2 runs → figures
├── unlearnable_multiseed.ipynb        # follow-up: 3 seeds × (scratch, fine-tune, linear probe), executed
├── results_multiseed.json             # all follow-up runs with per-epoch history
├── results_multiseed_table.md         # follow-up summary table
├── fig3_multiseed.png                 # follow-up bar chart (mean ± std)
├── em_noise_seed{42,1,2}.pt           # regenerated noise for each seed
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

- **Done:** 3 seeds with regenerated noise, and linear probing vs. full fine-tuning (see the follow-up results).
- **Partial fine-tuning.** Between a frozen backbone (+62.5 pp) and full fine-tuning (+2.6 pp) lies a range of recipes
  (training only the last block, low learning rates, LoRA-style adapters). Mapping where the protection fails is the next experiment.
- **Defences robust to pretraining.** Noise could be optimized against a frozen pretrained feature extractor, not only a
  scratch surrogate, so that it also misleads linear probes.
- **Class-wise noise only.** Sample-wise EM noise, with a different pattern per image, is a harder and more realistic setting.
- **Other priors.** Self-supervised or vision-language backbones (e.g. DINO, CLIP) and ViTs may behave differently from supervised ImageNet ResNet-18.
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
