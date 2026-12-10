# SNC-PO: SNR-Normalized Clipped-Contrastive Preference Optimization

[![GitHub](https://img.shields.io/badge/GitHub-yangxlarge%2FSNC--PO-181717?logo=github)](https://github.com/yangxlarge/SNC-PO)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Standalone PyTorch / Diffusers training and evaluation implementation of **SNC-PO v3 (50/50 Loser Half-Clip)** for **offline pairwise preference alignment** of **Stable Diffusion v1.5** — achieving both higher peak PickScore (`0.21293`, **81.0% Win Rate vs Base**) and rock-solid **35,000-step long-horizon stability** (`0.21272 @ s35k`, post-peak drop of only `-0.00021`) using **zero external reward model** during training.

> 📄 **Full Interactive Technical Report** (problem motivation, rigorous mathematical derivations, and real 0–35k interactive comparison curves): see [`docs/snc_po_v3_report.html`](docs/snc_po_v3_report.html).

---

## 1. Method Overview (`SNC-PO v3`)

Standard offline **Diffusion-DPO** suffers from catastrophic late-stage collapse on finite human preference datasets: substituting the variational lower bound (ELBO) on rejected (loser) images injects an unbounded **strictly concave anti-KL term** $-\|\delta_l\|^2$, while 60× timestep heteroscedasticity of $\mathrm{ref\_mse}(t)$ and AdamW's scale-invariant updates amplify loser drift until image quality collapses (`0.21265 → 0.19429`).

**SNC-PO v3** replaces Sigmoid Diffusion-DPO with four tightly coupled components computed in `float32`:

1. **Exact Drift Decomposition & Homoscedastic Fisher-Rao Normalization**:
   Let $\delta = \epsilon_\theta(x_t) - \epsilon_{\mathrm{ref}}(x_t)$ and $e = \epsilon_{\mathrm{ref}}(x_t) - \epsilon$. Compute exact per-sample MSE drift $\Delta = 2\langle \delta, e\rangle + \|\delta\|^2$ and normalize by the stopped-gradient reference residual scale $s_t = \max(\operatorname{sg}(\|e\|^2), \epsilon_0)$ ($\epsilon_0 = 0.01$):
   $$\tilde{\Delta}_w = \frac{\Delta_w}{s_w}, \qquad \tilde{\Delta}_l = \frac{\Delta_l}{s_l}, \qquad \widetilde{\mathrm{KL}}_l = \frac{\|\delta_l\|^2}{s_l}$$
   This yields a dimensionless relative perturbation across all diffusion timesteps $t \in [0, 999]$.

2. **50/50 PPO/GRPO Zero-Gradient Loser Half-Clip ($\tau_l^{\mathrm{clip}} = \frac{1}{2}\tau = 0.0125$)**:
   ```python
   allow_l = (rel_dl.detach() < l_cap) & (rel_kl_l.detach() < l_cap)
   rel_dl_eff = torch.where(allow_l, rel_dl, rel_dl.detach().clamp(max=l_cap))
   ```
   Once a rejected sample's relative drift $\tilde{\Delta}_l$ or relative divergence $\widetilde{\mathrm{KL}}_l$ reaches $l_{\mathrm{cap}} = \frac{1}{2}\tau$, its gradient is **identically zero (`0.0`)** so even AdamW freezes loser repulsion. Because the target contrastive margin is $\tau = 0.025$ while losers can contribute at most $\frac{1}{2}\tau = 0.0125$, **at least 50% of the margin must be achieved via strictly convex winner improvement** (winners are kept unclipped).

3. **No-Sigmoid Self-Stopping Two-Hinge Objective**:
   $$\mathcal{L}_{\mathrm{SNC\text{-}PO}} = \underbrace{\max\!\big(0,\; \tau - (\tilde{\Delta}_l^{\mathrm{eff}} - \tilde{\Delta}_w)\big)}_{\text{Contrastive ranking hinge } (\tau = 0.025)} \;+\; \lambda_{\mathrm{win}} \underbrace{\max\!\big(0,\; \tau_w + \tilde{\Delta}_w\big)}_{\text{Orthogonal winner anchor } (\tau_w = 0.0125,\;\lambda_{\mathrm{win}} = 0.5)}$$
   - Eliminates Sigmoid's non-zero exponential tail (exact zero gradient once satisfied);
   - Anchors the winner distribution to prevent likelihood displacement and preserve shared Pick-a-Pic aesthetics.

4. **Online Float32 EMA (`decay = 0.995`)**:
   Rank-0 float32 EMA shadow copy with standard diffusers warmup smooths multi-epoch parameter jitter at zero DDP communication overhead.

---

## 2. Training Data & Evaluation Protocol

### Training Dataset
- **Source**: Audited offline human preference pairs filtered from **Pick-a-Pic v2** (`diffusion-dpo-v1`).
- **Size**: **2,926 human preference pairs** (**5,852 images**, 1 preferred + 1 rejected per prompt; strictly zero synthetic/reward-model labels during training).
- **Filtering & Integrity**:
  - Strict human preference polarity (`preferred = 1`, `rejected = 0`, distinct image SHA-256 digests);
  - Every caption verified to fit within the 77-token SD1.5 CLIP text encoder context;
  - Images center-cropped / bicubic-resized to `512 × 512`; paired winner and loser share identical forward Gaussian noise $\epsilon$, diffusion timestep $t \sim \mathcal{U}\{0,\dots,999\}$, and text embedding.
- **Manifest Format** (`train.jsonl`, one JSON object per line):
  ```json
  {"pair_id": "pickv2-1051663", "caption": "The Son of Man, René Magritte", "preferred": "images/preferred.jpg", "rejected": "images/rejected.jpg"}
  ```

### Evaluation Protocol
- **Validation Split**: Frozen **500 unique prompts** from Pick-a-Pic v2 `validation_unique` with **0 prompt overlap** against the 2,926 training captions.
- **Sampling**: `512 × 512`, DDIM sampler, `50` inference steps, `CFG = 7.5`, `eta = 0.0`, fixed per-prompt seeds (`1234..1733`).
- **Metric**: `yuvalkirstain/PickScore_v1` (`laion/CLIP-ViT-H-14-laion2B-s32B-b79K`) mean cosine similarity, paired Win Rate vs Base SD1.5 (`0.207442`), and two-sided paired $t$-tests over all 500 prompts.

---

## 3. Training Results (SD1.5 · 8×L20X · Global Batch 32 Pairs)

Exact hyperparameters of our reference run (`dlc1rxwky3ec47au`): `lr = 3.2e-7` (`constant_with_warmup`, 50 warmup steps), `AdamW8bit (wd = 0.01)`, `grad_clip = 1.0`, `BF16` mixed precision with `float32` loss, `tau = 0.025`, `tau_w = 0.0125`, `tau_l_clip = 0.0125`, `lambda_win = 0.5`, `ref_floor = 0.01`, `ema_decay = 0.995`, trained continuously to **35,000 optimizer steps** (~384 epochs).

### Main Benchmark Comparison (500-Prompt PickScore, Base SD1.5 = `0.20744`)

| Method | Peak PickScore (Step) | Max Win Rate vs Base | Final PickScore (Step) | Post-Peak Drop | Steps `≥ 0.2125` | Steps `≥ 0.2120` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SNC-PO v3 (50/50 Half-Clip, Ours)** | **`0.21293`** (`s11k`) | **`81.0%`** (`s11k`) | **`0.21272`** (`s35k`) | **`-0.00021`** | **`18k`** | **`32k`** |
| SNC-PO v1 (Full-Margin Clip) | `0.21300` (`s10k`) | `80.6%` (`s9k`) | `0.21145` (`s27k`) | `-0.00155` | `10k` | `19k` |
| SNC-PO v2 (Sym Winner Clip Ablation) | `0.21227` (`s13k`) | `78.2%` (`s7k`) | `0.21227` (`s13k`) | `0.00000` | `0k` | `8k` |
| Orig Diffusion-DPO (`β = 1500`) | `0.21265` (`s8k`) | `79.6%` (`s6k`) | `0.19429` (`s32k`) | `-0.01836` | `1k` | `5k` |
| Orig Diffusion-DPO (`β = 500`) | `0.21262` (`s4k`) | `80.0%` (`s4k`) | `0.20281` (`s8k`) | `-0.00982` | `1k` | `2k` |
| Orig Diffusion-DPO (`β = 5000`) | `0.21220` (`s16k`) | `76.2%` (`s14k`) | `0.19999` (`s46k`) | `-0.01221` | `0k` | `4k` |
| Winner-SFT (`lr = 3.2e-7`) | `0.21248` (`s3k`) | `73.0%` (`s6k`) | `0.21120` (`s38k`) | `-0.00128` | `0k` | `4k` |
| Base SD1.5 | `0.20744` (`s0`) | `50.0%` | `0.20744` | `0.00000` | — | — |

### Key Highlights
- **New All-Time Win Rate Peak**: `81.0%` vs Base SD1.5 (`t = +16.19`, `s11k`).
- **Zero Long-Horizon Collapse**: Even at **step 35,000**, `SNC-PO v3` (`0.21272`) still exceeds the **peak** of original Diffusion-DPO (`0.21265 @ s8k`) and decisively beats late-stage baselines on paired 500-prompt t-tests:
  - `SNC-PO v3 (s35k)` vs `Orig DPO β=1500 (s32k)`: **`+0.01843` (`t = +31.73`, H2H `94.2%`)**
  - `SNC-PO v3 (s35k)` vs `SNC-PO v1 (s27k)`: **`+0.00127` (`t = +5.57`, H2H `59.2%`)**
  - `SNC-PO v3 (s35k)` vs `Winner-SFT (s35k)`: **`+0.00157` (`t = +4.98`, H2H `57.6%`)**
- **Strict KL Equilibrium**: Across all 35,000 steps, `kl_loser / kl_winner` stayed strictly below `1.0` (`0.965` at `s35k`), `rel_dl` remained negative (`-0.0017`), `loser_clipped_frac` rose smoothly to `71.8%`, and `grad_norm` decayed monotonically (`0.74 → 0.35`).

---

## 4. Comparison with Related Offline DPO Methods (Novelty Summary)

| Method | Pure Offline & Zero RM | Per-Sample `ref_mse(t)` Norm | Blocks Orthogonal Loser Drift (Exact 0 Grad) | No-Sigmoid Self-Stopping | 50/50 Asymmetric Winner-Loser Split |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Diffusion-DPO** (Wallace et al., CVPR'24) | Yes | No | No | No (Sigmoid) | No |
| **D3PO** (Yang et al., CVPR'24) | Trajectory rollouts | No | No | No (Sigmoid) | No |
| **InPO** (Lu et al., CVPR'25) | DDIM inversion | No | No | No (Sigmoid) | No |
| **SPO** (Liang et al., CVPR'25) | No (Step-aware PM) | External scorer | No | No (Sigmoid) | No |
| **MaPO** (Hong et al., AAAI'25) | Yes (ref-free) | No | No | No (Sigmoid) | Prior term only |
| **Diffusion-KTO** (Li et al., NeurIPS'24) | Yes (binary) | No | No | No (Sigmoid) | No |
| **DSPO** (Zhu et al., ICLR'25) | Yes | Fixed $A(t)$ | No | No (Sigmoid) | Implicit reweight |
| **Diffusion-SDPO** (Fu et al., ECCV'26) | Yes | No | Parallel proj. only | No (Sigmoid) | Winner non-degrading |
| **DPOP / IPO / SimPO** (LLM DPO, 2024) | Yes | No | No | IPO only (2-sided) | DPOP guards $\Delta_w > 0$ only |
| **SNC-PO v3 (Ours)** | **Yes** | **Yes (0 extra cost)** | **Yes (dual gate)** | **Yes (two-hinge)** | **Yes (unclipped convex winner)** |

See Section 04 of [`docs/snc_po_v3_report.html`](docs/snc_po_v3_report.html) for the full point-by-point mathematical comparison and references.

---

## 5. Repository Structure

```text
SNC-PO/
├── snc_po/
│   ├── __init__.py
│   ├── loss.py                    # Core float32 SNC-PO loss & diagnostics (`snc_po_loss_and_stats`)
│   └── ema.py                     # Rank-0 float32 ModelEMA with warmup & non-mutating context manager
├── train_snc_po.py                # Standalone multi-GPU SD1.5 SNC-PO v3 trainer (BF16 + AdamW8bit)
├── eval_pickscore.py              # Self-contained 500-prompt DDIM + PickScore_v1 evaluation script
├── scripts/
│   └── launch_sd15_snc_po_v3.sh   # Reproducible 8-GPU accelerate launch script (exact v3 hyperparams)
├── tests/
│   └── test_snc_po.py             # All 8 exact mathematical & EMA invariant unit tests
├── docs/
│   └── snc_po_v3_report.html      # Full interactive technical report & baseline comparison curves
└── requirements.txt
```

---

## 6. Quickstart

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Verify Mathematical & EMA Invariants (CPU, <1s)
```bash
python3 tests/test_snc_po.py
```

### Launch 8-GPU SD1.5 SNC-PO v3 Training
```bash
MODEL_PATH=stable-diffusion-v1-5/stable-diffusion-v1-5 \
DATASET_JSONL=/path/to/pickapic_2926/train.jsonl \
OUTPUT_DIR=outputs/snc_po_v3/checkpoints \
LOGGING_DIR=outputs/snc_po_v3/logs \
bash scripts/launch_sd15_snc_po_v3.sh
```

### Evaluate a Checkpoint on 500 Validation Prompts
```bash
# 1) Score Base SD1.5 once
python3 eval_pickscore.py \
  --base_model stable-diffusion-v1-5/stable-diffusion-v1-5 \
  --prompts /path/to/validation_unique_500.jsonl \
  --output_dir outputs/eval/base

# 2) Score SNC-PO v3 checkpoint with paired Win Rate & t-test vs Base
python3 eval_pickscore.py \
  --base_model stable-diffusion-v1-5/stable-diffusion-v1-5 \
  --unet_dir outputs/snc_po_v3/checkpoints/step-00011000 \
  --prompts /path/to/validation_unique_500.jsonl \
  --base_scores outputs/eval/base/scores.jsonl \
  --output_dir outputs/eval/step-011000
```

---

## 7. Extension to Flow Matching (FLUX.1 / SD3.5)

`snc_po_loss_and_stats` uses `.flatten(1).mean(dim=1)` and is completely agnostic to both architecture (U-Net 4D `(2B, C, H, W)` vs DiT/MMDiT 3D packed tokens `(2B, L, D)`) and parameterization:

- For **Rectified Flow / Flow Matching** ($x_t = (1-t)x_0 + t\epsilon$, target velocity $u^* = \epsilon - x_0$), pass `(v_policy, v_ref, u_target)` directly into `snc_po_loss_and_stats` — `ref_mse(t)` automatically estimates the conditional velocity posterior variance $\frac{1}{D}\operatorname{tr}\operatorname{Cov}(u^*|x_t)$ across $t \in (0, 1)$.
- For 12B **FLUX.1-dev** LoRA training, load a single frozen backbone (`disable_adapter()` for $v_{\mathrm{ref}}$), pass identical `guidance` vectors to policy and reference, keep the 50/50 split $\tau_w = \tau_l^{\mathrm{clip}} = 0.5\tau$, and calibrate $\tau$ (e.g., `0.010–0.020`) to the stronger base model.

---

## 8. Note on Limitations

SNC-PO v3's loser gate (`allow_l = (rel_dl < 0.0125) & (rel_kl_l < 0.0125)`) uses a fixed dimensionless relative threshold calibrated to SD1.5's distribution shift on Pick-a-Pic. When porting to substantially stronger base models, different parameterizations (e.g., Rectified Flow / FLUX), or tasks with much larger/smaller distributional shift, `tau` and `tau_l_clip` should be re-calibrated accordingly.
