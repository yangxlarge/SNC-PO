"""Core SNC-PO (SNR-Normalized Clipped-Contrastive Preference Optimization) loss.

Exact float32 implementation used in SD1.5 Pick-a-Pic run `dlc1rxwky3ec47au` (SNC-PO v3):
  1) Direct float32 drift decomposition `2<delta, ref_err> + ||delta||^2` (no catastrophic cancellation);
  2) Homoscedastic Fisher-Rao posterior-variance scaling `s_t = max(sg(ref_mse), ref_floor)`;
  3) 50/50 PPO/GRPO-style zero-gradient loser half-clip (`tau_l_clip = 0.5 * tau_l`) on both
     `rel_dl` and `rel_kl_l` so even AdamW freezes negative-branch drift once capped;
  4) No-Sigmoid self-stopping two-hinge objective combining contrastive ranking (`tau_l`)
     and an orthogonal strictly convex winner-distribution hinge (`tau_w`, weight `lambda_win`).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def snc_po_loss_and_stats(
    policy: torch.Tensor,
    reference: torch.Tensor,
    noise: torch.Tensor,
    *,
    tau_l: float = 0.025,
    tau_w: float = 0.0125,
    lambda_win: float = 0.5,
    ref_floor: float = 0.01,
    symmetric_clip: bool = False,
    tau_l_clip: float | None = 0.0125,
):
    """Compute SNC-PO loss and exact per-pair diagnostics in float32.

    Supports both DDPM epsilon-prediction `(2*B, C, H, W)` (e.g. SD1.5 / SDXL U-Net) and
    Rectified Flow / Flow Matching velocity-prediction `(2*B, L, D)` or `(2*B, C, H, W)`
    (e.g. FLUX.1 / SD3.5 DiT/MMDiT) by passing `(v_policy, v_ref, noise - x0)`.

    Args:
        policy: Policy predictions stacked as `[winners, losers]` along dim 0 (shape `(2*B, ...)`).
        reference: Frozen reference predictions stacked as `[winners, losers]` (shape `(2*B, ...)`).
        noise: Shared target tensor (`eps` for DDPM, `eps - x_0` for Flow Matching) stacked as `[target_w, target_l]` (shape `(2*B, ...)`).
        tau_l: Target contrastive relative margin (`m* = tau_l`, default `0.025`).
        tau_w: Target winner improvement margin (default `0.0125 = 0.5 * tau_l`).
        lambda_win: Weight on the orthogonal winner-distribution hinge (default `0.5`).
        ref_floor: Numerical floor on `ref_mse(t)` denominator for high-noise stability (default `0.01`).
        symmetric_clip: Optional ablation flag enabling two-sided clip on winners inside `pref_hinge`
            (default `False`; keeping winners unclipped is critical for strong performance).
        tau_l_clip: Upper cap on loser drift `rel_dl` and loser divergence `rel_kl_l`.
            Setting `tau_l_clip = 0.5 * tau_l = 0.0125` (SNC-PO v3) enforces a 50/50 split between
            loser repulsion and convex winner improvement. Defaults to `tau_l` when `None`.

    Returns:
        Tuple `(total_loss, metrics, pair_stats)`:
          - `total_loss`: Scalar differentiable loss tensor.
          - `metrics`: 21-element detached float32 diagnostic vector.
          - `pair_stats`: `(raw_rel_margin, drift_w, drift_l)` per-pair detached tensors.
    """
    policy_f = policy.float()
    reference_f = reference.float()
    noise_f = noise.float()
    delta = policy_f - reference_f
    ref_err = reference_f - noise_f

    # Exact float32 MSEs & direct inner product to avoid catastrophic cancellation of (policy_mse - ref_mse).
    # `.flatten(1).mean(dim=1)` works identically for 4D U-Net latents (2B, C, H, W) and 3D DiT/FLUX tokens (2B, L, D).
    policy_mse = (policy_f - noise_f).square().flatten(1).mean(dim=1)
    ref_mse = ref_err.square().flatten(1).mean(dim=1)
    kl_mse = delta.square().flatten(1).mean(dim=1)
    lin_err = 2.0 * (delta * ref_err).flatten(1).mean(dim=1)
    drift = lin_err + kl_mse

    drift_w, drift_l = drift.chunk(2)
    kl_w, kl_l = kl_mse.chunk(2)
    pol_w, pol_l = policy_mse.detach().chunk(2)
    ref_w, ref_l = ref_mse.detach().chunk(2)

    # Homoscedastic Fisher-Rao posterior-variance scale s_t = max(sg(ref_mse), ref_floor).
    scale_w = ref_w.clamp_min(ref_floor)
    scale_l = ref_l.clamp_min(ref_floor)

    rel_dw = drift_w / scale_w
    rel_dl = drift_l / scale_l
    rel_kl_w = kl_w / scale_w
    rel_kl_l = kl_l / scale_l

    # Exact PPO/GRPO zero-gradient clip on the negative (loser) branch:
    # Once rel_dl >= l_cap OR rel_kl_l >= l_cap, stop loser gradient identically (0.0) so even AdamW freezes.
    # Setting l_cap = 0.5 * tau_l splits the margin target tau_l 50/50 between loser push and convex winner pull.
    l_cap = tau_l if tau_l_clip is None else tau_l_clip
    allow_l = (rel_dl.detach() < l_cap) & (rel_kl_l.detach() < l_cap)
    rel_dl_eff = torch.where(allow_l, rel_dl, rel_dl.detach().clamp(max=l_cap))

    # Optional symmetric two-sided PPO/GRPO clip on the positive (winner) branch inside pref_hinge.
    if symmetric_clip:
        allow_w = rel_dw.detach() > -tau_w
        rel_dw_eff = torch.where(allow_w, rel_dw, rel_dw.detach().clamp(min=-tau_w))
    else:
        allow_w = torch.ones_like(allow_l)
        rel_dw_eff = rel_dw

    # No-Sigmoid self-stopping two-hinge objective:
    # 1) Contrastive ranking hinge (m* == tau_l): stops once winner beats clipped loser by tau_l.
    rel_margin = rel_dl_eff - rel_dw_eff
    pref_loss_vec = F.relu(tau_l - rel_margin)

    # 2) Orthogonal Winner-distribution hinge: stops once winner improves over base by tau_w.
    win_loss_vec = F.relu(tau_w + rel_dw)
    scaled_win_vec = lambda_win * win_loss_vec

    pref_loss = pref_loss_vec.mean()
    win_loss = scaled_win_vec.mean()
    total_loss = pref_loss + win_loss

    with torch.no_grad():
        raw_rel_margin = rel_dl.detach() - rel_dw.detach()
        implicit_acc = (raw_rel_margin > 0).float().mean()
        active_pref = (rel_margin.detach() < tau_l).float().mean()
        active_win = (tau_w + rel_dw.detach() > 0).float().mean()
        loser_clipped = (~allow_l).float().mean()
        winner_clipped = (~allow_w).float().mean()

        metrics = torch.stack((
            total_loss.detach(),
            pref_loss.detach(),
            win_loss.detach(),
            implicit_acc,
            pol_w.mean(),
            pol_l.mean(),
            ref_w.mean(),
            ref_l.mean(),
            kl_w.detach().mean(),
            kl_l.detach().mean(),
            drift_w.detach().mean(),
            drift_l.detach().mean(),
            rel_dw.detach().mean(),
            rel_dl.detach().mean(),
            rel_kl_w.detach().mean(),
            rel_kl_l.detach().mean(),
            raw_rel_margin.mean(),
            active_pref,
            active_win,
            loser_clipped,
            winner_clipped,
        ))
        pair_stats = (raw_rel_margin, drift_w.detach(), drift_l.detach())
    return total_loss, metrics, pair_stats
