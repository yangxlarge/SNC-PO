"""All 8 mathematical & EMA invariant unit tests for SNC-PO (v1, v2, and v3 50/50 half-clip)."""
from __future__ import annotations

from pathlib import Path
import sys

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snc_po import ModelEMA, snc_po_loss_and_stats


def test_math_invariants():
    torch.manual_seed(7)
    B, C, H, W = 4, 4, 8, 8
    tau_l = 0.025
    tau_w = 0.5 * tau_l
    lam_w = 0.5
    ref_floor = 0.01

    noise = torch.randn(B, C, H, W).repeat(2, 1, 1, 1)
    ref = noise + 0.4 * torch.randn(2 * B, C, H, W)
    ew, el = (ref - noise).chunk(2)
    sw = ew.square().mean(dim=(1, 2, 3), keepdim=True).clamp_min(ref_floor)
    sl = el.square().mean(dim=(1, 2, 3), keepdim=True).clamp_min(ref_floor)
    n_el = C * H * W
    exp_gw0 = ((1.0 + lam_w) / B) * (2.0 * ew / (n_el * sw))
    exp_gl0 = (-1.0 / B) * (2.0 * el / (n_el * sl))

    # 1) Step-0 exact value & gradient check
    pol0 = ref.clone().requires_grad_(True)
    loss0, m0, _ = snc_po_loss_and_stats(
        pol0, ref, noise, tau_l=tau_l, tau_w=tau_w, lambda_win=lam_w, ref_floor=ref_floor, tau_l_clip=tau_l
    )
    assert abs(loss0.item() - (tau_l + lam_w * tau_w)) < 1e-6
    assert abs(m0[17].item() - 1.0) < 1e-6 and abs(m0[18].item() - 1.0) < 1e-6 and abs(m0[19].item()) < 1e-6
    loss0.backward()
    gw0, gl0 = pol0.grad.chunk(2)
    assert torch.allclose(gw0, exp_gw0, atol=1e-6, rtol=1e-5)
    assert torch.allclose(gl0, exp_gl0, atol=1e-6, rtol=1e-5)

    # 2) Exact PPO zero-gradient loser clip when rel_dl >= tau_l
    pol_bl = ref.clone()
    pol_bl[B:] = ref[B:] + 0.5 * el
    pol_bl.requires_grad_(True)
    loss_bl, m_bl, _ = snc_po_loss_and_stats(
        pol_bl, ref, noise, tau_l=tau_l, tau_w=tau_w, lambda_win=lam_w, ref_floor=ref_floor, tau_l_clip=tau_l
    )
    loss_bl.backward()
    gw_bl, gl_bl = pol_bl.grad.chunk(2)
    assert gl_bl.abs().max().item() == 0.0 and abs(m_bl[19].item() - 1.0) < 1e-6
    assert abs(m_bl[1].item()) < 1e-6 and gw_bl.abs().max().item() > 0.0

    # 3) Exact PPO zero-gradient loser clip via rel_kl_l >= tau_l even when rel_dl < 0
    pol_ol = ref.clone()
    pol_ol[B:] = ref[B:] - 0.30 * el
    pol_ol.requires_grad_(True)
    loss_ol, _, _ = snc_po_loss_and_stats(
        pol_ol, ref, noise, tau_l=tau_l, tau_w=tau_w, lambda_win=lam_w, ref_floor=ref_floor, tau_l_clip=tau_l
    )
    loss_ol.backward()
    assert pol_ol.grad[B:].abs().max().item() == 0.0

    # 4) Exact self-stopping optimum: both hinges zero -> 0 loss and 0 gradient everywhere
    pol_opt = ref.clone()
    pol_opt[:B] = ref[:B] - 0.10 * ew
    pol_opt[B:] = ref[B:] + 0.02 * el
    pol_opt.requires_grad_(True)
    loss_opt, m_opt, _ = snc_po_loss_and_stats(
        pol_opt, ref, noise, tau_l=tau_l, tau_w=tau_w, lambda_win=lam_w, ref_floor=ref_floor, tau_l_clip=tau_l
    )
    loss_opt.backward()
    assert loss_opt.item() == 0.0 and pol_opt.grad.abs().max().item() == 0.0
    assert m_opt[17].item() == 0.0 and m_opt[18].item() == 0.0

    # 5) Homoscedastic scale invariance across 36x ref_mse(t) range
    ref_hi = noise[:1].repeat(2, 1, 1, 1) + 0.6 * torch.randn(2, C, H, W)
    ref_lo = noise[:1].repeat(2, 1, 1, 1) + 0.1 * torch.randn(2, C, H, W)
    p_hi = ref_hi - 0.005 * (ref_hi - noise[:1].repeat(2, 1, 1, 1))
    p_lo = ref_lo - 0.005 * (ref_lo - noise[:1].repeat(2, 1, 1, 1))
    _, m_hi, _ = snc_po_loss_and_stats(p_hi, ref_hi, noise[:1].repeat(2, 1, 1, 1), tau_l=tau_l, tau_w=tau_w, lambda_win=lam_w, ref_floor=1e-4)
    _, m_lo, _ = snc_po_loss_and_stats(p_lo, ref_lo, noise[:1].repeat(2, 1, 1, 1), tau_l=tau_l, tau_w=tau_w, lambda_win=lam_w, ref_floor=1e-4)
    assert abs(m_hi[12].item() - m_lo[12].item()) < 1e-5

    # 6) ModelEMA update & non-mutating apply_to context manager
    lin = nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        lin.weight.fill_(1.0)
    ema = ModelEMA(lin, decay=0.995, warmup=True)
    with torch.no_grad():
        lin.weight.fill_(2.0)
    d1 = ema.update(lin)
    expected_ema = d1 * 1.0 + (1.0 - d1) * 2.0
    with ema.apply_to(lin):
        assert torch.allclose(lin.weight, torch.full_like(lin.weight, expected_ema), atol=1e-6)
    assert torch.allclose(lin.weight, torch.full_like(lin.weight, 2.0), atol=1e-6)

    # 7) Symmetric clip ablation check (v2 flag)
    pol_sym = ref.clone()
    pol_sym[:B] = ref[:B] - 0.05 * ew
    pol_sym.requires_grad_(True)
    loss_sym, m_sym, _ = snc_po_loss_and_stats(
        pol_sym, ref, noise, tau_l=tau_l, tau_w=tau_w, lambda_win=lam_w, ref_floor=ref_floor,
        symmetric_clip=True, tau_l_clip=tau_l,
    )
    loss_sym.backward()
    assert pol_sym.grad[:B].abs().max().item() == 0.0 and pol_sym.grad[B:].abs().max().item() > 0.0
    assert abs(m_sym[1].item() - (tau_l - tau_w)) < 1e-6 and abs(m_sym[20].item() - 1.0) < 1e-6

    # 8) SNC-PO v3 50/50 split loser half-clip (tau_l_clip = 0.5 * tau_l = tau_w, winner unclipped)
    pol_h1 = ref.clone()
    pol_h1[B:] = ref[B:] + 0.05 * el
    pol_h1.requires_grad_(True)
    loss_h1, m_h1, _ = snc_po_loss_and_stats(
        pol_h1, ref, noise, tau_l=tau_l, tau_w=tau_w, lambda_win=lam_w, ref_floor=ref_floor,
        symmetric_clip=False, tau_l_clip=tau_w,
    )
    loss_h1.backward()
    gw_h1, gl_h1 = pol_h1.grad.chunk(2)
    assert gl_h1.abs().max().item() == 0.0
    assert abs(m_h1[1].item() - tau_w) < 1e-6
    assert torch.allclose(gw_h1, exp_gw0, atol=1e-6, rtol=1e-5)

    pol_h2 = ref.clone()
    pol_h2[:B] = ref[:B] - 0.02 * ew
    pol_h2[B:] = ref[B:] + 0.05 * el
    pol_h2.requires_grad_(True)
    loss_h2, _, _ = snc_po_loss_and_stats(
        pol_h2, ref, noise, tau_l=tau_l, tau_w=tau_w, lambda_win=lam_w, ref_floor=ref_floor,
        symmetric_clip=False, tau_l_clip=tau_w,
    )
    loss_h2.backward()
    assert loss_h2.item() == 0.0 and pol_h2.grad.abs().max().item() == 0.0

    # 9) Flow Matching / FLUX 3D packed token compatibility (2*B, L, D) with v_target = eps - x_0
    L, D = 128, 64
    v_target = torch.randn(2 * B, L, D)
    v_ref = v_target + 0.35 * torch.randn(2 * B, L, D)
    ev_w, ev_l = (v_ref - v_target).chunk(2)
    v_pol = v_ref.clone()
    v_pol[B:] = v_ref[B:] + 0.05 * ev_l  # exceeds 0.0125 loser half-clip
    v_pol.requires_grad_(True)
    loss_fm, m_fm, _ = snc_po_loss_and_stats(
        v_pol, v_ref, v_target, tau_l=tau_l, tau_w=tau_w, lambda_win=lam_w, ref_floor=ref_floor,
        symmetric_clip=False, tau_l_clip=tau_w,
    )
    loss_fm.backward()
    assert v_pol.grad[B:].abs().max().item() == 0.0, "Flow Matching 3D loser half-clip must yield exact 0.0 grad"
    assert v_pol.grad[:B].abs().max().item() > 0.0, "Flow Matching 3D winner grad must remain active"
    assert abs(m_fm[1].item() - tau_w) < 1e-6

    print("ALL 9 SNC-PO mathematical, EMA & Flow Matching (3D/4D) invariants PASSED!")


if __name__ == "__main__":
    test_math_invariants()
