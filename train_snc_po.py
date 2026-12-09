"""Full U-Net SD1.5 SNC-PO (SNR-Normalized Clipped-Contrastive Preference Optimization) trainer.

Standalone, reproducible implementation of the `SNC-PO v3` (50/50 loser half-clip) training recipe
evaluated on SD1.5 + Pick-a-Pic v1 (2,926 audited human preference pairs, zero reward model):
  1) Exact float32 posterior-variance (`ref_mse(t)`) homoscedastic normalization across timesteps;
  2) 50/50 PPO/GRPO-style zero-gradient clip on the loser branch (`tau_l_clip = 0.5 * tau_l = 0.0125`);
  3) No-Sigmoid self-stopping two-hinge objective (contrastive ranking + orthogonal convex winner hinge);
  4) Online float32 EMA weights on rank 0 (`decay = 0.995` with diffusers warmup) for checkpointing & eval.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
from itertools import count, islice
import json
import math
from pathlib import Path

from accelerate import Accelerator
from accelerate.utils import set_seed
import bitsandbytes as bnb
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from diffusers.optimization import get_scheduler
from PIL import Image, ImageOps
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from torchvision.transforms.functional import pil_to_tensor
from tqdm import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

from snc_po import ModelEMA, snc_po_loss_and_stats


class PreferencePairs(Dataset):
    """JSONL pairwise preference dataset (`{"caption", "preferred", "rejected"}`)."""

    def __init__(
        self,
        manifest: Path,
        tokenizer: CLIPTokenizer,
        *,
        verify_manifest_hash: bool = False,
        truncate_captions: bool = False,
    ):
        raw = manifest.read_bytes()
        if verify_manifest_hash:
            summary_path = manifest.with_name("summary.json")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if sha256(raw).hexdigest() != summary["train_manifest_sha256"]:
                raise ValueError("Frozen preference manifest checksum mismatch")
        self.base_dir = manifest.parent
        self.rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        if not self.rows:
            raise ValueError(f"Empty preference manifest: {manifest}")
        ids = tokenizer(
            [r["caption"] for r in self.rows],
            padding="max_length",
            truncation=truncate_captions,
            return_tensors="pt",
        ).input_ids
        if ids.shape != (len(self.rows), tokenizer.model_max_length):
            raise ValueError(
                f"Expected tokenized shape {(len(self.rows), tokenizer.model_max_length)}, got {tuple(ids.shape)}. "
                "Pass --truncate_captions if captions exceed 77 CLIP tokens."
            )
        self.tokens = ids

    def __len__(self) -> int:
        return len(self.rows)

    def _resolve(self, p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else (self.base_dir / path)

    def __getitem__(self, index: int):
        row = self.rows[index]
        pixels = []
        for field in ("preferred", "rejected"):
            with Image.open(self._resolve(row[field])) as image:
                rgb = image.convert("RGB")
                if rgb.size != (512, 512):
                    rgb = ImageOps.fit(rgb, (512, 512), Image.Resampling.BICUBIC)
                pixels.append(pil_to_tensor(rgb))
        return torch.stack(pixels), self.tokens[index]


@dataclass
class FrozenModels:
    vae: AutoencoderKL
    clip: CLIPTextModel
    reference: UNet2DConditionModel
    noise_scheduler: DDPMScheduler

    @torch.no_grad()
    def training_batch(self, images: torch.Tensor, tokens: torch.Tensor, *, min_timestep: int = 0):
        # Stack [winners, losers] sharing identical noise, timestep, and text conditioning per pair.
        pixels = torch.cat(images.unbind(dim=1)).float().div_(127.5).sub_(1.0)
        latents = self.vae.encode(pixels).latent_dist.sample() * self.vae.config.scaling_factor
        count_pairs = tokens.shape[0]
        noise = torch.randn_like(latents[:count_pairs]).repeat(2, 1, 1, 1)
        steps = torch.randint(
            min_timestep,
            self.noise_scheduler.config.num_train_timesteps,
            (count_pairs,),
            device=latents.device,
        ).repeat(2)
        noisy_latents = self.noise_scheduler.add_noise(latents, noise, steps)
        text = self.clip(tokens)[0].repeat(2, 1, 1)
        return (noisy_latents, steps, text), noise


def save_unet_checkpoint(
    output_dir: Path,
    accelerator: Accelerator,
    unet: torch.nn.Module,
    step: int,
    ema: ModelEMA | None = None,
) -> Path:
    """Save U-Net weights in standard Diffusers safetensors format (EMA weights when enabled)."""
    ckpt_dir = output_dir / f"step-{step:08d}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    raw_unet = accelerator.unwrap_model(unet)
    if ema is not None:
        with ema.apply_to(raw_unet):
            raw_unet.save_pretrained(ckpt_dir, safe_serialization=True)
    else:
        raw_unet.save_pretrained(ckpt_dir, safe_serialization=True)
    print(f"Saved U-Net checkpoint: {ckpt_dir} ({'EMA' if ema is not None else 'live'})", flush=True)
    return ckpt_dir


def train(args: argparse.Namespace):
    tau_w = args.snc_tau_w if args.snc_tau_w is not None else 0.5 * args.snc_tau
    tau_l_clip = args.snc_tau_l_clip if args.snc_tau_l_clip is not None else 0.5 * args.snc_tau

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision="bf16",
        log_with="tensorboard",
        project_dir=str(args.logging_dir),
        step_scheduler_with_optimizer=False,
    )
    set_seed(args.seed, device_specific=True)
    device = accelerator.device
    if device.type != "cuda" or not torch.cuda.is_bf16_supported():
        raise ValueError("SD1.5 SNC-PO requires a BF16-capable CUDA device")

    load_kwargs = {"local_files_only": args.local_files_only}
    tokenizer = CLIPTokenizer.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="tokenizer", **load_kwargs
    )
    pairs = PreferencePairs(
        args.dataset_config,
        tokenizer,
        verify_manifest_hash=args.verify_manifest_hash,
        truncate_captions=args.truncate_captions,
    )
    sampler = DistributedSampler(
        pairs, accelerator.num_processes, accelerator.process_index, seed=args.seed, drop_last=True
    )
    loader = DataLoader(
        pairs,
        sampler=sampler,
        batch_size=args.train_batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    accumulation = args.gradient_accumulation_steps
    updates_per_epoch = len(loader) // accumulation
    if not updates_per_epoch:
        raise ValueError("Too few preference pairs for one global batch")
    total = args.max_train_steps
    epochs = math.ceil(total / updates_per_epoch) if total is not None else "unlimited"

    def load(cls, component, **extra):
        return cls.from_pretrained(
            args.pretrained_model_name_or_path, subfolder=component, **load_kwargs, **extra
        )

    noise_scheduler = load(DDPMScheduler, "scheduler")
    timestep_count = noise_scheduler.config.num_train_timesteps
    if noise_scheduler.config.prediction_type != "epsilon":
        raise ValueError("Expected epsilon prediction schedule (SD1.5)")

    policy = load(UNet2DConditionModel, "unet", use_safetensors=True)
    policy.enable_gradient_checkpointing()
    frozen = FrozenModels(
        vae=load(AutoencoderKL, "vae", use_safetensors=True).requires_grad_(False).eval().to(device),
        clip=load(CLIPTextModel, "text_encoder", use_safetensors=True).requires_grad_(False).eval().to(device),
        reference=load(UNet2DConditionModel, "unet", use_safetensors=True).requires_grad_(False).eval().to(device),
        noise_scheduler=noise_scheduler,
    )

    if args.use_8bit_adam:
        optimizer = bnb.optim.AdamW8bit(policy.parameters(), lr=args.learning_rate, weight_decay=0.01)
    else:
        optimizer = torch.optim.AdamW(policy.parameters(), lr=args.learning_rate, weight_decay=0.01)
    scheduler = get_scheduler("constant_with_warmup", optimizer, num_warmup_steps=args.warmup_steps)
    policy, optimizer, scheduler = accelerator.prepare(policy, optimizer, scheduler)

    ema = None
    if args.ema_decay > 0.0 and accelerator.is_main_process:
        ema = ModelEMA(accelerator.unwrap_model(policy), decay=args.ema_decay, warmup=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.logging_dir.mkdir(parents=True, exist_ok=True)

    accelerator.init_trackers(
        "snc-po",
        config={
            "method": "snc-po-v3",
            "snc_tau": args.snc_tau,
            "snc_tau_w": tau_w,
            "snc_tau_l_clip": tau_l_clip,
            "snc_lambda_win": args.snc_lambda_win,
            "snc_ref_floor": args.snc_ref_floor,
            "ema_decay": args.ema_decay,
            "symmetric_clip": bool(args.symmetric_clip),
            "learning_rate": args.learning_rate,
            "training_pairs": len(pairs),
            "global_batch_pairs": accelerator.num_processes * args.train_batch_size * accumulation,
            "max_steps": total if total is not None else "unlimited",
            "seed": args.seed,
        },
    )
    accelerator.print(
        f"SNC-PO v3 | tau_l={args.snc_tau}, tau_w={tau_w}, tau_l_clip={tau_l_clip}, "
        f"lambda_win={args.snc_lambda_win}, ref_floor={args.snc_ref_floor}, ema={args.ema_decay}\n"
        f"Pairs={len(pairs)} | Epochs={epochs} | Global batch={accelerator.num_processes * args.train_batch_size * accumulation} "
        f"| LR={args.learning_rate} | Grad clip={args.max_grad_norm}",
        flush=True,
    )

    progress = tqdm(total=total, initial=0, desc="steps", disable=not accelerator.is_main_process)
    step = 0
    metrics = torch.zeros(21, device=device)
    t1, t2 = timestep_count // 3, (2 * timestep_count) // 3
    timestep_ranges = ((0, t1 - 1), (t1, t2 - 1), (t2, timestep_count - 1))
    timestep_metrics = torch.zeros((len(timestep_ranges), 4), device=device)
    last_grad_norm = 0.0

    for epoch in count(1):
        sampler.set_epoch(epoch - 1)
        policy.train()
        batches = islice(loader, 0, updates_per_epoch * accumulation)
        for images, tokens in batches:
            with accelerator.accumulate(policy):
                images = images.to(device, non_blocking=True)
                tokens = tokens.to(device, non_blocking=True)
                with accelerator.autocast():
                    features, noise = frozen.training_batch(images, tokens, min_timestep=args.min_timestep)
                    with torch.no_grad():
                        reference = frozen.reference(*features).sample
                    prediction = policy(*features).sample
                loss, m_vec, pair_stats = snc_po_loss_and_stats(
                    prediction,
                    reference,
                    noise,
                    tau_l=args.snc_tau,
                    tau_w=tau_w,
                    lambda_win=args.snc_lambda_win,
                    ref_floor=args.snc_ref_floor,
                    symmetric_clip=args.symmetric_clip,
                    tau_l_clip=tau_l_clip,
                )
                accelerator.backward(loss)
                metrics += m_vec
                pair_margin, pair_w_drift, pair_l_drift = pair_stats
                steps_pair = features[1][: pair_margin.numel()]
                groups = torch.stack(
                    [(steps_pair >= lo) & (steps_pair <= hi) for lo, hi in timestep_ranges]
                ).float()
                timestep_metrics[:, 0] += (groups * pair_margin).sum(dim=1)
                timestep_metrics[:, 1] += (groups * pair_w_drift).sum(dim=1)
                timestep_metrics[:, 2] += (groups * pair_l_drift).sum(dim=1)
                timestep_metrics[:, 3] += groups.sum(dim=1)

                if accelerator.sync_gradients:
                    gn = accelerator.clip_grad_norm_(policy.parameters(), args.max_grad_norm)
                    last_grad_norm = float(gn.item()) if torch.is_tensor(gn) else float(gn)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    if ema is not None:
                        ema.update(accelerator.unwrap_model(policy))

            if not accelerator.sync_gradients:
                continue
            step += 1
            (
                total_loss_v, pref_loss_v, win_loss_v, acc_v,
                w_mse, l_mse, ref_w_mse, ref_l_mse,
                kl_w, kl_l, w_drift, l_drift,
                rel_dw, rel_dl, rel_kl_w, rel_kl_l,
                raw_rel_margin, active_pref, active_win, loser_clipped, winner_clipped,
            ) = (accelerator.reduce(metrics, reduction="mean") / accumulation).tolist()
            if not math.isfinite(total_loss_v):
                raise RuntimeError(f"Non-finite SNC-PO loss at step {step}")
            metrics.zero_()

            logs = {
                "dpo/loss": total_loss_v,
                "dpo/pref_loss": pref_loss_v,
                "dpo/manifold_loss": win_loss_v,
                "dpo/implicit_accuracy": acc_v,
                "dpo/winner_mse": w_mse,
                "dpo/loser_mse": l_mse,
                "dpo/ref_winner_mse": ref_w_mse,
                "dpo/ref_loser_mse": ref_l_mse,
                "dpo/winner_mse_drift": w_drift,
                "dpo/loser_mse_drift": l_drift,
                "dpo/kl_winner": kl_w,
                "dpo/kl_loser": kl_l,
                "dpo/kl_ratio": kl_l / max(kl_w, 1e-12),
                "dpo/linear_margin": raw_rel_margin,
                "lr/unet": scheduler.get_last_lr()[0],
                "snc/rel_dw": rel_dw,
                "snc/rel_dl": rel_dl,
                "snc/rel_kl_w": rel_kl_w,
                "snc/rel_kl_l": rel_kl_l,
                "snc/active_pref_frac": active_pref,
                "snc/active_win_frac": active_win,
                "snc/loser_clipped_frac": loser_clipped,
                "snc/winner_clipped_frac": winner_clipped,
                "snc/grad_norm": last_grad_norm,
            }
            totals = accelerator.reduce(timestep_metrics, reduction="sum").tolist()
            for (lo, hi), (m_sum, wd_sum, ld_sum, cnt) in zip(timestep_ranges, totals):
                if cnt:
                    logs[f"dpo/margin_t{lo}_{hi}"] = m_sum / cnt
                    logs[f"dpo/winner_drift_t{lo}_{hi}"] = wd_sum / cnt
                    logs[f"dpo/loser_drift_t{lo}_{hi}"] = ld_sum / cnt
            timestep_metrics.zero_()

            accelerator.log(logs, step=step)
            progress.update()
            progress.set_postfix(
                loss=f"{total_loss_v:.5f}",
                acc=f"{acc_v:.3f}",
                clip=f"{loser_clipped:.2f}",
                act_p=f"{active_pref:.2f}",
                act_w=f"{active_win:.2f}",
                gn=f"{last_grad_norm:.2f}",
            )

            if step % args.save_steps == 0 or step == total:
                accelerator.wait_for_everyone()
                if accelerator.is_main_process:
                    save_unet_checkpoint(args.output_dir, accelerator, policy, step, ema=ema)
                accelerator.wait_for_everyone()
            if step == total:
                progress.close()
                accelerator.end_training()
                return


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretrained_model_name_or_path", required=True,
                        help="Path or HF Hub ID for Stable Diffusion v1.5 (e.g. stable-diffusion-v1-5/stable-diffusion-v1-5).")
    parser.add_argument("--dataset_config", type=Path, required=True,
                        help="JSONL manifest with `caption`, `preferred`, and `rejected` image paths.")
    parser.add_argument("--output_dir", type=Path, required=True, help="Directory to save U-Net checkpoints.")
    parser.add_argument("--logging_dir", type=Path, required=True, help="TensorBoard logging directory.")
    parser.add_argument("--learning_rate", type=float, default=3.2e-7)
    parser.add_argument("--snc_tau", type=float, default=0.025,
                        help="Target contrastive relative margin tau_l (default 0.025).")
    parser.add_argument("--snc_tau_w", type=float, default=0.0125,
                        help="Target winner relative improvement tau_w (default 0.0125 = 0.5 * tau_l).")
    parser.add_argument("--snc_tau_l_clip", type=float, default=0.0125,
                        help="Loser clip cap on rel_dl & rel_kl_l (default 0.0125 = 0.5 * tau_l for 50/50 split).")
    parser.add_argument("--snc_lambda_win", type=float, default=0.5,
                        help="Weight on the orthogonal winner-distribution hinge (default 0.5).")
    parser.add_argument("--snc_ref_floor", type=float, default=0.01,
                        help="Numerical floor on ref_mse(t) denominator (default 0.01).")
    parser.add_argument("--ema_decay", type=float, default=0.995,
                        help="Online float32 EMA decay for saved checkpoints (0 disables EMA).")
    parser.add_argument("--symmetric_clip", action="store_true",
                        help="Ablation flag: clip winner branch inside pref_hinge (default False).")
    parser.add_argument("--train_batch_size", type=int, default=1, help="Pairs per GPU per micro-step.")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--min_timestep", type=int, default=0)
    parser.add_argument("--warmup_steps", type=int, default=50)
    parser.add_argument("--max_train_steps", type=int, default=35000,
                        help="Total optimizer steps (omit or pass --max_train_steps 0 for unlimited).")
    parser.add_argument("--save_steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=771825)
    parser.add_argument("--no_8bit_adam", dest="use_8bit_adam", action="store_false", default=True)
    parser.add_argument("--verify_manifest_hash", action="store_true",
                        help="Verify dataset SHA-256 against sibling summary.json.")
    parser.add_argument("--truncate_captions", action="store_true",
                        help="Truncate captions longer than 77 CLIP tokens.")
    parser.add_argument("--local_files_only", action="store_true",
                        help="Load HuggingFace weights strictly from local cache.")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    if args.max_train_steps == 0:
        args.max_train_steps = None
    if args.max_train_steps is not None and args.max_train_steps < 1:
        raise SystemExit("--max_train_steps must be >= 1 (or 0 for unlimited)")
    if not (math.isfinite(args.snc_tau) and args.snc_tau > 0):
        raise SystemExit("--snc_tau must be finite and positive")
    if args.snc_tau_w is not None and not (math.isfinite(args.snc_tau_w) and args.snc_tau_w >= 0):
        raise SystemExit("--snc_tau_w must be finite and non-negative")
    if args.snc_tau_l_clip is not None and not (math.isfinite(args.snc_tau_l_clip) and args.snc_tau_l_clip > 0):
        raise SystemExit("--snc_tau_l_clip must be finite and positive")
    if not (math.isfinite(args.snc_lambda_win) and args.snc_lambda_win >= 0):
        raise SystemExit("--snc_lambda_win must be finite and non-negative")
    if not (math.isfinite(args.snc_ref_floor) and args.snc_ref_floor > 0):
        raise SystemExit("--snc_ref_floor must be finite and positive")
    if not (math.isfinite(args.ema_decay) and 0.0 <= args.ema_decay < 1.0):
        raise SystemExit("--ema_decay must be in [0, 1)")
    train(args)
