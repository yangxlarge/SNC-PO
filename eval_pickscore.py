"""Standalone 500-prompt PickScore evaluation script for SD1.5 SNC-PO checkpoints.

Exact evaluation protocol used in our experiments:
  - Split: 500 unique validation prompts from Pick-a-Pic v2 (`validation_unique`, 0 overlap with train)
  - Sampler: DDIM, 50 inference steps, CFG = 7.5, eta = 0.0, 512x512, fixed per-prompt seeds
  - Scorer: `yuvalkirstain/PickScore_v1` with `laion/CLIP-ViT-H-14-laion2B-s32B-b79K` processor
  - Metrics: Mean PickScore cosine similarity, paired delta vs Base SD1.5, Win Rate, paired t-statistic
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics

from diffusers import DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from PIL import Image
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor


def load_prompts(manifest: Path) -> list[dict]:
    return [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]


@torch.inference_mode()
def generate_images(
    base_model: str,
    unet_dir: Path | None,
    prompts: list[dict],
    out_dir: Path,
    *,
    device: str = "cuda:0",
    batch_size: int = 8,
    steps: int = 50,
    cfg: float = 7.5,
):
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    pending = [r for r in prompts if not (img_dir / f"{r['image_uid']}.png").is_file()]
    if not pending:
        return

    pipe = StableDiffusionPipeline.from_pretrained(
        base_model, torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False
    )
    if unet_dir is not None:
        pipe.unet = UNet2DConditionModel.from_pretrained(unet_dir, torch_dtype=torch.float16)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    for start in tqdm(range(0, len(pending), batch_size), desc="Generating"):
        batch = pending[start : start + batch_size]
        gens = [torch.Generator(device=device).manual_seed(int(r["seed"])) for r in batch]
        images = pipe(
            [r["caption"] for r in batch],
            height=512,
            width=512,
            num_inference_steps=steps,
            guidance_scale=cfg,
            eta=0.0,
            generator=gens,
        ).images
        for row, img in zip(batch, images, strict=True):
            img.save(img_dir / f"{row['image_uid']}.png")

    del pipe
    torch.cuda.empty_cache()


@torch.inference_mode()
def score_pickscore(
    prompts: list[dict],
    out_dir: Path,
    *,
    processor_id: str = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
    model_id: str = "yuvalkirstain/PickScore_v1",
    device: str = "cuda:0",
    batch_size: int = 16,
) -> list[dict]:
    processor = AutoProcessor.from_pretrained(processor_id)
    model = AutoModel.from_pretrained(model_id).eval().to(device)
    img_dir = out_dir / "images"
    records = []

    for start in tqdm(range(0, len(prompts), batch_size), desc="Scoring PickScore"):
        batch = prompts[start : start + batch_size]
        images = [Image.open(img_dir / f"{r['image_uid']}.png").convert("RGB") for r in batch]
        captions = [r["caption"] for r in batch]
        img_in = processor(images=images, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
        txt_in = processor(text=captions, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
        img_emb = model.get_image_features(**img_in)
        img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
        txt_emb = model.get_text_features(**txt_in)
        txt_emb = txt_emb / txt_emb.norm(dim=-1, keepdim=True)
        cos = (img_emb * txt_emb).sum(dim=-1).float().cpu().tolist()
        for r, s in zip(batch, cos, strict=True):
            records.append({**r, "pickscore": s})

    del processor, model
    torch.cuda.empty_cache()
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base_model", required=True, help="Base SD1.5 model path or HF repo ID.")
    p.add_argument("--unet_dir", type=Path, default=None, help="Fine-tuned U-Net checkpoint dir (omit for base).")
    p.add_argument("--prompts", type=Path, required=True, help="JSONL with image_uid, caption, seed.")
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--base_scores", type=Path, default=None, help="Optional base scores.jsonl for paired Win Rate & t-stat.")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch_size", type=int, default=8)
    args = p.parse_args()

    prompts = load_prompts(args.prompts)
    generate_images(args.base_model, args.unet_dir, prompts, args.output_dir, device=args.device, batch_size=args.batch_size)
    records = score_pickscore(prompts, args.output_dir, device=args.device)
    mean_ps = statistics.fmean(r["pickscore"] for r in records)
    summary = {"prompts": len(records), "mean_pickscore_cosine": mean_ps}

    if args.base_scores and args.base_scores.is_file():
        base_map = {r["image_uid"]: r["pickscore"] for r in load_prompts(args.base_scores)}
        diffs = [r["pickscore"] - base_map[r["image_uid"]] for r in records]
        mean_d = statistics.fmean(diffs)
        std_d = statistics.stdev(diffs)
        t_stat = mean_d / (std_d / math.sqrt(len(diffs)))
        wr = sum(1 for d in diffs if d > 0) / len(diffs)
        summary["vs_base"] = {"mean_delta": mean_d, "win_rate": wr, "paired_t": t_stat}

    (args.output_dir / "scores.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8"
    )
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
