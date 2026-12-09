#!/usr/bin/env bash
# Reproducible 8-GPU launch script matching SNC-PO v3 (run dlc1rxwky3ec47au)
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-stable-diffusion-v1-5/stable-diffusion-v1-5}"
DATASET_JSONL="${DATASET_JSONL:-data/pickapic_v1_2926/train.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/snc_po_v3/checkpoints}"
LOGGING_DIR="${LOGGING_DIR:-outputs/snc_po_v3/logs}"
NUM_GPUS="${NUM_GPUS:-8}"

accelerate launch \
  --num_processes "${NUM_GPUS}" \
  --num_machines 1 \
  --mixed_precision bf16 \
  --multi_gpu \
  train_snc_po.py \
  --pretrained_model_name_or_path "${MODEL_PATH}" \
  --dataset_config "${DATASET_JSONL}" \
  --output_dir "${OUTPUT_DIR}" \
  --logging_dir "${LOGGING_DIR}" \
  --train_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --learning_rate 3.2e-7 \
  --snc_tau 0.025 \
  --snc_tau_w 0.0125 \
  --snc_tau_l_clip 0.0125 \
  --snc_lambda_win 0.5 \
  --snc_ref_floor 0.01 \
  --ema_decay 0.995 \
  --max_grad_norm 1.0 \
  --warmup_steps 50 \
  --max_train_steps 35000 \
  --save_steps 1000 \
  --seed 771825
