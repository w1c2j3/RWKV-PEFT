#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd "$SCRIPT_DIR/.." && pwd)

PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-python}"
fi

MODEL_PATH="${MODEL_PATH:?set MODEL_PATH to the RWKV checkpoint path}"
SFT_JSONL="${SFT_JSONL:?set SFT_JSONL to the strict detection-format jsonl}"
PROJ_DIR="${PROJ_DIR:-$ROOT_DIR/out/sft-detection-lora}"

VOCAB_SIZE="${VOCAB_SIZE:-65536}"
N_LAYER="${N_LAYER:-24}"
N_EMBD="${N_EMBD:-2048}"
CTX_LEN="${CTX_LEN:-2048}"
MICRO_BSZ="${MICRO_BSZ:-1}"
EPOCH_STEPS="${EPOCH_STEPS:-2000}"
EPOCH_COUNT="${EPOCH_COUNT:-1}"
EPOCH_SAVE="${EPOCH_SAVE:-1}"
LR_INIT="${LR_INIT:-1e-5}"
LR_FINAL="${LR_FINAL:-1e-5}"
ACCELERATOR="${ACCELERATOR:-gpu}"
DEVICES="${DEVICES:-1}"
PRECISION="${PRECISION:-bf16}"
STRATEGY="${STRATEGY:-deepspeed_stage_1}"
GRAD_CP="${GRAD_CP:-1}"
MY_TESTING="${MY_TESTING:-x070}"
PEFT="${PEFT:-lora}"
PEFT_CONFIG="${PEFT_CONFIG:-{\"r\":8,\"lora_alpha\":32,\"lora_dropout\":0.05}}"

mkdir -p "$PROJ_DIR"

CMD=(
  "$PYTHON_BIN" "$ROOT_DIR/train.py"
  --load_model "$MODEL_PATH"
  --proj_dir "$PROJ_DIR"
  --data_file "$SFT_JSONL"
  --data_type sft
  --sft_field user assistant
  --sft_split train
  --vocab_size "$VOCAB_SIZE"
  --n_layer "$N_LAYER"
  --n_embd "$N_EMBD"
  --ctx_len "$CTX_LEN"
  --micro_bsz "$MICRO_BSZ"
  --epoch_steps "$EPOCH_STEPS"
  --epoch_count "$EPOCH_COUNT"
  --epoch_begin 0
  --epoch_save "$EPOCH_SAVE"
  --lr_init "$LR_INIT"
  --lr_final "$LR_FINAL"
  --warmup_steps 0
  --beta1 0.9
  --beta2 0.99
  --adam_eps 1e-8
  --accelerator "$ACCELERATOR"
  --devices "$DEVICES"
  --precision "$PRECISION"
  --strategy "$STRATEGY"
  --grad_cp "$GRAD_CP"
  --my_testing "$MY_TESTING"
  --peft "$PEFT"
  --peft_config "$PEFT_CONFIG"
)

printf 'running strict sft:'
printf ' %q' "${CMD[@]}"
printf '\n'
"${CMD[@]}" "$@"
