#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

CACHE="${CACHE:-part_b/cache/dataset.npz}"
CKPT="${CKPT:-part_b/task6_ar_decoder/runs/ar_rollstate_ddp/best.pt}"
TOKENIZER_CKPT="${TOKENIZER_CKPT:-part_a/runs/vqvae_huge_k2048/best.pt}"
OUT_DIR="${OUT_DIR:-$(dirname "$CKPT")}"

VAL_RATIO="${VAL_RATIO:-0.1}"
SEED="${SEED:-0}"
BATCH_SIZE="${BATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-2}"
DEVICE="${DEVICE:-cuda}"
BEAMS="${BEAMS:-1 4}"
ORACLE_BEAM="${ORACLE_BEAM:-0}"
AMP="${AMP:-false}"
SKIP_TF="${SKIP_TF:-false}"

if [ ! -f "$CACHE" ]; then
    echo "[eval_rollstate] missing cache: $CACHE" >&2
    exit 2
fi
if [ ! -f "$CKPT" ]; then
    echo "[eval_rollstate] missing ckpt: $CKPT" >&2
    exit 2
fi
if [ ! -f "$TOKENIZER_CKPT" ]; then
    echo "[eval_rollstate] missing tokenizer ckpt: $TOKENIZER_CKPT" >&2
    exit 2
fi

mkdir -p "$OUT_DIR"

echo "[eval_rollstate] cache          : $CACHE"
echo "[eval_rollstate] ckpt           : $CKPT"
echo "[eval_rollstate] tokenizer_ckpt : $TOKENIZER_CKPT"
echo "[eval_rollstate] out_dir        : $OUT_DIR"
echo "[eval_rollstate] beams          : $BEAMS"
echo "[eval_rollstate] oracle_beam    : $ORACLE_BEAM"
echo "[eval_rollstate] device         : $DEVICE"
echo "[eval_rollstate] amp            : $AMP"
echo "[eval_rollstate] skip_tf        : $SKIP_TF"

EXTRA_ARGS=()
if [ "$AMP" = "true" ]; then
    EXTRA_ARGS+=(--amp)
fi
if [ "$SKIP_TF" = "true" ]; then
    EXTRA_ARGS+=(--skip_teacher_forcing)
fi

for BEAM in $BEAMS; do
    if [ "$BEAM" -le 1 ]; then
        NAME="greedy"
    else
        NAME="beam${BEAM}"
    fi
    OUT="$OUT_DIR/eval_${NAME}.json"
    echo
    echo "[eval_rollstate] running $NAME -> $OUT"
    python part_b/task6_ar_decoder/eval.py \
        --cache "$CACHE" \
        --ckpt "$CKPT" \
        --tokenizer_ckpt "$TOKENIZER_CKPT" \
        --beam_size "$BEAM" \
        --oracle_beam_size "$ORACLE_BEAM" \
        --val_ratio "$VAL_RATIO" \
        --seed "$SEED" \
        --batch_size "$BATCH_SIZE" \
        --num_workers "$NUM_WORKERS" \
        --device "$DEVICE" \
        "${EXTRA_ARGS[@]}" \
        --out "$OUT"
done
