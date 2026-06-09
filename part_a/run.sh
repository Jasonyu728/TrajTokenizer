#!/usr/bin/env bash
# End-to-end Part A tokenizer experiment.
# Usage:
#     bash part_a/run.sh [npz_dir]
#
# If npz_dir is omitted, this script reads NUPLAN_NPZ_DIR. The repository does
# not include nuPlan-derived npz files.

set -e

NPZ_DIR="${1:-${NUPLAN_NPZ_DIR:-./data/npz_dataset}}"
CACHE="${CACHE:-./cache/ego_segments.npz}"

mkdir -p ./cache ./runs ./viz

# 1. 提取 segment 缓存（先用 2000 个文件 sanity check，跑通再加大）
if [ ! -f "$CACHE" ]; then
    python build_cache.py \
        --npz_dir "$NPZ_DIR" \
        --save "$CACHE" \
        --source ego \
        --max_files 2000
fi

# 2. 拟合 K-means baseline
python fit_kmeans.py \
    --cache "$CACHE" \
    --num_codes 1024 \
    --save ./runs/kmeans/kmeans.npz

# 3. 训练 VQ-VAE
python train.py \
    --cache "$CACHE" \
    --quantizer vqvae \
    --num_codes 1024 --emb_dim 64 \
    --epochs 30 \
    --out ./runs/vqvae

# 4. 训练 FSQ（levels=8,8,5,5,5 -> 1000 codes，和 VQ-VAE 接近）
python train.py \
    --cache "$CACHE" \
    --quantizer fsq \
    --levels 8,8,5,5,5 \
    --epochs 30 \
    --out ./runs/fsq

# 5. 统一评测
python evaluate.py \
    --cache "$CACHE" \
    --kmeans ./runs/kmeans/kmeans.npz \
    --ckpt ./runs/vqvae/best.pt \
    --ckpt ./runs/fsq/best.pt \
    --out ./results.txt

# 6. 可视化（FSQ 一份）
python visualize.py --ckpt ./runs/fsq/best.pt \
    --cache "$CACHE" --out_dir ./viz/fsq

echo ""
echo "=========================================="
echo "  done. see ./results.txt and ./viz/"
echo "=========================================="
