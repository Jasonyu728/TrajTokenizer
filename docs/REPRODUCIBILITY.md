# Reproducibility

## What Is Included

- Source code for trajectory tokenization, token prediction, closed-loop planner
  integration, AR decoder experiments, and token-latent flow experiments.
- Selected result summaries under `experiments/`.
- Lightweight tokenizer visualizations under `assets/tokenizer/`.

## What Is Not Included

- nuPlan data or derived `.npz` files.
- Training caches under `part_a/cache` or `part_b/cache`.
- Model checkpoints such as `.pt`, `.pth`, or `.ckpt`.
- Raw nuPlan simulation outputs such as parquet metric folders.
- Local machine paths.

## Expected Data Format

The scripts expect nuPlan-derived `.npz` samples. The most important fields are:

- `ego_agent_future`: future ego trajectory, at least `(80, 3)`.
- `ego_current_state`: current ego state, shape `(10,)`.
- `neighbor_agents_past`: neighbor history.
- `lanes`, `route_lanes`: map and route polylines.
- `static_objects`, `lanes_speed_limit`, `lanes_has_speed_limit`: required by
  the DP encoder variant.

## Core Commands

Tokenizer:

```bash
python part_a/build_cache.py \
  --npz_dir /path/to/npz_dataset \
  --save part_a/cache/ego_segments.npz \
  --source ego \
  --max_files 50000

python part_a/train.py \
  --cache part_a/cache/ego_segments.npz \
  --quantizer vqvae \
  --num_codes 2048 \
  --emb_dim 128 \
  --out part_a/runs/vqvae_huge_k2048
```

Shared prediction dataset:

```bash
python part_b/build_dataset.py \
  --npz_dir /path/to/npz_dataset \
  --tokenizer_ckpt /path/to/vqvae_huge_k2048/best.pt \
  --save part_b/cache/dataset.npz \
  --max_files 50000
```

Main token predictor:

```bash
python part_b/task4_dp_encoder/train.py \
  --cache part_b/cache/dataset.npz \
  --tokenizer_ckpt /path/to/vqvae_huge_k2048/best.pt \
  --epochs 30 \
  --batch_size 64 \
  --head_type seq \
  --future_layers 2 \
  --out part_b/task4_dp_encoder/runs/seq_head
```

Closed-loop simulation:

```bash
export NUPLAN_DEVKIT_ROOT=/path/to/nuplan-devkit
export NUPLAN_DATA_ROOT=/path/to/nuplan/dataset
export NUPLAN_MAPS_ROOT=/path/to/nuplan/dataset/maps
export NUPLAN_EXP_ROOT=/path/to/nuplan/exp
export DP_ROOT=/path/to/Diffusion-Planner
export DP_ARGS_FILE=/path/to/diffusion_planner/training/args.json
export PREDICTOR_CKPT=/path/to/token_predictor.pt
export TOKENIZER_CKPT=/path/to/vqvae_tokenizer.pt

SPLIT=val14 bash part_b/task5_sim/run_sim.sh
```

## Notes

- The closed-loop planner reuses DiffusionPlanner's DataProcessor and nuPlan
  integration conventions. You need a compatible local DiffusionPlanner checkout.
- Larger splits such as `val50` and `val100` should be used before making strong
  planner-performance claims.
- Checkpoints should be distributed separately, for example through GitHub
  Releases or Hugging Face, after license and data-policy checks.
