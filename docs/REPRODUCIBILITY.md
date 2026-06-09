# 复现说明

## 仓库包含什么

- 轨迹 tokenization、token prediction、closed-loop planner 接入、AR decoder
  实验和 token-latent flow 实验的源码。
- `experiments/` 下的精选结果摘要。
- `assets/tokenizer/` 下的轻量级 tokenizer 可视化。

## 仓库不包含什么

- nuPlan 原始数据或由 nuPlan 派生出的 `.npz` 文件。
- `part_a/cache` 或 `part_b/cache` 下的训练 cache。
- `.pt`、`.pth`、`.ckpt` 等模型 checkpoint。
- parquet metric 文件夹等原始 nuPlan 仿真输出。
- 本机绝对路径。

## 期望的数据格式

脚本期望读取由 nuPlan 预处理得到的 `.npz` 样本。最重要的字段包括：

- `ego_agent_future`：未来 ego 轨迹，至少为 `(80, 3)`。
- `ego_current_state`：当前 ego 状态，shape 为 `(10,)`。
- `neighbor_agents_past`：周围车辆历史信息。
- `lanes`、`route_lanes`：地图和 route polyline。
- `static_objects`、`lanes_speed_limit`、`lanes_has_speed_limit`：DP encoder
  版本需要的额外字段。

## 核心命令

Tokenizer：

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

构建共享的 token prediction 数据集：

```bash
python part_b/build_dataset.py \
  --npz_dir /path/to/npz_dataset \
  --tokenizer_ckpt /path/to/vqvae_huge_k2048/best.pt \
  --save part_b/cache/dataset.npz \
  --max_files 50000
```

训练主线 token predictor：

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

Closed-loop 仿真：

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

## 注意事项

- Closed-loop planner 复用了 DiffusionPlanner 的 DataProcessor 和 nuPlan 接入方式，
  因此需要本地有兼容的 DiffusionPlanner checkout。
- 在做强 planner 性能结论之前，应使用 `val50`、`val100` 等更大 split 进行验证。
- Checkpoint 应在完成 license 和数据政策检查后单独分发，例如通过 GitHub
  Releases 或 Hugging Face。
