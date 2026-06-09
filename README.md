# TrajTokenizer

面向自动驾驶规划的离散轨迹 tokenization 与 token-based planning 原型项目。

TrajTokenizer 的目标是把长时域 ego 未来轨迹离散成可解释的 trajectory
tokens，再根据 nuPlan 场景上下文预测未来 token 序列，并将 token 候选解码成
闭环仿真中的可执行轨迹。

```text
nuPlan 场景上下文
  -> 轨迹 tokenizer
  -> one-shot token predictor
  -> 解码得到候选轨迹
  -> route / safety / comfort rerank
  -> 最终规划轨迹
```

## 项目亮点

- Rolling-reference trajectory tokenizer：将 8 秒、10 Hz 的未来轨迹表示成
  16 个局部运动 token。每个 token 覆盖 0.5 秒，并存储局部坐标系下的
  `(dx, dy, dheading)` 运动。
- VQ-VAE trajectory vocabulary：当前最佳 tokenizer 使用 2048 个 code，在
  tokenizer 重构评测上达到 ADE 0.140 m、FDE 0.285 m、97.0% code
  utilization、perplexity 1295.1。
- One-shot token planner：复用 DiffusionPlanner 风格的 scene encoder，但将
  diffusion decoder 替换为一次 forward 输出 16 个未来 token 的 prediction
  head。
- Closed-loop candidate selection：将 token logits 展开成候选轨迹，并结合模型
  概率、路线前进量、路线偏离、安全代理指标和平滑性代理指标进行 trajectory-level
  rerank。
- nuPlan closed-loop prototype：当前最均衡的开发集结果为 `0602_relaxed_v9`，
  在 `val14` 上达到 Score 86.63、Drivable 100.00、Comfort 91.67、
  Progress 87.45、Making Progress 100.00。

这个仓库是整理后的 public-clean 版本：不包含数据集、cache、checkpoint、parquet
仿真输出，也不包含本机绝对路径。

## 目录结构

```text
.
|-- models.py                         # K-means, VQ-VAE, FSQ tokenizer 实现
|-- segments.py                       # rolling-reference segment 编码/解码
|-- part_a/                           # tokenizer 训练与评测
|-- part_b/
|   |-- build_dataset.py              # 统一构建 token prediction 数据 cache
|   |-- task1_history_only/           # ego history baseline
|   |-- task2_with_neighbor/          # 加入周车信息的 baseline
|   |-- task3_with_map/               # 加入地图与路线信息的 baseline
|   |-- task4_dp_encoder/             # 主线 one-shot token predictor
|   |-- task5_sim/                    # nuPlan TokenPlanner 闭环仿真接入
|   |-- task6_ar_decoder/             # 探索性 autoregressive decoder
|   `-- task7_token_flow/             # 探索性 token-latent flow
|-- experiments/                      # 精选实验结果
|-- assets/tokenizer/                 # tokenizer 可视化
`-- docs/                             # 结果、复现说明、路线图
```

## 结果概览

Tokenizer 重构结果：

| Tokenizer | ADE (m) | FDE (m) | Code 利用率 | Perplexity |
|---|---:|---:|---:|---:|
| VQ-VAE huge k2048 | 0.1403 | 0.2852 | 0.970 | 1295.1 |

nuPlan `val14` closed-loop 开发集结果：

| Tag | Score | Collision | TTC | Drivable | Comfort | Progress | Making |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0602_relaxed_v9 | 86.63 | 91.67 | 91.67 | 100.00 | 91.67 | 87.45 | 100.00 |

重要限制：当前 `v9_val50` 结果明显更低，Score 为 46.42，Progress 为
71.79。因此 `val14` 应被视为开发集结果，`val50` 更能反映当前方法的泛化风险。

更完整的结果表见 [docs/RESULTS.md](docs/RESULTS.md)。

## 快速开始

安装核心 Python 依赖：

```bash
pip install -r requirements.txt
```

准备由 nuPlan 预处理得到的 `.npz` 文件。样本中至少需要包含
`ego_agent_future`、`ego_current_state`、`neighbor_agents_past`、`lanes`、
`route_lanes` 等字段。本仓库不重新分发 nuPlan 数据。

训练并评测 tokenizer：

```bash
export NUPLAN_NPZ_DIR=/path/to/npz_dataset
bash part_a/run.sh "$NUPLAN_NPZ_DIR"
```

构建 Part B 共用的数据 cache：

```bash
python part_b/build_dataset.py \
  --npz_dir /path/to/npz_dataset \
  --tokenizer_ckpt /path/to/vqvae_huge_k2048/best.pt \
  --save part_b/cache/dataset.npz \
  --max_files 50000
```

训练主线 one-shot DP encoder token head：

```bash
CUDA_VISIBLE_DEVICES=0 python part_b/task4_dp_encoder/train.py \
  --cache part_b/cache/dataset.npz \
  --tokenizer_ckpt /path/to/vqvae_huge_k2048/best.pt \
  --epochs 30 \
  --batch_size 64 \
  --head_type seq \
  --future_layers 2 \
  --out part_b/task4_dp_encoder/runs/seq_head
```

准备好 nuPlan、DiffusionPlanner DataProcessor 依赖和本地 checkpoint 后，可以运行
closed-loop nuPlan 仿真：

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

## 可视化

仓库中保留了轻量级 tokenizer 使用率和 token 语义可视化：

![Token usage](assets/tokenizer/vqvae_traj_usage.png)

![Top token semantics](assets/tokenizer/vqvae_traj_token_semantics_top20.png)

## 项目状态

这不是生产级 planner，而是一个自动驾驶规划方向的研究原型。当前代码适合用于
research portfolio 展示、方法讨论、消融分析和后续实验。在正式公开传播前，还需要
确认复用 DiffusionPlanner 模块的 license 兼容性，并决定是否通过 GitHub Releases
或 Hugging Face 单独发布 checkpoint。
