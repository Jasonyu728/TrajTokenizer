# TrajTokenizer

Discrete trajectory tokenization and token-based planning for autonomous driving.

TrajTokenizer is a research prototype for turning long-horizon ego motion into
discrete trajectory tokens, predicting those tokens from scene context, and
decoding token candidates into nuPlan closed-loop trajectories.

```text
nuPlan scene context
  -> trajectory tokenizer
  -> one-shot token predictor
  -> decoded trajectory candidates
  -> route / safety / comfort rerank
  -> final plan
```

## Highlights

- Rolling-reference trajectory tokenizer: 8 seconds at 10 Hz is represented as
  16 local motion tokens. Each token covers 0.5 seconds and stores local
  `(dx, dy, dheading)` motion.
- VQ-VAE trajectory vocabulary: the best current tokenizer uses 2048 codes with
  ADE 0.140 m, FDE 0.285 m, 97.0 percent code utilization, and perplexity
  1295.1 on the tokenizer evaluation set.
- One-shot token planner: a DiffusionPlanner-style scene encoder is reused, but
  the diffusion decoder is replaced with a token prediction head.
- Closed-loop candidate selection: token logits are expanded into candidate
  trajectories, then reranked with model probability, route progress, route
  deviation, safety proxy, and smoothness proxy.
- nuPlan closed-loop prototype: the strongest balanced development result is
  `0602_relaxed_v9` on `val14`, with Score 86.63, Drivable 100.00, Comfort
  91.67, Progress 87.45, and Making Progress 100.00.

This repository is intentionally public-clean: datasets, caches, checkpoints,
parquet simulation outputs, and local absolute paths are excluded.

## Repository Layout

```text
.
|-- models.py                         # K-means, VQ-VAE, FSQ tokenizers
|-- segments.py                       # rolling-reference segment encode/decode
|-- part_a/                           # tokenizer training and evaluation
|-- part_b/
|   |-- build_dataset.py              # shared token-prediction dataset cache
|   |-- task1_history_only/           # ego-history baseline
|   |-- task2_with_neighbor/          # neighbor-aware baseline
|   |-- task3_with_map/               # map/route baseline
|   |-- task4_dp_encoder/             # main one-shot token predictor
|   |-- task5_sim/                    # nuPlan TokenPlanner integration
|   |-- task6_ar_decoder/             # exploratory autoregressive decoder
|   `-- task7_token_flow/             # exploratory token-latent flow
|-- experiments/                      # selected result summaries
|-- assets/tokenizer/                 # tokenizer visualizations
`-- docs/                             # results, reproducibility, roadmap
```

## Results Snapshot

Tokenizer result:

| Tokenizer | ADE (m) | FDE (m) | Code Util | Perplexity |
|---|---:|---:|---:|---:|
| VQ-VAE huge k2048 | 0.1403 | 0.2852 | 0.970 | 1295.1 |

Closed-loop development result on nuPlan `val14`:

| Tag | Score | Collision | TTC | Drivable | Comfort | Progress | Making |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0602_relaxed_v9 | 86.63 | 91.67 | 91.67 | 100.00 | 91.67 | 87.45 | 100.00 |

Important limitation: the current `v9_val50` result is much lower, with Score
46.42 and Progress 71.79. Treat `val14` as a development result and use `val50`
as the current generalization risk signal.

Full selected tables are in [docs/RESULTS.md](docs/RESULTS.md).

## Quick Start

Install the core Python dependencies:

```bash
pip install -r requirements.txt
```

Prepare nuPlan-derived `.npz` files with fields such as `ego_agent_future`,
`ego_current_state`, `neighbor_agents_past`, `lanes`, and `route_lanes`. The
repository does not redistribute nuPlan data.

Train and evaluate a tokenizer:

```bash
export NUPLAN_NPZ_DIR=/path/to/npz_dataset
bash part_a/run.sh "$NUPLAN_NPZ_DIR"
```

Build the shared Part B dataset cache:

```bash
python part_b/build_dataset.py \
  --npz_dir /path/to/npz_dataset \
  --tokenizer_ckpt /path/to/vqvae_huge_k2048/best.pt \
  --save part_b/cache/dataset.npz \
  --max_files 50000
```

Train the main one-shot DP encoder token head:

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

Run closed-loop nuPlan simulation after preparing nuPlan, DiffusionPlanner
DataProcessor dependencies, and local checkpoints:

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

## Visualizations

Tokenizer usage and token semantics are included as lightweight assets:

![Token usage](assets/tokenizer/vqvae_traj_usage.png)

![Top token semantics](assets/tokenizer/vqvae_traj_token_semantics_top20.png)

## Project Status

This is not a production planner. The current code is suitable for research
portfolio review, method discussion, ablation analysis, and follow-up
experiments. Before publishing broadly, verify upstream license compatibility
for reused DiffusionPlanner modules and decide whether to release checkpoints
through GitHub Releases or Hugging Face.
