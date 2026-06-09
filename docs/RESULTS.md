# Results

This page records the selected results that are safe to show publicly. Raw
simulation folders, parquet files, data caches, and checkpoints are intentionally
not included in this repository.

## Part A: Trajectory Tokenizer

Main tokenizer checkpoint used by the downstream planner:

| Method | ADE (m) | FDE (m) | Code Util | Perplexity | Used / Total Codes |
|---|---:|---:|---:|---:|---:|
| vqvae_huge_k2048 | 0.1403 | 0.2852 | 0.970 | 1295.1 | 1987 / 2048 |

The tokenizer uses rolling-reference local segments. Each 8 second future
trajectory is split into 16 tokens, and each token represents 0.5 seconds of
local `(dx, dy, dheading)` motion.

## Part B Task4: One-Shot Token Predictor

Main open-loop predictor:

| Model | Val Samples | Vocab | Token Top-1 | ADE (m) | FDE (m) |
|---|---:|---:|---:|---:|---:|
| DP encoder + sequence token head | 3593 | 2048 | 0.0945 | 2.1751 | 6.1634 |

Token top-1 is low because many token ids can decode to plausible nearby
motions. Closed-loop candidate selection is therefore a core part of the method.

## Task5: Closed-Loop nuPlan Simulation

Development split: `val14`, closed-loop non-reactive agents.

| ID | Setting | Score | Comfort | Progress | Making |
|---|---|---:|---:|---:|---:|
| A0 | one-shot argmax | 54.39 | 100.00 | 56.98 | 66.67 |
| A2 | token rerank | 69.19 | 100.00 | 65.25 | 83.33 |
| A3 | trajectory stable anchor | 72.47 | 75.00 | 64.19 | 91.67 |
| A4 | legacy rescue only | 77.00 | 91.67 | 72.26 | 91.67 |
| A5 | pool rescue only | 84.02 | 91.67 | 78.85 | 100.00 |
| A6 | v9 full | 86.63 | 91.67 | 87.45 | 100.00 |
| A7 | large-pool upper bound | 86.69 | 83.33 | 92.01 | 100.00 |

Main balanced result:

| Tag | Score | Collision | TTC | Drivable | Comfort | Progress | Direction | Making | Speed Limit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0602_relaxed_v9 | 86.63 | 91.67 | 91.67 | 100.00 | 91.67 | 87.45 | 100.00 | 100.00 | 99.71 |

Known generalization risk:

| Tag | Split | Score | Collision | TTC | Drivable | Comfort | Progress | Making |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| v9_val50 | val50 | 46.42 | 74.47 | 74.47 | 78.72 | 80.85 | 71.79 | 91.49 |

Interpretation: `val14` is useful for rapid development and ablation, but the
current planner still needs larger-split validation, better interaction safety,
and more stable rerank behavior before making strong claims.

## Exploratory Lines

Autoregressive decoder:

| Model | Teacher-Forcing Top-1 | AR Top-1 | AR ADE (m) | AR FDE (m) |
|---|---:|---:|---:|---:|
| SMART-GRU + context every step | 0.2111 | 0.0917 | 2.6000 | 7.8065 |

Takeaway: teacher forcing improves token accuracy, but rollout exposure bias
hurts real autoregressive decoding. This remains exploratory.

Token-latent flow:

| Steps | ADE (m) | FDE (m) | Oracle ADE (m) | Oracle FDE (m) |
|---:|---:|---:|---:|---:|
| 1 | 3.1605 | 8.3028 | 1.7799 | 4.0775 |
| 2 | 3.2071 | 8.3714 | 1.7375 | 3.9459 |
| 4 | 3.2772 | 8.6469 | 1.6646 | 3.7585 |
| 8 | 3.3932 | 8.9680 | 1.6047 | 3.5981 |

Takeaway: the oracle gap suggests the candidate set can contain better samples,
but no-GT selection is not strong enough yet.
