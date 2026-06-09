# 实验结果

本文档记录适合公开展示的精选实验结果。原始仿真目录、parquet 文件、数据
cache 和 checkpoint 均未包含在本仓库中。

## Part A：轨迹 Tokenizer

下游 planner 当前使用的主 tokenizer checkpoint：

| 方法 | ADE (m) | FDE (m) | Code 利用率 | Perplexity | 使用 Code / 总 Code |
|---|---:|---:|---:|---:|---:|
| vqvae_huge_k2048 | 0.1403 | 0.2852 | 0.970 | 1295.1 | 1987 / 2048 |

该 tokenizer 使用 rolling-reference 局部轨迹片段。每条 8 秒未来轨迹被切分为
16 个 token，每个 token 表示 0.5 秒局部坐标系下的 `(dx, dy, dheading)`
运动。

## Part B Task4：一次性 Token Predictor

主线 open-loop predictor：

| 模型 | 验证样本数 | Vocab | Token Top-1 | ADE (m) | FDE (m) |
|---|---:|---:|---:|---:|---:|
| DP encoder + sequence token head | 3593 | 2048 | 0.0945 | 2.1751 | 6.1634 |

Token top-1 不高，原因是多个不同 token id 可能解码成相近且合理的运动。因此，
closed-loop candidate selection 是该方法的核心组成部分。

## Task5：nuPlan 闭环仿真

开发集设置：`val14`，closed-loop non-reactive agents。

| ID | 设置 | Score | Comfort | Progress | Making |
|---|---|---:|---:|---:|---:|
| A0 | one-shot argmax | 54.39 | 100.00 | 56.98 | 66.67 |
| A2 | token rerank | 69.19 | 100.00 | 65.25 | 83.33 |
| A3 | trajectory stable anchor | 72.47 | 75.00 | 64.19 | 91.67 |
| A4 | legacy rescue only | 77.00 | 91.67 | 72.26 | 91.67 |
| A5 | pool rescue only | 84.02 | 91.67 | 78.85 | 100.00 |
| A6 | v9 full | 86.63 | 91.67 | 87.45 | 100.00 |
| A7 | large-pool upper bound | 86.69 | 83.33 | 92.01 | 100.00 |

当前最均衡的主结果：

| Tag | Score | Collision | TTC | Drivable | Comfort | Progress | Direction | Making | Speed Limit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0602_relaxed_v9 | 86.63 | 91.67 | 91.67 | 100.00 | 91.67 | 87.45 | 100.00 | 100.00 | 99.71 |

已知泛化风险：

| Tag | Split | Score | Collision | TTC | Drivable | Comfort | Progress | Making |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| v9_val50 | val50 | 46.42 | 74.47 | 74.47 | 78.72 | 80.85 | 71.79 | 91.49 |

结果解读：`val14` 适合快速开发和消融，但在做更强结论之前，当前 planner 仍需要
更大 split 的验证、更好的交互安全性，以及更稳定的 rerank 行为。

## 探索性方向

自回归 Decoder：

| 模型 | Teacher-Forcing Top-1 | AR Top-1 | AR ADE (m) | AR FDE (m) |
|---|---:|---:|---:|---:|
| SMART-GRU + context every step | 0.2111 | 0.0917 | 2.6000 | 7.8065 |

结论：teacher forcing 能提升 token accuracy，但 rollout 时的 exposure bias 会损伤
真实 autoregressive decoding 效果，因此该方向目前仍属于探索线。

Token-latent flow：

| 采样步数 | ADE (m) | FDE (m) | Oracle ADE (m) | Oracle FDE (m) |
|---:|---:|---:|---:|---:|
| 1 | 3.1605 | 8.3028 | 1.7799 | 4.0775 |
| 2 | 3.2071 | 8.3714 | 1.7375 | 3.9459 |
| 4 | 3.2772 | 8.6469 | 1.6646 | 3.7585 |
| 8 | 3.3932 | 8.9680 | 1.6047 | 3.5981 |

结论：oracle gap 说明候选集合中可能存在更好的样本，但当前不依赖 GT 的候选选择器
还不够强。
