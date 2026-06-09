# 简历表述

下面内容可以作为简历项目经历的起点。后续完成更大 split 验证后，应同步更新相关数字。

## 简历要点

- 构建 TrajTokenizer 自动驾驶规划原型，将 8 秒 ego 未来轨迹离散为 16 个
  rolling-reference motion tokens，并基于 nuPlan 场景上下文预测未来 token 序列。
- 训练 2048-code VQ-VAE trajectory vocabulary，在 tokenizer 重构评测上达到
  0.140 m ADE、0.285 m FDE、97.0% code utilization 和 1295.1 perplexity。
- 将连续 diffusion decoder 替换为 one-shot DP-encoder token head，并将 token
  候选解码为轨迹接入 nuPlan closed-loop simulation。
- 设计 trajectory-level candidate reranking，融合模型 likelihood、route progress、
  route deviation、安全代理指标和平滑性代理指标，在消融实验中将 closed-loop
  `val14` Score 从 54.39 提升到 86.63。
- 从 comfort、progress、collision、TTC 等指标分析 planner 失败模式，定位更大
  split 泛化能力和 lead-vehicle 交互安全性是下一阶段主要瓶颈。

## 项目简介

TrajTokenizer 是一个面向自动驾驶规划的研究原型。它学习离散 trajectory
vocabulary，从场景上下文预测未来 motion tokens，将候选 token 序列解码为轨迹，并
通过 closed-loop route、安全、舒适性和 progress scoring 选择最终规划轨迹。
