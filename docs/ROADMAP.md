# 后续路线图

本文档用于说明如何把当前研究原型进一步整理成更完整的 GitHub 项目和自动驾驶实习
作品集项目。

## 正式公开前

- 确认复制或改写的 DiffusionPlanner 模块是否满足 license 兼容性要求。
- 在确认上游约束后，为仓库补充明确的 license。
- 判断 checkpoint 是否可以公开发布；如果可以，应放在 git 之外托管。
- 添加一个小型 synthetic smoke test，让访问者在没有 nuPlan 数据的情况下也能跑通
  最小代码路径。
- 添加方法示意图，解释 tokenization、token prediction、candidate decoding 和
  trajectory-level rerank 的整体流程。

## 研究下一步

- 在 `val50` 和 `val100` 上复跑当前较均衡的 `v9` 配置。
- 按 scenario type 汇报转弯、路口、低速、stopping-with-lead、高速等场景的指标。
- 针对 lead vehicle 和 TTC 失败场景提升交互安全性。
- 分析 `val50` 相比 `val14` 明显下降的原因：数据 split、场景多样性、安全代理指标
  不匹配，或 rerank 过拟合。
- AR decoder 和 token-latent flow 暂时作为探索线保留，除非它们在真实 rollout 指标
  上超过 one-shot planner。

## 工程下一步

- 将重复训练命令整理成 `scripts/` 入口。
- 为 tokenizer、token predictor 和 closed-loop rerank 增加配置文件。
- 增加结果表生成脚本，读取 `experiments/*.json` 并生成 Markdown 表格。
- 增加 CI 检查，覆盖 importability 和基础格式检查。
- 将本地路径假设全部替换为文档中明确说明的环境变量。
