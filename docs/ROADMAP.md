# Roadmap

This roadmap is aimed at turning the research prototype into a stronger GitHub
and internship portfolio project.

## Before Publishing

- Verify the license compatibility of copied or adapted DiffusionPlanner modules.
- Add an explicit repository license after confirming upstream constraints.
- Decide whether checkpoints can be released, and if yes, host them outside git.
- Add a small synthetic smoke test so visitors can run code without nuPlan data.
- Add a method diagram that explains tokenization, token prediction, candidate
  decoding, and trajectory-level rerank.

## Research Next Steps

- Re-run the balanced `v9` configuration on `val50` and `val100`.
- Report per-scenario-type metrics for turns, intersections, low-speed scenes,
  stopping-with-lead, and high-speed scenes.
- Improve interaction safety for lead-vehicle and TTC failures.
- Study why `val50` drops relative to `val14`: data split, scenario diversity,
  safety proxy mismatch, or rerank overfitting.
- Keep AR decoder and token-latent flow as exploratory tracks unless they beat
  the one-shot planner under rollout metrics.

## Engineering Next Steps

- Convert repeated training commands into `scripts/` entrypoints.
- Add config files for tokenizer, token predictor, and closed-loop rerank.
- Add a result-table generator that reads `experiments/*.json` and produces
  Markdown tables.
- Add CI checks for importability and formatting.
- Replace local path assumptions with documented environment variables only.
