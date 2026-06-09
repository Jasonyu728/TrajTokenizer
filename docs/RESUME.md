# Resume Bullets

Use these as a starting point and adjust numbers after the next validation run.

## English

- Built TrajTokenizer, a token-based autonomous driving planning prototype that
  discretizes 8 second ego futures into 16 rolling-reference motion tokens and
  predicts future token sequences from nuPlan scene context.
- Trained a 2048-code VQ-VAE trajectory vocabulary with 0.140 m ADE, 0.285 m
  FDE, 97.0 percent code utilization, and 1295.1 perplexity on tokenizer
  reconstruction evaluation.
- Replaced a continuous diffusion decoder with a one-shot DP-encoder token head,
  then decoded token candidates into trajectories for nuPlan closed-loop
  simulation.
- Designed trajectory-level candidate reranking using model likelihood, route
  progress, route deviation, safety proxy, and smoothness proxy, improving
  closed-loop `val14` Score from 54.39 to 86.63 in ablation experiments.
- Analyzed planner failure modes across comfort, progress, collision, and TTC
  metrics; identified larger-split generalization and lead-vehicle interaction
  safety as the next major bottlenecks.

## Short Project Description

TrajTokenizer is a research prototype for autonomous driving planning. It learns
a discrete trajectory vocabulary, predicts future motion tokens from scene
context, decodes candidate trajectories, and selects a final plan with
closed-loop route, safety, comfort, and progress scoring.
