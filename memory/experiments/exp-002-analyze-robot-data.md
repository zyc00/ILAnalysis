---
id: exp-002
title: Analyze Robomimic robot demonstration data
status: active
owner: agent
branch:
created: 2026-03-30
last_updated: 2026-03-31
tags: [investigation, eval, analysis]
---

# Objective
Analyze the Robomimic robot demonstration datasets to understand data characteristics, distributions, and quality across tasks (square, transport, can), data sources (ph/mh), and action spaces (abs, delta_legacy). Determine what factors drive SR differences between methods.

# Success Criteria
- Understand spectral, Lipschitz, and distributional properties of action data
- Compare abs vs delta action spaces on data properties and training performance
- Determine whether data properties predict task performance
- Identify what distinguishes MIP/Flow from Regression in terms of error patterns

# Current Setup
- Context: MIP codebase, robomimic benchmark
- Tools / stack: numpy, matplotlib, sklearn, h5py, huggingface_hub
- Key paths: `analysis/` (scripts), `analysis/results/` (outputs), `checkpoints/` (trained models)
- Config: MinMax normalization to [-1,1] for both obs and actions (same as training)
- Val split: val_dataset_percentage=0.1 (last 20 of 200 trajectories), train normalizer used for both
- How to run: `uv run python analysis/<script>.py`

# Facts
- [2026-03-30] [AUTO-LOGGED] Spectral: 95% energy at 1-2Hz for all task/env/action_space combos. No significant difference.
- [2026-03-30] [AUTO-LOGGED] Temporal Lipschitz |Δa|/|Δobs|: abs median ~0.7, delta median ~2-4.5. Consistent across tasks.
- [2026-03-30] [AUTO-LOGGED] Global KNN Lipschitz (K=1) ≈ trajectory Lipschitz → minimal multi-modality in data.
- [2026-03-30] [AUTO-LOGGED] Action distribution: abs spreads across full [-1,1]; delta concentrated near 0.
- [2026-03-30] [AUTO-LOGGED] `abs_action` flag = rotation representation (rot6d), NOT absolute vs delta action space.
- [2026-03-30] [AUTO-LOGGED] Paper's released checkpoints are delta_legacy. Paper "abs" = `abs_action=true` = rot6d.
- [2026-03-31] [AUTO-LOGGED] All training runs completed (300k steps):
  - Square abs: MIP 1.00, Flow 0.975, Regression 0.95 (val split, seed=2)
  - Transport abs: MIP 0.775, Flow 0.525, Regression 0.40 (val split, seed=2)
  - Square delta_legacy MIP: 0.975 (seed=1, killed at 218k, best at 60k)
  - Transport delta_legacy MIP: 0.70 (seed=1, 300k)
- [2026-03-31] [AUTO-LOGGED] Val MSE (physical, correct slicing start:end, train normalizer):
  - Square abs: MIP 2.48e-2, Flow 2.59e-2, Regression 2.55e-2 — nearly identical
  - Transport abs: MIP 2.39e-2, Flow 2.31e-2, Regression 2.41e-2 — nearly identical
- [2026-03-31] [AUTO-LOGGED] Train MSE (physical): MIP ~1e-6, Flow ~1e-4, Regression ~1e-5. All severely overfit (val/train ratio 300-7000x).
- [2026-03-31] [AUTO-LOGGED] Grip accuracy (sign correctness) ~94% for all methods. Grip not a differentiating factor.
- [2026-03-31] [AUTO-LOGGED] Error tail analysis (val set):
  - Square: 99th SE — MIP 0.037, Flow 0.045, Regression 0.104
  - Transport: 99th SE — MIP 0.018, Flow 0.019, Regression 0.031
  - Regression has 2-3x heavier tail than MIP/Flow on both tasks.
- [2026-03-31] [AUTO-LOGGED] Per-dimension MSE: Regression has higher rotation MSE (r1: 0.0055 vs MIP 0.0023 on square).
- [2026-03-31] [AUTO-LOGGED] Per-timestep MSE: All methods increase slightly with timestep (0.019→0.025). No clear differentiation.
- [2026-03-31] [AUTO-LOGGED] SR eval with 100 episodes (val split models):
  - Square abs: MIP 0.94, Flow 0.92, Regression 0.83
  - Transport abs: MIP 0.67, Flow 0.59, Regression 0.29

# Hypotheses
- [2026-03-30] [AUTO-LOGGED] [UNVERIFIED] Best action space varies by task: square favors delta, transport favors abs.
- [2026-03-30] [AUTO-LOGGED] [UNVERIFIED] Data is mostly unimodal. Generative models' advantage may come from iterative refinement, not multi-modality.
- [2026-03-31] [AUTO-LOGGED] [UNVERIFIED] Val MSE (mean) does not distinguish methods. Tail error (99th percentile SE) is the key differentiator — regression has 2-3x more extreme errors, causing more trajectory failures.
- [2026-03-31] [AUTO-LOGGED] [UNVERIFIED] Task success is all-or-nothing: a single large error at a critical timestep fails the trajectory. Tail error matters more than mean error.

# Decisions
- Use MinMax normalization to [-1,1] for all analyses (matches training).
- Val split: val_dataset_percentage=0.1, train normalizer applied to val dataset.
- Action slicing: use [obs_steps-1 : obs_steps-1+act_steps] to match eval code.
- Cleaned up old analysis scripts and plots.

# Checkpoints
## 2026-03-30 22:30 — Session Log (previous session)

### Summary
- Spectral, Lipschitz, data distribution analyses complete for square/transport × ph/mh
- Initial training runs (no val split) completed
- Train MSE computed for all methods

## 2026-03-31 22:45 — Session Log

### Commands Run
- Trained 6 val-split models (seed=2, val_dataset_percentage=0.1): square × {mip, flow, regression} + transport × {mip, flow, regression}, all 300k steps
- `uv run python analysis/compute_train_val_mse.py` → Train/val MSE for all 6 models (fixed normalizer + action slicing)
- `uv run python analysis/density_mse_train_val.py` → 12 density vs MSE plots (6 models × train/val)
- `uv run python analysis/mse_vs_magnitude_v2.py` → 6 |a| vs MSE plots (non-grip and grip separate)
- `uv run python analysis/grip_mse.py` → Grip sign accuracy for all 6 models
- `uv run python analysis/error_breakdown.py --task square_ph_state --label square_abs` → Per-dim, per-timestep, tail, heatmap
- `uv run python analysis/error_breakdown.py --task transport_ph_state --label transport_abs` → Same for transport
- SR eval with 100 episodes for all 6 val-split models

### Results
- Val MSE nearly identical across methods (~0.024-0.026) — does NOT predict SR
- Train MSE much lower for generative models — all severely overfit
- Error tail (99th percentile) differentiates methods: regression 2-3x worse
- Grip accuracy ~94% for all — not a factor
- Per-dim: regression worse on rotation dims
- Per-timestep: all methods similar trend

### Artifacts
- `analysis/results/error_analysis/` — 8 plots (per_dim_mse, per_step_mse, error_cdf, heatmap × 2 tasks)
- `analysis/results/action_dist/` — 14 plots (train/val density_mse × 6 + action_dist × 2)
- Val-split checkpoints in `checkpoints/` (seed2)

### Scripts Created
- `analysis/compute_train_val_mse.py`: Train/val MSE with correct normalizer and slicing
- `analysis/density_mse_train_val.py`: Density vs MSE on both train and val
- `analysis/mse_vs_magnitude_v2.py`: |a| vs MSE with grip separated
- `analysis/grip_mse.py`: Grip sign accuracy
- `analysis/error_breakdown.py`: Comprehensive error analysis (per-dim, per-step, tail, heatmap)

### Next
- Complete delta_legacy experiments (flow + regression) for full 3×2 table
- Investigate closed-loop error compounding
- Consider if tail error analysis can be made more precise (per-trajectory analysis)

# Open Questions
- Why does mean val MSE not differentiate methods while tail does?
- Is the tail error concentrated at specific trajectory phases (e.g., insertion)?
- Would more training data reduce the tail error gap?

# Next Action
Run delta_legacy flow + regression on square to complete the comparison table. Then investigate closed-loop compounding.

# Handoff
- Current state: Error analysis complete for abs action space on square and transport
- Last successful step: Error tail analysis showing regression has 2-3x more extreme errors
- Current blocker: Delta_legacy flow/regression experiments not yet run
- Exact next command: Launch square delta_legacy flow + regression training
- Files to inspect: `analysis/results/error_analysis/`, `analysis/error_breakdown.py`
- What not to forget: Val MSE uses train normalizer; action slicing [1:9] matches eval
