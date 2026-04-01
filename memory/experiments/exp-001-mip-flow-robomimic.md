---
id: exp-001
title: Reproduce MIP and flow matching on Robomimic
status: active
owner: agent
branch:
created: 2026-03-29
last_updated: 2026-03-30
tags: [baseline, experiment, eval]
---

# Objective
Reproduce MIP and standard flow matching policies on Robomimic tasks to establish baseline performance and compare the two approaches.

# Success Criteria
Match paper Table 12 numbers for Chi-UNet on Transport PH and Square PH (state-based).

# Current Setup
- Context: MIP codebase with 11 loss types; focus on `flow` and `mip`
- Tools / stack: PyTorch, Hydra, uv, Robomimic, W&B (project: `mip`)
- GPU: 1× RTX 4090 24GB
- Key paths:
  - Training script: `examples/train_robomimic.py`
  - Configs: `examples/configs/`
  - Losses: `mip/losses.py`
  - Samplers: `mip/samplers.py`
  - Logs: `logs/`
- Config:
  - `optimization.loss_type=flow` for flow matching
  - `optimization.loss_type=mip` for MIP
  - `network=chiunet` (20M params, emb_dim=256)
  - `optimization.batch_size=1024`, `gradient_steps=300000`, `lr=1e-4`
  - `MUJOCO_GL=egl` required (train script defaults to osmesa, patched to respect env var)
- How to run:
  ```bash
  MUJOCO_GL=egl uv run python examples/train_robomimic.py \
      task=transport_ph_state network=chiunet optimization.loss_type=flow
  ```

# Facts
- [2026-03-29] [AUTO-LOGGED] Transport PH State + Flow + ChiUNet: best=0.75, avg=0.645 (paper: 0.80/0.73)
- [2026-03-29] [AUTO-LOGGED] Transport PH State + MIP + ChiUNet: best=0.775, avg=0.62 (paper: 0.80/0.69)
- [2026-03-30] [AUTO-LOGGED] Square PH State + MIP + ChiUNet: best=0.825, avg=0.79 at step 180k (paper: 0.98/0.94)
- [2026-03-30] [AUTO-LOGGED] Paper original results used CleanDiffuser robomimic environment, not current codebase
- [2026-03-30] [AUTO-LOGGED] Released checkpoints primarily use `delta_legacy` action space, not `abs`
- [2026-03-30] [AUTO-LOGGED] `delta_legacy` = EE delta control with original Robomimic dataset (`low_dim.hdf5`); `abs` = EE absolute with reprocessed dataset (`low_dim_abs.hdf5`)
- [2026-03-30] [AUTO-LOGGED] ChiUNet pads horizon from 10 to 16 (power of 2 requirement)
- [2026-03-30] [AUTO-LOGGED] Flow evals at NFE=9,3,1; MIP evals at NFE=1 only
- [2026-03-30] [AUTO-LOGGED] Two runs can fit on 1× 4090 simultaneously (~2GB each for state-based)

# Hypotheses
- [2026-03-30] [AUTO-LOGGED] [UNVERIFIED] Action space mismatch (abs vs delta_legacy) is the primary cause of the Square PH performance gap (0.82 vs 0.98). Paper likely used delta_legacy.
- [2026-03-30] [AUTO-LOGGED] [UNVERIFIED] Transport results are closer to paper because Transport is less sensitive to action space choice than Square (insertion precision task).
- [2026-03-30] [AUTO-LOGGED] [UNVERIFIED] Running with `square_ph_state_delta_legacy` config should yield results closer to paper numbers.

# Decisions
- Used `abs` action space (default `square_ph_state` / `transport_ph_state` configs) for initial runs
- Used seed=0 only (paper uses 3 seeds averaged)
- Used 50 eval episodes (default)

# Checkpoints

## 2026-03-30 — Session Log

### Commands Run
- Fixed `examples/train_robomimic.py` line 19: changed hardcoded `MUJOCO_GL=osmesa` to respect env var
- `MUJOCO_GL=egl nohup uv run python examples/train_robomimic.py task=transport_ph_state network=chiunet optimization.loss_type=flow optimization.seed=0 log.wandb_mode=online log.group=reproduce_transport_ph` → completed 300k steps
- `MUJOCO_GL=egl nohup uv run python examples/train_robomimic.py task=transport_ph_state network=chiunet optimization.loss_type=mip optimization.seed=0 log.wandb_mode=online log.group=reproduce_transport_ph` → completed 300k steps
- `MUJOCO_GL=egl nohup uv run python examples/train_robomimic.py task=square_ph_state network=chiunet optimization.loss_type=mip optimization.seed=0 log.wandb_mode=online log.group=reproduce_square_ph` → running, at step 180k/300k

### Results
- **Transport PH + Flow + ChiUNet (seed=0):** best_success_9=0.75, avg_success_9=0.645
- **Transport PH + MIP + ChiUNet (seed=0):** best_success_1=0.775, avg_success_1=0.62
- **Square PH + MIP + ChiUNet (seed=0, step 180k):** best_success_1=0.825, avg_success_1=0.79
- Artifacts:
  - `logs/flow_chiunet_transport_ph.log`
  - `logs/mip_chiunet_transport_ph.log`
  - `logs/mip_chiunet_square_ph.log`
  - W&B runs at https://wandb.ai/yuchenzhou/mip

### Conclusions
- MIP ≈ Flow on Transport PH, consistent with paper's claim
- Square PH significantly underperforms paper (0.82 vs 0.98) — likely due to action space (abs vs delta_legacy)
- Transport PH results are within reasonable range of paper (0.75 vs 0.80)
- README explicitly warns results may not match due to code migration

### Changes Made
- `examples/train_robomimic.py:19`: Changed `os.environ["MUJOCO_GL"] = "osmesa"` to only set if not already in env, so `MUJOCO_GL=egl` works
- `CLAUDE.md`: Major update — added prerequisites, uv commands, training objectives, action space docs, known issues

### Next
- Try `square_ph_state_delta_legacy` to test action space hypothesis
- Or move on to other experiments

# Open Questions
- Does `delta_legacy` action space close the performance gap on Square?
- Paper says "abs action space for all tasks" but released checkpoints are delta_legacy — which was actually used for Table 12?

# Next Action
Run `square_ph_state_delta_legacy` + MIP + ChiUNet to verify action space hypothesis.

# Handoff
- Current state: 3 runs completed (transport flow/mip, square mip still running)
- Last successful step: Transport runs completed, Square at 180k/300k
- Current blocker: Performance gap on Square — suspected action space mismatch
- Exact next command: `MUJOCO_GL=egl uv run python examples/train_robomimic.py task=square_ph_state_delta_legacy network=chiunet optimization.loss_type=mip optimization.seed=0 log.wandb_mode=online`
- Files to inspect: `examples/configs/task/square_ph_state_delta_legacy.yaml`
- What not to forget: Paper claims abs action space but checkpoints are delta_legacy — need to clarify
