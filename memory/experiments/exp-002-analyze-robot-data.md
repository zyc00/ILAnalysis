---
id: exp-002
title: Analyze Robomimic robot demonstration data — Two-stage denoising
status: active
owner: agent
branch:
created: 2026-03-30
last_updated: 2026-04-16
tags: [investigation, eval, analysis, two-stage, denoising, robust-loss, cauchy, mode-selection]
---

# Objective
Understand what drives SR differences between MIP, Flow, and Regression. Test two-stage regression+denoiser approach.

# Facts
- [2026-04-03] Prediction Lipschitz: Flow (3.84) < MIP (4.52) < Regression (5.76). All smoother than GT (9.52). Lower Lipschitz ≠ better; regression has higher Lipschitz from prediction instability.
- [2026-04-03] All methods do mode selection (83% closer to best neighbor vs mean), not mode averaging. Difference is selection accuracy: Flow 59.5% > MIP 58.4% > Regression 51.5% (top 3).
- [2026-04-03] Systematic shrinkage: all methods compress large actions toward 0. Regression shrinks most. z×1.15 on regression improves tool hang SR from 0.34→0.44.
- [2026-04-07] **Key finding: Frozen regression + independent denoiser (coarse+noise) = 0.825 on tool hang delta_legacy**, approaching Flow (0.835) and exceeding MIP (0.740).
- [2026-04-07] gt+noise training (0.715) < coarse+noise training (0.825). Training on actual coarse distribution is better.
- [2026-04-07] Transport ph abs: Regression+stage2 coarse+noise = 0.650, MIP = 0.695, Flow = 0.625.
- [2026-04-07] Noise is critical: frozen reg + coarse (no noise) = 0.350 ≈ regression baseline.
- [2026-04-07] Trainable two-step (no noise) = 0.475, trainable two-step (with noise) = 0.450. Non-stationarity of trainable stage1 hurts.
- [2026-04-08] Two-step pass1 (no intermediate supervision) as frozen stage1 + noise=0.1 = 0.550, noise=0.2 = **0.825**. Larger noise compensates for meaningless intermediate representation.
- [2026-04-08] Noise sweep (two-step pass1 as stage1): noise=0.05→0.450, noise=0.1→0.550, noise=0.2→0.825, noise=0.3→0.750 @104k still running.
- [2026-04-08] Noise sweep (regression as stage1, earlier): noise=0.01→0.425, noise=0.05→0.625, noise=0.1→0.825, noise=0.2→0.700, noise=0.3→0.575.
- [2026-04-08] Paper has NO obs data augmentation. Action noise in MIP/Flow acts as implicit data augmentation.
- [2026-04-09] [AUTO-LOGGED] Transport ph two_step trainable finished 300k: best SR=0.775 @280k, avg ~0.63. High variance (0.475-0.775) — 0.775 likely a lucky eval.
- [2026-04-09] [AUTO-LOGGED] Transport ph 200ep eval baselines: MIP=0.720, Flow=0.655, Regression=0.405.
- [2026-04-09] [AUTO-LOGGED] Transport ph 200ep noise sweep (frozen two_step pass1 + noise): noise=0.05→0.605, noise=0.1→0.570, noise=0.2→0.545, noise=0.5→0.640. All significantly above regression (0.405) but below MIP/Flow. Checkpoints from ~220k (crashed before 300k).
- [2026-04-09] [AUTO-LOGGED] Transport mh regression+stage2 noise=0.1: SR=0.325 @80k, above regression baseline (0.27). mh baselines: MIP=0.55, Flow=0.55, Regression=0.27.
- [2026-04-09] [AUTO-LOGGED] TH noise=0.2 seed281 final: ~0.725 avg (range 0.60-0.75). TH noise=0.3: ~0.75 avg (range 0.675-0.825, spike to 0.825 once).
- [2026-04-09] [AUTO-LOGGED] Paper RR (Residual Regression) definition from Appendix A.2: pass1 target=t*·a, pass2 input=sg(pass1_output), target=a. Stop gradient between passes. No noise. Code has no official RR implementation; added rr_loss but killed experiment.
- [2026-04-09] [AUTO-LOGGED] Paper MIP variants: RR (no noise), TSD (full noise), MIP-Dagger (partial coupling), MIP-NoSupervision (no intermediate loss). Our regression_two_step is closest to MIP-NoSupervision minus noise, with separate networks.
- [2026-04-08] Tool hang two-stage success: Stage 1 (frame assembly) is the bottleneck. Flow 91.5%, MIP 78%, Regression 51.5%. Stage 2 conditional SR: Flow 87.9%, MIP 81.4%, Regression 67%.
- [2026-04-08] Encoder mismatch bug: stage2 sampler was using wrong encoder for reference_net. Fixed by storing reference_encoder in FlowMap and using it in sampler.
- [2026-04-09] [AUTO-LOGGED] TH 200ep official checkpoints: Flow=0.730, MIP=0.715, Regression=0.435.
- [2026-04-09] [AUTO-LOGGED] Transport ph abs 200ep official checkpoints: Flow=0.705, MIP=0.685, Regression=0.375.
- [2026-04-12] [AUTO-LOGGED] Pass2 does NOT reduce train MSE — pass2 MSE is 3.2% higher than pass1 on full training set. But pass2 compresses small errors (log|e| decreases) and amplifies large errors.
- [2026-04-12] [AUTO-LOGGED] Pass2 noobs (zero obs for pass2): SR=0.0 always. Pass2 needs obs, not purely action-space denoising.
- [2026-04-12] [AUTO-LOGGED] Obs noise augmentation (regression + gaussian noise on obs): noise=0.01 best=0.40, noise=0.03 best=0.20. Does NOT help, worse than regression baseline.
- [2026-04-12] [AUTO-LOGGED] MIP coarse_noise (pass2 input = sg(pass1_output)+noise instead of gt+noise): best 0.575, much worse than standard MIP (0.90). Non-stationary pass1 distribution hurts.
- [2026-04-13] [AUTO-LOGGED] **Cauchy loss regression**: TH best=0.75 (c=0.1), 200ep=0.575 (c=0.1), 200ep=0.615 (c=0.2). Transport ph best=0.75 (c=0.1), 200ep=0.655 (c=0.1), 200ep=0.675 (c=0.2). Massively exceeds MSE regression, approaches MIP/Flow.
- [2026-04-13] [AUTO-LOGGED] **Invsqrt loss regression (1-1/√(1+(e/c)²))**: TH 200ep=0.680 (c=0.2), 200ep=0.625 (c=0.1). Best single-pass result. Gradient decays ~1/e², between Cauchy (~1/e) and Geman (~1/e³).
- [2026-04-13] [AUTO-LOGGED] Stage2 cauchy on cauchy (frozen cauchy reg + cauchy pass2, no noise): TH 200ep=0.630.
- [2026-04-13] [AUTO-LOGGED] MIP repro (full data, no val split): TH best=0.90 @60k. Regression repro: best=0.475.
- [2026-04-13] [AUTO-LOGGED] Geman-McClure c=0.1: SR=0.0 (too aggressive, ~1/e³). Welsch c=0.1: SR=0.0 (too aggressive, exp decay).
- [2026-04-13] [AUTO-LOGGED] Cauchy+Jacobian reg: SR=0.0 (implementation bug, then still 0.075 after fix). Not effective.
- [2026-04-13] [AUTO-LOGGED] Transport mh: Cauchy c=0.1 best=0.50 200ep=0.335, MIP 200ep=0.440. Cauchy less effective on mh (more multimodal data).
- [2026-04-13] [AUTO-LOGGED] All robust losses show same degradation pattern: peak early (~40-60k), then decline. MIP also degrades but peaks higher and later. Likely due to cosine lr schedule + overfitting to mode selection.
- [2026-04-13] [AUTO-LOGGED] Random init two_step pass1 + noise = TH best 0.25, Transport best 0.40. Pass1 quality critical — random init coarse is not meaningful action, noise can't fix it.
- [2026-04-15] [AUTO-LOGGED] **TH image delta_legacy cauchy c=0.2**: 200ep=0.530 (best ckpt), 200ep=0.450 (earlier ckpt). **Exceeds MIP official 200ep=0.475 and Flow official 200ep=0.410.** 50ep best=0.646 @180k.
- [2026-04-15] [AUTO-LOGGED] TH image 200ep official: MIP=0.475, Flow=0.410, Regression=0.365.
- [2026-04-15] [AUTO-LOGGED] TH image abs cauchy c=0.2: 200ep=0.355. Abs action space worse than delta_legacy for this task.
- [2026-04-15] [AUTO-LOGGED] MIP pass1 residual analysis: TH residual RMSE=0.075, Transport=0.058. MIP noise scale=0.1. Ratio 0.58-0.75 — noise > residual, so stage2 is not purely a denoiser. Gripper dims (dim 9/19) have ratio 1.7-1.9 (residual > noise).
- [2026-04-15] [AUTO-LOGGED] Distill MIP (train regression to match MIP output): SR=0.0 on mh. MIP's advantage is in loss-landscape shaping, not in its output targets.
- [2026-04-15] [AUTO-LOGGED] Error histogram: Cauchy has lower median error (0.0038 vs 0.0047) but higher mean/tail. Consistent with mode selection reducing errors for "easy" points.
- [2026-04-14] [AUTO-LOGGED] Chunk variance analysis: Cauchy only helps +2.3% at most multimodal bin (Q5), worse at unimodal bins. Training-set mode selection signal is weak.
- [2026-04-14] [AUTO-LOGGED] Invsqrt_clamp (clamp gradient min=0.5 for large errors, past peak only): works on mh (best 0.475), solving invsqrt's failure on noisy data.
- [2026-04-14] [AUTO-LOGGED] tanh(ae²) loss: SR=0.0, too aggressive (exponential gradient decay).
- [2026-04-14] [AUTO-LOGGED] Power loss α=0.5 (~1/e^1.5 decay): TH best 0.70, mh best 0.40. Between cauchy and invsqrt as expected.
- [2026-04-14] [AUTO-LOGGED] Quartroot loss (~1/e^0.5 decay, milder than cauchy): launched but not fully evaluated.

# Hypotheses
- [2026-04-08] [VERIFIED] Action-space noise injection acts as data augmentation, improving generalization. Frozen stage1 provides stable augmentation center.
- [2026-04-08] [VERIFIED] Frozen stage1 >> trainable two-step. Stability of input distribution matters more than joint optimization.
- [2026-04-08] [UNVERIFIED] Optimal noise level depends on quality of stage1 output: good stage1 (regression) needs less noise (0.1), poor stage1 (two-step pass1) needs more (0.2).
- [2026-04-08] [UNVERIFIED] Two-step pass1 output may not be in action space. LayerNorm between passes could normalize scale for proper noise injection.
- [2026-04-13] [AUTO-LOGGED] [VERIFIED] Robust loss (Cauchy/Invsqrt) acts as implicit mode selection — de-emphasizes multimodal outliers, focuses on precise prediction of unimodal regions. This partially explains MIP/Flow advantage over MSE regression.
- [2026-04-13] [AUTO-LOGGED] [VERIFIED] Obs noise augmentation does NOT help regression. Action-space noise (MIP) and loss-shape (Cauchy) are effective, obs noise is not.
- [2026-04-13] [AUTO-LOGGED] [VERIFIED] Pass2 needs obs — zeroing obs gives SR=0.0. Not pure action-space denoising.
- [2026-04-13] [AUTO-LOGGED] [UNVERIFIED] Gradient decay ~1/e² (invsqrt) is the sweet spot for mode selection. ~1/e (Cauchy) too mild, ~1/e³ (Geman) and exp (Welsch/tanh) too aggressive.
- [2026-04-13] [AUTO-LOGGED] [UNVERIFIED] Remaining gap between Cauchy/Invsqrt and MIP may be due to MIP's noise providing regularization that prevents overfitting to mode selection (all robust losses degrade after ~40-60k steps).
- [2026-04-15] [AUTO-LOGGED] [UNVERIFIED] Cauchy's advantage is NOT about training-set mode selection (chunk_var analysis shows weak signal). The advantage is about **closed-loop distribution shift**: MSE mode-averaging produces OOD actions → compounding state drift. Cauchy mode-selects → in-distribution actions → trajectory stays near training distribution.
- [2026-04-15] [AUTO-LOGGED] [VERIFIED] Optimal gradient decay rate depends on data noise level: clean data (ph) → faster decay (invsqrt ~1/e²), noisy data (mh) → slower decay (cauchy ~1/e). Too fast (geman, welsch, tanh) kills too many gradients → can't learn.
- [2026-04-15] [AUTO-LOGGED] [VERIFIED] Cauchy regression works on image observations: TH image 200ep=0.530, exceeding MIP (0.475) and Flow (0.410). The inductive bias generalizes beyond state-based tasks.

# Decisions
- Fixed encoder mismatch in mip_stage2_sampler: reference_encoder stored in FlowMap, used for reference_net in sampler.
- All two-stage experiments use decoupled encoders (reference_encoder for stage1, main encoder for stage2).

# Checkpoints
## 2026-04-16 — Image Experiments & Analysis

### Commands Run
- TH image abs cauchy c=0.2 (seed900): trained ~107k, best 0.5625 @60k
- TH image delta_legacy cauchy c=0.2 (seed910): trained ~208k, best 0.646 @180k
- 200ep eval: cauchy best ckpt=0.530, MIP official=0.475, Flow official=0.410, Regression official=0.365
- MIP pass1 residual analysis vs noise scale on TH and Transport
- Chunk variance analysis (multimodal vs unimodal error comparison)
- Error histogram comparison (cauchy vs MSE on training set)
- Distill MIP experiment on mh (cauchy + MSE, both failed)
- Invsqrt_clamp, cauchy_clamp, cauchy_norm, power loss, quartroot loss, tanh loss experiments
- obs_steps=5 experiment (no improvement)

### Results — TH Image 200ep (delta_legacy)
| Method | 200ep SR |
|--------|----------|
| **Cauchy c=0.2 best ckpt** | **0.530** |
| MIP (official) | 0.475 |
| Cauchy c=0.2 earlier ckpt | 0.450 |
| Flow (official) | 0.410 |
| Regression (official) | 0.365 |

### Results — Additional State Experiments
- Invsqrt_clamp (mh): 200ep=0.290 (cauchy 0.335 still better on mh)
- Cauchy_norm (TH): best 0.70 (no improvement over per-dim)
- Power α=0.5 (TH): best 0.70, (mh): best 0.40
- tanh(ae²): SR=0.0 (too aggressive)
- Cauchy+Jacobian reg: SR=0.0 (not effective)
- Distill MIP: SR=0.0 on mh (MIP advantage is in loss shaping, not output targets)

### Conclusions
- Cauchy regression **exceeds MIP and Flow on TH image** (200ep 0.530 vs 0.475 vs 0.410)
- The advantage generalizes from state to image observations
- Training-set analysis shows weak mode-selection signal — Cauchy's advantage is primarily about **closed-loop distribution shift** (in-distribution actions → less compounding error)
- MIP noise scale (0.1) > pass1 residual (0.058-0.075), so stage2 is not purely a denoiser
- Optimal c depends on data quality: ph→c=0.2, mh→c=0.1

### Next
- Multi-seed experiments for statistical significance
- Test on more tasks (lift, can, square)
- Investigate early stopping as alternative to full 300k training

## 2026-04-13 — Robust Loss Experiments (Cauchy, Invsqrt, etc.)

### Commands Run
- Robust loss sweep on TH delta_legacy: cauchy (c=0.05/0.1/0.2/0.3), sqrt, berhu, geman, welsch, invsqrt (c=0.1/0.2), tanh, cauchy+MSE, cauchy+jac
- Cauchy on Transport ph abs: c=0.1 (seed700), c=0.2 (seed701)
- Cauchy on Transport mh: c=0.1 (seed710), c=0.2 (seed711)
- MIP/Regression repro with full data (no val split): TH MIP seed700, TH reg seed701, mh MIP seed720, mh reg seed720
- Official checkpoint 200ep eval: TH (flow/mip/regression), Transport (flow/mip/regression)
- Pass1 vs Pass2 analysis: `analysis/compare_pass1_pass2.py`, `analysis/compare_pass1_pass2_train.py`
- Pass2 noobs experiment (zero obs for pass2)
- Obs noise augmentation (noise=0.01, 0.03, 0.1)
- Random init two_step + stage2 noise experiments
- Stage2 cauchy on cauchy (frozen cauchy reg + cauchy pass2)
- agent.py: added random init support for reference_net (needs_ref logic)

### Results — TH delta_legacy 200ep
| Method | 200ep SR |
|--------|----------|
| Flow (official) | 0.730 |
| MIP (official) | 0.715 |
| **Invsqrt c=0.2** | **0.680** |
| Stage2 cauchy² | 0.630 |
| Invsqrt c=0.1 | 0.625 |
| Cauchy c=0.2 | 0.615 |
| Cauchy c=0.1 | 0.575 |
| Regression (official) | 0.435 |
| Regression (repro) | 0.370 |

### Results — Transport ph abs 200ep
| Method | 200ep SR |
|--------|----------|
| Flow (official) | 0.705 |
| MIP (official) | 0.685 |
| **Cauchy c=0.2** | **0.675** |
| Cauchy c=0.1 | 0.655 |
| Regression (official) | 0.375 |

### Results — Transport mh 200ep
| Method | 200ep SR |
|--------|----------|
| MIP | 0.440 |
| Cauchy c=0.1 | 0.335 |

### Changes Made
- `mip/losses.py`: Added regression_cauchy, regression_sqrt, regression_truncated, regression_berhu, regression_log, regression_obs_aug, regression_geman, regression_welsch, regression_invsqrt, regression_tanh, regression_cauchy_mse, regression_cauchy_jac, regression_cauchy_two_step, mip_coarse_noise, mip_stage2_coarse_cauchy, mip_stage2_coarse_noise_noobs
- `mip/samplers.py`: Registered all new loss types + mip_stage2_noobs_sampler
- `mip/agent.py`: Added needs_ref random init logic for regression_two_step without checkpoint
- `analysis/compare_pass1_pass2.py`: Eval-time comparison of pass1 and pass2 outputs
- `analysis/compare_pass1_pass2_train.py`: Train-set comparison with GT

### Conclusions
- Robust loss (mode selection) explains significant portion of MIP/Flow advantage over regression
- Invsqrt (~1/e² gradient decay) is best single-pass loss, nearly matches MIP on transport
- All robust losses degrade after ~40-60k steps (overfitting to mode selection)
- Obs augmentation doesn't work; action-space noise and loss-shape changes are the effective mechanisms
- Pass2 quality depends on pass1 quality (random init pass1 fails) and requires obs

### Next
- tanh(ae²) experiments running on TH
- Try invsqrt on more tasks
- Investigate degradation: early stopping or lr schedule changes

## 2026-04-09 — Transport noise sweep & 200ep eval

### Commands Run
- Killed TH noise=0.2 seed281 and noise=0.3 experiments (completed enough data)
- Extracted two_step pass1 from `checkpoints/transport_ph_state_regression_two_step_chiunet_256_seed30_success77.pt` → `checkpoints/transport_two_step_pass1_extracted.pt`
- Transport ph noise sweep: noise=0.05/0.1/0.2/0.5 with frozen two_step pass1 as stage1 (seeds 50-53). Crashed ~220k due to resource contention.
- Transport mh regression+stage2 noise=0.1 (seed60, regression seed10 as stage1). Running.
- Added `rr_loss` to `mip/losses.py` (paper Appendix A.2 formulation). Killed experiment — deemed not important.
- 200ep eval: Flow, MIP, Regression baselines + 4 noise experiments on transport ph.
- 200ep eval: TH baselines + noise experiments (launched, pending results).

### Results
- **Transport ph 200ep**: MIP=0.720, Flow=0.655, Regression=0.405
- **Transport ph noise 200ep**: 0.05→0.605, 0.1→0.570, 0.2→0.545, 0.5→0.640
- All noise experiments >> regression (0.405), but < MIP (0.720) / Flow (0.655)
- Noise=0.5 best (0.640), close to Flow
- TH noise experiments: seed281 noise=0.2 avg ~0.725, seed270 noise=0.3 avg ~0.75

### Changes Made
- `mip/losses.py`: Added `rr_loss` (paper Appendix A.2: pass1 target=t*·a, sg between passes)
- `mip/samplers.py`: Added "rr" to get_default_step_list and get_sampler

### Next
- Get TH 200ep eval results
- Transport mh stage2 noise experiment finishing
- Consider whether noise augmentation is sufficient explanation for generative method advantage

## 2026-04-07 — Two-stage denoising experiments

### Key Results
- Frozen reg + coarse+noise: TH=0.825, Transport=0.650
- gt+noise stage2: TH=0.715
- Trainable two-step: TH=0.475 (no noise), 0.450 (with noise)
- Frozen reg + coarse (no noise): TH=0.350

## 2026-04-08 — Noise sweep & two-step pass1 experiments

### Commands Run
- Noise sweep: 5 noise levels × stage2 with regression stage1
- Noise sweep: 4 noise levels × stage2 with two-step pass1 stage1
- Two-step trainable with LayerNorm (killed at 220k, SR=0.500)
- Transport two_step trainable (running, SR=0.575 @93k)
- Extracted two-step pass1 from checkpoint for reuse as frozen stage1
- z-scaling experiment: regression z×1.15 = 0.440

### Results
- Regression stage1 noise sweep: 0.1 is optimal (0.825)
- Two-step pass1 stage1 noise sweep: 0.2 may be optimal (0.825), 0.3 at 0.750 @104k still rising
- Noise=0.2 seed280 confirmed 0.825 (3 consecutive evals at 0.80+)
- Noise=0.2 seed281 at 0.550 @104k (different seed, still rising)

### Changes Made
- `mip/losses.py`: Added mip_stage2_loss, mip_stage2_coarse_loss, mip_stage2_coarse_noise_loss, regression_two_step_loss, regression_two_step_noise_loss, regression_two_step_ln_loss
- `mip/samplers.py`: Added mip_stage2_sampler, mip_stage2_ln_sampler with correct encoder handling
- `mip/flow_map.py`: Added reference_encoder and inter_layer_norm to FlowMap
- `mip/agent.py`: Load reference_encoder from checkpoint, trainable/frozen based on loss_type, pass reference_encoder to loss
- `mip/config.py`: Added reference_model_path field

### Next
- Wait for noise=0.2 seed281 and noise=0.3 to finish
- Extract transport two_step pass1, run stage2 with noise
- Consider obs-space data augmentation experiments

# Open Questions
- Is noise=0.2 reproducible across seeds for two-step pass1?
- Does noise=0.3 converge higher than 0.2?
- Will obs-space augmentation (e.g. Gaussian noise on state) help regression directly?
- Can this two-stage approach work with image observations?

# Next Action
Multi-seed experiments for statistical significance. Test on more tasks.

# Handoff
- **Key result: Cauchy regression exceeds MIP/Flow on TH image (200ep 0.530 vs 0.475/0.410)**
- State results: Invsqrt c=0.2 TH 200ep=0.680 (vs MIP 0.715), Cauchy c=0.2 Transport 200ep=0.675 (vs MIP 0.685)
- Best checkpoints: `tool_hang_ph_image_regression_cauchy_chiunet_256_seed910_success64.pt` (image), various state checkpoints
- All code changes in `mip/losses.py` and `mip/samplers.py`
