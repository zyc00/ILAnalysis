# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Implementation of **"Much Ado About Noising: Dispelling the Myths of Generative Robotic Control"** (arXiv:2512.01809). A PyTorch framework for behavior cloning with flow matching and related generative models. Supports multiple training objectives (flow, MIP, regression, consistency models, self-distillation variants) across Robomimic, Kitchen, and PushT benchmarks.

- Paper: https://arxiv.org/abs/2512.01809
- Dataset: https://huggingface.co/datasets/ChaoyiPan/mip-dataset
- Checkpoints: https://huggingface.co/ChaoyiPan/mip-checkpoints

## Environment

This project uses **uv** for dependency management. All commands must be run through `uv run` to use the project's virtual environment.

## Prerequisites

```bash
# Headless rendering (required on servers without display)
export MUJOCO_GL=egl

# System dependencies for MuJoCo rendering (if not installed)
sudo apt-get install -y libglew-dev libosmesa6-dev patchelf

# Kitchen tasks require specific MuJoCo version
uv pip install "mujoco==3.1.6"
```

## Commands

### Setup
```bash
uv sync
uv sync --extra dev  # with dev dependencies
```

### Training
```bash
# Robomimic (state observations)
uv run examples/train_robomimic.py \
    task=lift_ph_state \
    network=chiunet \
    optimization.loss_type=flow \
    log.wandb_mode=online

# Robomimic (image observations)
uv run examples/train_robomimic.py \
    task=lift_ph_image \
    network=chiunet \
    optimization.batch_size=256

# Kitchen / PushT
uv run examples/train_kitchen.py task=kitchen_state
uv run examples/train_pusht.py task=pusht_state

# Debug mode (quick test)
uv run examples/train_robomimic.py -cn exps/debug.yaml

# Multi-run sweep
uv run examples/train_robomimic.py task=lift_ph_state,can_ph_state --multirun
```

### Evaluation
```bash
# Evaluate checkpoint (abs action space, used in paper)
uv run examples/train_robomimic.py \
    task=lift_ph_state_abs \
    mode=eval \
    optimization.model_path="/path/to/checkpoint.pt"

# Evaluate legacy checkpoint (delta_legacy action space)
uv run examples/train_robomimic.py \
    task=lift_ph_state_delta_legacy \
    mode=eval \
    optimization.model_path="/path/to/checkpoint.pt"
```

### Testing
```bash
uv run pytest                          # all tests
uv run pytest mip/agent_test.py        # specific file
uv run pytest -v                       # verbose
```

### Code Quality
```bash
uv run ruff format .
uv run ruff check .
uv run ruff check --fix .
```

## Reproducibility Note

This codebase has migrated to latest dependencies and undergone code cleanup. Results may not exactly match paper numbers, but trends and conclusions hold. Original results used CleanDiffuser robomimic environment.

## Architecture

### Core Components

1. **Agent System** (`mip/agent.py`)
   - `TrainingAgent`: Manages flow matching model training with EMA updates
   - Handles observation encoding, flow map learning, and sampling
   - Automatically selects encoder based on network config

2. **Flow Matching Framework**
   - `mip/flow_map.py`: Neural network that learns the velocity field
   - `mip/interpolant.py`: Interpolation between noise and data distributions
   - `mip/samplers.py`: Various sampling strategies (Euler, Heun, etc.)
   - `mip/losses.py`: Loss functions for flow matching training

3. **Network Architecture** (`mip/networks/`)
   - All networks inherit from `BaseNetwork` and follow a consistent interface
   - Networks take (x, s, t, condition) and return (action, scalar) tuple
   - Available networks: `mlp`, `vanilla_mlp`, `chitransformer`, `chiunet`, `sudeepdit`, `jannerunet`, `rnn`, `vanilla_rnn`
   - Networks are configured via `network_utils.get_network()`

4. **Encoders** (`mip/encoders.py`)
   - `IdentityEncoder`: Pass-through for state observations
   - `MLPEncoder`: Multi-layer encoding for state observations
   - `MultiImageObsEncoder`: CNN-based encoder for image observations
   - Encoder selection is automatic based on `obs_type` and `encoder_type`

5. **Dataset Pipeline** (`mip/datasets/`)
   - `robomimic_dataset.py`: Handles Robomimic HDF5 dataset loading
   - Supports both state and image observations
   - Includes action/observation normalization
   - Can load from HuggingFace or local paths

6. **Environment Wrappers** (`mip/envs/`)
   - `robomimic_env.py`: Base environment wrapper
   - `robomimic_lowdim_wrapper.py`: State-based observations
   - `robomimic_image_wrapper.py`: Image-based observations with frame stacking

7. **Configuration System**
   - Uses Hydra for hierarchical configuration
   - Config files in `examples/configs/`
   - Main config structure: `task`, `network`, `optimization`, `log`
   - Config dataclasses in `mip/config.py`

### Training Pipeline

The training flow (`examples/train_robomimic.py`):
1. Loads Hydra configuration
2. Creates vectorized environments
3. Initializes dataset with normalizers
4. Creates `TrainingAgent` with flow map and encoder
5. Runs training loop with:
   - Batch sampling from dataloader
   - Flow matching loss computation
   - Gradient updates with optional EMA
   - Periodic evaluation on environment
   - Metric logging to Weights & Biases

### Key Design Patterns

- **Modular Networks**: Networks (`mip/networks/`) are separate from agents
- **Encoder-Decoder**: Separate observation encoder from action decoder (flow map)
- **Dual Output**: Networks output both action predictions and scalar values for enhanced learning
- **Normalization**: All observations/actions normalized during training via dataset normalizers
- **Vectorized Environments**: Supports parallel environment execution with `make_vec_env()`
- **Configurable Sampling**: Multiple ODE solvers for inference
- **EMA Updates**: Exponential moving average for stable training

## Configuration Structure

The configuration uses Hydra with these main groups:
- `task/`: Environment and dataset settings (lift, lift_image, etc.)
- `network/`: Neural network architectures (mlp, vanilla_mlp, etc.)
- `optimization/`: Training hyperparameters
- `log/`: Logging and evaluation settings

Key configuration parameters:
- `task.obs_type`: "state" or "image" (determines encoder type)
- `task.horizon`: Action prediction horizon (typically 10; ChiUNet rounds up to power of 2)
- `task.obs_steps`: Observation history length (typically 2)
- `task.act_steps`: Action execution steps (typically 8)
- `optimization.loss_type`: Training objective (see below)
- `optimization.gradient_steps`: Total training steps (default 300k)
- `optimization.batch_size`: Training batch size (default 1024)
- `network.network_type`: Network architecture selection
- `network.emb_dim`: Embedding dimension for networks
- `network.num_layers`: Number of network layers

## Supported Training Objectives

- `flow`: Standard continuous normalizing flow (9 NFEs at inference)
- `regression`: Direct supervised learning baseline (1 NFE)
- `straight_flow`: Flow variant with stochasticity injection only (1 NFE)
- `mip`: Minimum Iterative Policy — two-step sampling (2 NFEs)
- `tsd`: Two-Stage Denoising (2 NFEs)
- `ctm`: Consistency Trajectory Model (2 NFEs, requires 2x training time)
- `lmd`: Lagrangian Map Distillation
- `psd`: Progressive Self-Distillation
- `lsd`: Lagrangian Self-Distillation
- `esd`: Euler Self-Distillation
- `mf`: Mean Flow

## Action Space Variants

Task configs exist in multiple action space variants:
- `*_state` / `*_image`: Default (abs action)
- `*_state_abs`: Explicit absolute action
- `*_state_delta`: Delta action space
- `*_state_delta_legacy`: Legacy delta (some released checkpoints use this)
- `*_state_rel`: Relative action space

Paper results use `abs` action space. Released checkpoints may use `delta_legacy`.

## Known Issues

- CUDA graphs not supported for image-based tasks (requires static tensor shapes)
- Kitchen tasks require MuJoCo 3.1.6
- `MUJOCO_GL=egl` required on headless machines (set in train script as `osmesa` by default; override with env var if EGL available)