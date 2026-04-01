# Global Context

## Project Goal
MIP (Minimum Iterative Policy) - a PyTorch-based RL framework for behavior cloning with flow matching. Supports 11 loss types including standard flow matching, MIP, self-distillation variants, and regression. Integrates with Robomimic datasets/environments for robotic manipulation.

## Repository Structure
- `mip/` - Core library (agent, flow_map, interpolant, samplers, losses, config)
- `mip/networks/` - Network architectures (mlp, vanilla_mlp, etc.)
- `mip/encoders.py` - Observation encoders (identity, MLP, image)
- `mip/datasets/` - Dataset loading (Robomimic HDF5)
- `mip/envs/` - Environment wrappers (lowdim, image)
- `examples/` - Training scripts and Hydra configs
- `examples/configs/` - Config groups: task/, network/, optimization/, log/

## Conventions
- Uses uv for dependency management; all commands via `uv run`
- Hydra for configuration
- Networks inherit from BaseNetwork, take (x, s, t, condition), return (action, scalar)
- Code quality: ruff format + ruff check

## Constraints
- No DDPM-style diffusion; framework is based on stochastic interpolants (continuous time)
- All obs/actions normalized via dataset normalizers during training
