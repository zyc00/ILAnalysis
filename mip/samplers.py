"""Sampler for different training objectives.

Author: Chaoyi Pan
Date: 2025-10-03
"""

import numpy as np
import torch

from mip.config import OptimizationConfig
from mip.encoders import BaseEncoder
from mip.flow_map import FlowMap
from mip.torch_utils import at_least_ndim


def get_default_step_list(loss_type: str):
    if loss_type in ["flow", "ctm", "lmd", "psd", "lsd", "esd", "mf"]:
        return 3 ** np.arange(2, -1, -1)
    elif loss_type in ["regression", "regression_obs_aug", "regression_log", "regression_sqrt", "regression_truncated", "regression_cauchy", "regression_cauchy_adaptive", "regression_cauchy_clamp", "regression_cauchy_jac", "regression_cauchy_mse", "regression_cauchy_norm", "regression_geman_adaptive", "regression_distill", "regression_invsqrt", "regression_invsqrt_clamp", "regression_invsqrt_clamp_norm", "regression_power", "regression_quartroot", "regression_tanh", "regression_geman", "regression_welsch", "regression_berhu", "regression_arm_only", "regression_xyz_only", "regression_grip_only", "regression_refine", "regression_per_dim", "mip", "mip_coarse_noise", "mip_stage2", "mip_stage2_coarse", "mip_stage2_coarse_noise", "mip_stage2_coarse_cauchy", "mip_stage2_coarse_noise_noobs", "regression_two_step", "regression_two_step_noise", "regression_two_step_ln", "tsd", "rr", "straight_flow"]:
        return [1]
    else:
        raise NotImplementedError(f"Loss type {loss_type} not implemented.")


def get_sampler(loss_type: str):
    if loss_type == "flow":
        return ode_sampler
    elif loss_type in ["regression", "regression_obs_aug", "regression_log", "regression_sqrt", "regression_truncated", "regression_cauchy", "regression_cauchy_adaptive", "regression_cauchy_clamp", "regression_cauchy_jac", "regression_cauchy_mse", "regression_cauchy_norm", "regression_geman_adaptive", "regression_distill", "regression_invsqrt", "regression_invsqrt_clamp", "regression_invsqrt_clamp_norm", "regression_power", "regression_quartroot", "regression_tanh", "regression_geman", "regression_welsch", "regression_berhu", "regression_arm_only", "regression_xyz_only", "regression_grip_only", "straight_flow"]:
        return regression_sampler
    elif loss_type == "regression_refine":
        return regression_refine_sampler
    elif loss_type == "mip_stage2_coarse_cauchy":
        return mip_stage2_sampler
    elif loss_type == "mip_stage2_coarse_noise_noobs":
        return mip_stage2_noobs_sampler
    elif loss_type in ["mip_stage2", "mip_stage2_coarse", "mip_stage2_coarse_noise", "regression_two_step", "regression_two_step_noise", "regression_two_step_ln"]:
        return mip_stage2_ln_sampler
    elif loss_type == "regression_per_dim":
        return regression_per_dim_sampler
    elif loss_type in ["tsd", "mip", "mip_coarse_noise", "regression_cauchy_two_step", "rr"]:
        return mip_sampler
    elif loss_type in ["lmd", "ctm", "psd", "lsd", "esd", "mf"]:
        return flow_map_sampler
    else:
        raise NotImplementedError(f"Loss type {loss_type} not implemented.")


def ode_sampler(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    act_0: torch.Tensor,
    obs: torch.Tensor,
):
    num_steps = config.num_steps
    sample_mode = config.sample_mode
    t_schedule = np.linspace(0, 1, num_steps + 1)
    if sample_mode == "stochastic":
        act_s = torch.randn_like(act_0, device=act_0.device)
    else:
        act_s = torch.zeros_like(act_0, device=act_0.device)
    obs_emb = encoder(obs, None)
    bs = act_0.shape[0]
    for i in range(num_steps):
        s_val = t_schedule[i]
        t_val = t_schedule[i + 1]
        s = torch.full((bs,), s_val, device=act_0.device)
        t = torch.full((bs,), t_val, device=act_0.device)
        b_s = flow_map.get_velocity(s, act_s, obs_emb)
        s_expanded = at_least_ndim(s, act_s.dim())
        t_expanded = at_least_ndim(t, act_s.dim())
        act_s = act_s + b_s * (t_expanded - s_expanded)
    act = act_s
    return act


def flow_map_sampler(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    act_0: torch.Tensor,
    obs: torch.Tensor,
):
    """This function is designed for flow map sampler, i.e. for the distilled shortcut model.

    Args:
        config (OptimizationConfig): the configuration
        flow_map (FlowMap): the flow map
        encoder (BaseEncoder): the encoder
        act_0 (torch.Tensor): the initial action
        obs (torch.Tensor): the observation

    Returns:
        torch.Tensor: the sampled action
    """
    num_steps = config.num_steps
    sample_mode = config.sample_mode
    t_schedule = np.linspace(0, 1, num_steps + 1)
    if sample_mode == "stochastic":
        act_s = torch.randn_like(act_0, device=act_0.device)
    else:
        act_s = torch.zeros_like(act_0, device=act_0.device)
    obs_emb = encoder(obs, None)
    bs = act_0.shape[0]
    for i in range(num_steps):
        s_val = t_schedule[i]
        t_val = t_schedule[i + 1]
        s = torch.full((bs,), s_val, device=act_0.device)
        t = torch.full((bs,), t_val, device=act_0.device)
        act_s = flow_map(s, t, act_s, obs_emb)
    act = act_s
    return act


def regression_sampler(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    act_0: torch.Tensor,
    obs: torch.Tensor,
):
    bs = act_0.shape[0]
    act_zeros = torch.zeros_like(act_0, device=act_0.device)
    t = torch.zeros(bs, device=act_0.device)
    obs_emb = encoder(obs, None)
    act = flow_map.get_velocity(t, act_zeros, obs_emb)
    return act


def mip_stage2_sampler(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    act_0: torch.Tensor,
    obs: torch.Tensor,
):
    """Two-step: regression (reference_net + reference_encoder), then stage2 (net + encoder)."""
    bs = act_0.shape[0]
    act_zeros = torch.zeros_like(act_0, device=act_0.device)
    t0 = torch.zeros(bs, device=act_0.device)
    t1 = torch.full((bs,), config.t_two_step, device=act_0.device)

    # Step 1: use reference_encoder for reference_net (decoupled)
    ref_encoder = flow_map.reference_encoder
    if ref_encoder is not None:
        with torch.no_grad():
            ref_obs_emb = ref_encoder(obs, None)
            coarse = flow_map.get_reference_velocity(t0, act_zeros, ref_obs_emb)
    else:
        obs_emb = encoder(obs, None)
        with torch.no_grad():
            coarse = flow_map.get_reference_velocity(t0, act_zeros, obs_emb)

    # Step 2: use stage2's own encoder
    obs_emb = encoder(obs, None)
    refined = flow_map.get_velocity(t1, coarse, obs_emb)

    return refined


def mip_stage2_noobs_sampler(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    act_0: torch.Tensor,
    obs: torch.Tensor,
):
    """Two-step: pass1 with obs, pass2 with zeroed obs."""
    bs = act_0.shape[0]
    act_zeros = torch.zeros_like(act_0, device=act_0.device)
    t0 = torch.zeros(bs, device=act_0.device)
    t1 = torch.full((bs,), config.t_two_step, device=act_0.device)

    ref_encoder = flow_map.reference_encoder
    if ref_encoder is not None:
        with torch.no_grad():
            ref_obs_emb = ref_encoder(obs, None)
            coarse = flow_map.get_reference_velocity(t0, act_zeros, ref_obs_emb)
    else:
        obs_emb = encoder(obs, None)
        with torch.no_grad():
            coarse = flow_map.get_reference_velocity(t0, act_zeros, obs_emb)

    # Step 2: zero obs
    obs_emb = encoder(obs, None)
    obs_emb = torch.zeros_like(obs_emb)
    refined = flow_map.get_velocity(t1, coarse, obs_emb)

    return refined


def mip_stage2_ln_sampler(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    act_0: torch.Tensor,
    obs: torch.Tensor,
):
    """Two-step with optional LayerNorm between passes."""
    bs = act_0.shape[0]
    act_zeros = torch.zeros_like(act_0, device=act_0.device)
    t0 = torch.zeros(bs, device=act_0.device)
    t1 = torch.full((bs,), config.t_two_step, device=act_0.device)

    ref_encoder = flow_map.reference_encoder
    if ref_encoder is not None:
        with torch.no_grad():
            ref_obs_emb = ref_encoder(obs, None)
            coarse = flow_map.get_reference_velocity(t0, act_zeros, ref_obs_emb)
    else:
        obs_emb = encoder(obs, None)
        with torch.no_grad():
            coarse = flow_map.get_reference_velocity(t0, act_zeros, obs_emb)

    # Apply LayerNorm if present
    if flow_map.inter_layer_norm is not None:
        coarse = flow_map.inter_layer_norm(coarse)

    obs_emb = encoder(obs, None)
    refined = flow_map.get_velocity(t1, coarse, obs_emb)
    return refined


def regression_refine_sampler(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    act_0: torch.Tensor,
    obs: torch.Tensor,
):
    """Two-stage: coarse from reference_net, then refine."""
    bs = act_0.shape[0]
    act_zeros = torch.zeros_like(act_0, device=act_0.device)
    t = torch.zeros(bs, device=act_0.device)
    obs_emb = encoder(obs, None)

    # Stage 1: coarse prediction from frozen reference net
    with torch.no_grad():
        coarse = flow_map.get_reference_velocity(t, act_zeros, obs_emb)

    # Stage 2: refine
    refined = flow_map.get_velocity(t, coarse, obs_emb)
    return refined


def regression_per_dim_sampler(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    act_0: torch.Tensor,
    obs: torch.Tensor,
):
    """Regression sampler that undoes per-dim target scaling."""
    bs = act_0.shape[0]
    act_zeros = torch.zeros_like(act_0, device=act_0.device)
    t = torch.zeros(bs, device=act_0.device)
    obs_emb = encoder(obs, None)
    act = flow_map.get_velocity(t, act_zeros, obs_emb)

    # Undo target scaling: network predicts act*scale, so divide by scale
    scale = getattr(config, "dim_target_scale", None)
    if scale is not None:
        scale_t = torch.tensor(scale, device=act.device, dtype=act.dtype)
        act = act / scale_t

    return act


def mip_sampler(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    act_0: torch.Tensor,
    obs: torch.Tensor,
):
    """Simplified minimum iterative policy
    Note that now the first step prediction is not scaled by t_two_step,
    """
    bs = act_0.shape[0]
    s = torch.zeros((bs,), device=act_0.device)
    t = torch.full((bs,), config.t_two_step, device=act_0.device)

    obs_emb = encoder(obs, None)

    act_0 = torch.zeros_like(act_0, device=act_0.device)
    act_pred_0 = flow_map.get_velocity(s, act_0, obs_emb)
    # NOTE: now the first step prediction is not scaled by t_two_step,
    # if you want the original form, you can use the mip_origin_sampler
    act_pred_1 = flow_map.get_velocity(t, act_pred_0, obs_emb)

    act = act_pred_1
    return act


def mip_origin_sampler(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    act_0: torch.Tensor,
    obs: torch.Tensor,
):
    """Original minimum iterative policy"""
    bs = act_0.shape[0]
    s = torch.zeros((bs,), device=act_0.device)
    t = torch.full((bs,), config.t_two_step, device=act_0.device)
    obs_emb = encoder(obs, None)

    act_0 = torch.zeros_like(act_0, device=act_0.device)
    act_pred_0 = flow_map.get_velocity(s, act_0, obs_emb)
    # this is the original form in the paper
    act_pred_1 = flow_map.get_velocity(t, act_pred_0 * config.t_two_step, obs_emb)

    act = act_pred_1
    return act
