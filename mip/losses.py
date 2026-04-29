"""Losses for iterative policy training."""

from collections.abc import Callable

import torch
import torch.nn.functional as F

from mip.config import OptimizationConfig
from mip.encoders import BaseEncoder
from mip.flow_map import FlowMap
from mip.interpolant import Interpolant


def get_norm(x: torch.Tensor, norm_type: str) -> torch.Tensor:
    if norm_type == "l2":
        # squared L2 (no sqrt)
        return torch.sum(x * x, dim=-1)
    elif norm_type == "l1":
        return torch.sum(torch.abs(x), dim=-1)
    elif norm_type == "smooth_l1":
        # per-element smooth L1, then sum over last dim
        return torch.sum(
            F.smooth_l1_loss(x, torch.zeros_like(x), reduction="none"), dim=-1
        )
    else:
        raise NotImplementedError(f"Norm type {norm_type} not implemented.")


def get_loss_fn(loss_type: str) -> Callable:
    if loss_type == "flow":
        return flow_loss
    elif loss_type == "regression":
        return regression_loss
    elif loss_type == "regression_obs_aug":
        return regression_obs_aug_loss
    elif loss_type == "regression_log":
        return regression_log_loss
    elif loss_type == "regression_sqrt":
        return regression_sqrt_loss
    elif loss_type == "regression_truncated":
        return regression_truncated_loss
    elif loss_type == "regression_cauchy":
        return regression_cauchy_loss
    elif loss_type == "regression_cauchy_adaptive":
        return regression_cauchy_adaptive_loss
    elif loss_type == "regression_geman_adaptive":
        return regression_geman_adaptive_loss
    elif loss_type == "regression_invsqrt":
        return regression_invsqrt_loss
    elif loss_type == "regression_invsqrt_clamp":
        return regression_invsqrt_clamp_loss
    elif loss_type == "regression_cauchy_clamp":
        return regression_cauchy_clamp_loss
    elif loss_type == "regression_cauchy_norm":
        return regression_cauchy_norm_loss
    elif loss_type == "regression_invsqrt_clamp_norm":
        return regression_invsqrt_clamp_norm_loss
    elif loss_type == "regression_power":
        return regression_power_loss
    elif loss_type == "regression_quartroot":
        return regression_quartroot_loss
    elif loss_type == "regression_distill":
        return regression_distill_loss
    elif loss_type == "regression_tanh":
        return regression_tanh_loss
    elif loss_type == "regression_geman":
        return regression_geman_loss
    elif loss_type == "regression_welsch":
        return regression_welsch_loss
    elif loss_type == "regression_cauchy_mse":
        return regression_cauchy_mse_loss
    elif loss_type == "regression_cauchy_jac":
        return regression_cauchy_jac_loss
    elif loss_type == "regression_berhu":
        return regression_berhu_loss
    elif loss_type == "regression_arm_only":
        return regression_arm_only_loss
    elif loss_type == "regression_xyz_only":
        return regression_xyz_only_loss
    elif loss_type == "regression_grip_only":
        return regression_grip_only_loss
    elif loss_type == "mip_stage2":
        return mip_stage2_loss
    elif loss_type == "mip_stage2_coarse":
        return mip_stage2_coarse_loss
    elif loss_type == "mip_stage2_coarse_noise":
        return mip_stage2_coarse_noise_loss
    elif loss_type == "regression_two_step":
        return regression_two_step_loss
    elif loss_type == "regression_two_step_noise":
        return regression_two_step_noise_loss
    elif loss_type == "regression_two_step_ln":
        return regression_two_step_ln_loss
    elif loss_type == "regression_refine":
        return regression_refine_loss
    elif loss_type == "regression_per_dim":
        return regression_per_dim_loss
    elif loss_type == "mip_stage2_coarse_cauchy":
        return mip_stage2_coarse_cauchy_loss
    elif loss_type == "regression_cauchy_two_step":
        return regression_cauchy_two_step_loss
    elif loss_type == "mip_stage2_coarse_noise_noobs":
        return mip_stage2_coarse_noise_noobs_loss
    elif loss_type == "rr":
        return rr_loss
    elif loss_type == "straight_flow":
        return straight_flow_loss
    elif loss_type == "tsd":
        return tsd_loss
    elif loss_type == "mip":
        return mip_loss
    elif loss_type == "mip_coarse_noise":
        return mip_coarse_noise_loss
    elif loss_type == "lmd":
        return lmd_loss
    elif loss_type == "ctm":
        return ctm_loss
    elif loss_type == "psd":
        return psd_loss
    elif loss_type == "lsd":
        return lsd_loss
    elif loss_type == "esd":
        return esd_loss
    elif loss_type == "mf":
        return mf_loss
    else:
        raise NotImplementedError(f"Loss type {loss_type} not implemented.")


def flow_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Flow model loss, matching the velocity field.

    Args:
        flow_map (FlowMap): the flow map
        interp (Interpolant): the interpolant
        obs (torch.Tensor): the target state
        obs (torch.Tensor): the label
        delta_t (torch.Tensor): the time step difference, used for flow map / shortcut model / consistency training only.

    Returns:
        float: the loss
    """
    # sample - use empty+uniform_/normal_ for CUDA graph compatibility
    t = torch.empty_like(delta_t).uniform_(0, 1)
    act_0 = torch.empty_like(act).normal_(0, 1)
    act_1 = act

    # get condition
    obs_emb = encoder(obs, None)

    # predict
    act_t = interp.calc_It(t, act_0, act_1)
    act_t_dot = interp.calc_It_dot(t, act_0, act_1)
    b_t = flow_map.get_velocity(t, act_t, obs_emb)

    # compute loss
    loss = get_norm(b_t - act_t_dot, config.norm_type)
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}


def regression_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Standard regression loss."""
    # sample
    t = torch.zeros_like(delta_t, device=delta_t.device)
    act_0 = torch.zeros_like(act, device=act.device)

    # get condition
    obs_emb = encoder(obs, None)

    # predict
    act_pred = flow_map.get_velocity(t, act_0, obs_emb)

    # compute loss
    loss = get_norm(act_pred - act, config.norm_type)
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}


def regression_log_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Regression with log(|error| + eps) loss."""
    t = torch.zeros_like(delta_t, device=delta_t.device)
    act_0 = torch.zeros_like(act, device=act.device)
    obs_emb = encoder(obs, None)
    act_pred = flow_map.get_velocity(t, act_0, obs_emb)

    eps = 1e-6
    loss = torch.log(torch.abs(act_pred - act) + eps)
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}


def regression_sqrt_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Regression with sqrt(|error|) loss — |e|^0.5."""
    t = torch.zeros_like(delta_t, device=delta_t.device)
    act_0 = torch.zeros_like(act, device=act.device)
    obs_emb = encoder(obs, None)
    act_pred = flow_map.get_velocity(t, act_0, obs_emb)

    loss = torch.sqrt(torch.abs(act_pred - act) + 1e-8)
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}


def regression_truncated_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Regression with truncated MSE — cap per-element error at threshold."""
    t = torch.zeros_like(delta_t, device=delta_t.device)
    act_0 = torch.zeros_like(act, device=act.device)
    obs_emb = encoder(obs, None)
    act_pred = flow_map.get_velocity(t, act_0, obs_emb)

    se = (act_pred - act) ** 2
    threshold = (1 - config.t_two_step) ** 2  # reuse t_two_step as threshold control
    loss = torch.clamp(se, max=threshold)
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}


# Module-level state for adaptive c EMA tracking
_adaptive_c_ema: dict = {}


def _compute_adaptive_c(key: str, r: torch.Tensor, q: float, beta: float, kappa: float) -> float:
    """EMA of q-quantile of residual norms. Returns scalar c_t."""
    with torch.no_grad():
        quantile_val = torch.quantile(r.flatten().float(), q).item()
    if key not in _adaptive_c_ema:
        _adaptive_c_ema[key] = quantile_val
    _adaptive_c_ema[key] = beta * _adaptive_c_ema[key] + (1 - beta) * quantile_val
    return _adaptive_c_ema[key] * kappa


def regression_cauchy_adaptive_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Adaptive Cauchy: L_i = c_t² * log(1 + (r_i/c_t)²), r_i = ||e_i||_2 per sample.

    c_t tracks EMA of q-quantile of sample residual norms (stopgrad).
    q controlled by t_two_step (e.g., t_two_step=0.7 → q=0.7 quantile).
    """
    t = torch.zeros_like(delta_t, device=delta_t.device)
    act_0 = torch.zeros_like(act, device=act.device)
    obs_emb = encoder(obs, None)
    act_pred = flow_map.get_velocity(t, act_0, obs_emb)

    # Per-sample residual L2 norm over (horizon, act_dim)
    e = act_pred - act  # (B, H, D)
    r = (e ** 2).flatten(start_dim=1).sum(dim=-1).sqrt()  # (B,)

    q = config.t_two_step  # reuse as quantile
    beta = 0.99
    kappa = 1.0
    c_t = _compute_adaptive_c("cauchy_adaptive", r, q=q, beta=beta, kappa=kappa)

    # L = c_t^2 * log(1 + (r/c_t)^2)
    loss = (c_t ** 2) * torch.log(1 + (r / c_t) ** 2)
    loss = config.loss_scale * loss.mean()
    return loss, {"c_t": c_t}


def regression_geman_adaptive_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Adaptive Geman-McClure: L_i = r_i² / (1 + (r_i/c_t)²)."""
    t = torch.zeros_like(delta_t, device=delta_t.device)
    act_0 = torch.zeros_like(act, device=act.device)
    obs_emb = encoder(obs, None)
    act_pred = flow_map.get_velocity(t, act_0, obs_emb)

    e = act_pred - act
    r = (e ** 2).flatten(start_dim=1).sum(dim=-1).sqrt()

    q = config.t_two_step
    beta = 0.99
    kappa = 1.0
    c_t = _compute_adaptive_c("geman_adaptive", r, q=q, beta=beta, kappa=kappa)

    # L = r^2 / (1 + (r/c_t)^2) = c_t^2 * (r/c_t)^2 / (1 + (r/c_t)^2)
    loss = (r ** 2) / (1 + (r / c_t) ** 2)
    loss = config.loss_scale * loss.mean()
    return loss, {"c_t": c_t}


def regression_cauchy_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Regression with Cauchy/Lorentzian loss — log(1 + (e/c)^2)."""
    t = torch.zeros_like(delta_t, device=delta_t.device)
    act_0 = torch.zeros_like(act, device=act.device)
    obs_emb = encoder(obs, None)
    act_pred = flow_map.get_velocity(t, act_0, obs_emb)

    c = 1 - config.t_two_step  # scale parameter, reuse t_two_step
    loss = torch.log(1 + ((act_pred - act) / c) ** 2)
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}


def regression_invsqrt_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Regression with inverse sqrt loss — 1 - 1/sqrt(1+(e/c)²). Gradient decays ~1/e²."""
    t = torch.zeros_like(delta_t, device=delta_t.device)
    act_0 = torch.zeros_like(act, device=act.device)
    obs_emb = encoder(obs, None)
    act_pred = flow_map.get_velocity(t, act_0, obs_emb)

    e2 = (act_pred - act) ** 2
    c2 = (1 - config.t_two_step) ** 2
    loss = 1 - 1 / torch.sqrt(1 + e2 / c2)
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}


def regression_cauchy_clamp_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Cauchy with clamped gradient for large errors. stopgrad(w)*|e|, w=max(cauchy_grad, clamp_min)."""
    t = torch.zeros_like(delta_t, device=delta_t.device)
    act_0 = torch.zeros_like(act, device=act.device)
    obs_emb = encoder(obs, None)
    act_pred = flow_map.get_velocity(t, act_0, obs_emb)

    e = act_pred - act
    abs_e = e.abs()
    c = 0.1  # fixed cauchy scale

    # cauchy gradient: 2|e|/(c² + e²)
    w = 2 * abs_e / (c ** 2 + abs_e ** 2)

    # clamp only past peak (e > c)
    clamp_min = 1 - config.t_two_step  # reuse t_two_step: t=0.5→clamp=0.5, t=0→clamp=1.0
    w = torch.where(abs_e > c, torch.clamp(w, min=clamp_min), w)

    loss = w.detach() * abs_e
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}


def regression_cauchy_norm_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Cauchy on ||e||² — whole-vector mode selection."""
    t = torch.zeros_like(delta_t, device=delta_t.device)
    act_0 = torch.zeros_like(act, device=act.device)
    obs_emb = encoder(obs, None)
    act_pred = flow_map.get_velocity(t, act_0, obs_emb)

    c = 1 - config.t_two_step
    # ||e||² per sample per timestep: (batch, horizon)
    e2 = ((act_pred - act) ** 2).sum(dim=-1)
    loss = torch.log(1 + e2 / (c ** 2))
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}


def regression_invsqrt_clamp_norm_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Invsqrt on ||e|| with clamp — whole-vector mode selection + large error floor."""
    t = torch.zeros_like(delta_t, device=delta_t.device)
    act_0 = torch.zeros_like(act, device=act.device)
    obs_emb = encoder(obs, None)
    act_pred = flow_map.get_velocity(t, act_0, obs_emb)

    e = act_pred - act
    # ||e|| per sample per timestep
    norm_e = (e ** 2).sum(dim=-1, keepdim=True).sqrt()  # (B, H, 1)
    c = 1 - config.t_two_step

    # invsqrt gradient on norm: norm_e / (c² * (1 + (norm_e/c)²)^(3/2))
    ne2c2 = (norm_e / c) ** 2
    w = norm_e / (c ** 2 * (1 + ne2c2).pow(1.5))

    # clamp only past peak
    peak_e = c / (2 ** 0.5)
    w = torch.where(norm_e > peak_e, torch.clamp(w, min=0.5), w)

    # L = stopgrad(w/||e||) * ||e||² = stopgrad(w) * ||e||
    # But we need per-element: scale e by w/||e|| so gradient direction is e/||e|| * w
    # Simpler: L = stopgrad(w) * ||e||
    loss = (w.detach() * norm_e).squeeze(-1)
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}


def regression_invsqrt_clamp_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Invsqrt gradient with clamp_min. L = stopgrad(w(e)) * |e|, w = max(invsqrt_grad, 0.5)."""
    t = torch.zeros_like(delta_t, device=delta_t.device)
    act_0 = torch.zeros_like(act, device=act.device)
    obs_emb = encoder(obs, None)
    act_pred = flow_map.get_velocity(t, act_0, obs_emb)

    e = act_pred - act
    abs_e = e.abs()
    c = 1 - config.t_two_step

    # invsqrt gradient: |e| / (c² * (1 + (e/c)²)^(3/2))
    e2c2 = (abs_e / c) ** 2
    w = abs_e / (c ** 2 * (1 + e2c2).pow(1.5))

    # clamp min only for large errors (past peak at e = c/√2)
    peak_e = c / (2 ** 0.5)
    w = torch.where(abs_e > peak_e, torch.clamp(w, min=0.5), w)

    # L = stopgrad(w) * |e|
    loss = w.detach() * abs_e
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}


def regression_power_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Regression with generalized power loss: 1 - 1/(1+(e/c)²)^(α/2). α=t_two_step."""
    t = torch.zeros_like(delta_t, device=delta_t.device)
    act_0 = torch.zeros_like(act, device=act.device)
    obs_emb = encoder(obs, None)
    act_pred = flow_map.get_velocity(t, act_0, obs_emb)

    alpha = config.t_two_step  # α controls decay: gradient ~ 1/e^(α+1)
    c = 0.2  # fixed scale
    e2c2 = ((act_pred - act) / c) ** 2
    loss = 1 - 1 / (1 + e2c2).pow(alpha / 2)
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}


def regression_distill_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
    reference_encoder: "BaseEncoder | None" = None,
) -> float:
    """Distill MIP teacher into single-pass regression student."""
    t0 = torch.zeros_like(delta_t, device=delta_t.device)
    t1 = torch.zeros_like(delta_t, device=delta_t.device) + config.t_two_step
    act_0 = torch.zeros_like(act, device=act.device)

    # Teacher: run MIP (2-step) with reference_net
    with torch.no_grad():
        if reference_encoder is not None:
            ref_obs_emb = reference_encoder(obs, None)
        else:
            ref_obs_emb = encoder(obs, None)
        teacher_coarse = flow_map.get_reference_velocity(t0, act_0, ref_obs_emb)
        teacher_refined = flow_map.get_reference_velocity(t1, teacher_coarse, ref_obs_emb)

    # Student: single pass regression
    obs_emb = encoder(obs, None)
    student_pred = flow_map.get_velocity(t0, act_0, obs_emb)

    # Cauchy on teacher output (c=0.1 fixed, good for mh)
    c = 0.1
    loss = torch.log(1 + ((student_pred - teacher_refined) / c) ** 2)
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}


def regression_quartroot_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Regression with (c²+e²)^(1/4) loss. Gradient decay ~1/e^0.5, milder than Cauchy."""
    t = torch.zeros_like(delta_t, device=delta_t.device)
    act_0 = torch.zeros_like(act, device=act.device)
    obs_emb = encoder(obs, None)
    act_pred = flow_map.get_velocity(t, act_0, obs_emb)

    c = 1 - config.t_two_step
    e2 = (act_pred - act) ** 2
    loss = (c ** 2 + e2).pow(0.25) - c ** 0.5
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}


def regression_tanh_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Regression with tanh loss — sigmoid saturation for large errors."""
    t = torch.zeros_like(delta_t, device=delta_t.device)
    act_0 = torch.zeros_like(act, device=act.device)
    obs_emb = encoder(obs, None)
    act_pred = flow_map.get_velocity(t, act_0, obs_emb)

    c = 1 - config.t_two_step
    a = 1.0 / (c ** 2)  # transition at |e| ≈ c
    loss = torch.tanh(a * (act_pred - act) ** 2)
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}


def regression_geman_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Regression with Geman-McClure loss — e²/(e²+c²), bounded."""
    t = torch.zeros_like(delta_t, device=delta_t.device)
    act_0 = torch.zeros_like(act, device=act.device)
    obs_emb = encoder(obs, None)
    act_pred = flow_map.get_velocity(t, act_0, obs_emb)

    e2 = (act_pred - act) ** 2
    c2 = (1 - config.t_two_step) ** 2
    loss = e2 / (e2 + c2)
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}


def regression_welsch_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Regression with Welsch loss — 1-exp(-e²/(2c²))."""
    t = torch.zeros_like(delta_t, device=delta_t.device)
    act_0 = torch.zeros_like(act, device=act.device)
    obs_emb = encoder(obs, None)
    act_pred = flow_map.get_velocity(t, act_0, obs_emb)

    e2 = (act_pred - act) ** 2
    c2 = (1 - config.t_two_step) ** 2
    loss = 1 - torch.exp(-e2 / (2 * c2))
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}


def regression_cauchy_jac_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Cauchy loss + Jacobian regularization for input robustness."""
    t = torch.zeros_like(delta_t, device=delta_t.device)
    act_0 = torch.zeros_like(act, device=act.device)

    obs_emb = encoder(obs, None)
    act_pred = flow_map.get_velocity(t, act_0, obs_emb)

    c = 0.2
    cauchy = torch.log(1 + ((act_pred - act) / c) ** 2)
    cauchy_loss = config.loss_scale * torch.mean(cauchy)

    # Jacobian reg w.r.t. obs_emb — gradients flow to both encoder and flow_map
    v = torch.randn_like(act_pred)
    Jv = torch.autograd.grad(
        outputs=(act_pred * v).sum(),
        inputs=obs_emb,
        create_graph=True,
        retain_graph=True,
    )[0]
    jac_reg = (Jv ** 2).mean()

    lam = 1 - config.t_two_step
    loss = cauchy_loss + lam * jac_reg

    return loss, {"jac_reg": jac_reg.item()}


def regression_cauchy_mse_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Regression with α*Cauchy + (1-α)*MSE. α = t_two_step (0.9 = mostly cauchy)."""
    t = torch.zeros_like(delta_t, device=delta_t.device)
    act_0 = torch.zeros_like(act, device=act.device)
    obs_emb = encoder(obs, None)
    act_pred = flow_map.get_velocity(t, act_0, obs_emb)

    e = act_pred - act
    alpha = config.t_two_step  # reuse as mixing ratio
    c = 0.1  # fixed cauchy scale
    cauchy = torch.log(1 + (e / c) ** 2)
    mse = e ** 2
    loss = alpha * cauchy + (1 - alpha) * mse
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}


def regression_berhu_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Regression with reverse Huber (berhu) loss."""
    t = torch.zeros_like(delta_t, device=delta_t.device)
    act_0 = torch.zeros_like(act, device=act.device)
    obs_emb = encoder(obs, None)
    act_pred = flow_map.get_velocity(t, act_0, obs_emb)

    abs_e = torch.abs(act_pred - act)
    delta = 1 - config.t_two_step  # threshold, reuse t_two_step
    small = abs_e <= delta
    loss = torch.where(small, abs_e, (abs_e ** 2 + delta ** 2) / (2 * delta))
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}


def regression_obs_aug_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Regression with Gaussian noise on obs as data augmentation."""
    t = torch.zeros_like(delta_t, device=delta_t.device)
    act_0 = torch.zeros_like(act, device=act.device)

    # Add noise to obs (obs is already normalized to ~[-1,1])
    if isinstance(obs, dict):
        obs_aug = {}
        for k, v in obs.items():
            obs_aug[k] = v + (1 - config.t_two_step) * torch.empty_like(v).normal_(0, 1)
    else:
        obs_aug = obs + (1 - config.t_two_step) * torch.empty_like(obs).normal_(0, 1)

    obs_emb = encoder(obs_aug, None)
    act_pred = flow_map.get_velocity(t, act_0, obs_emb)

    loss = get_norm(act_pred - act, config.norm_type)
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}


def regression_arm_only_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Regression loss on arm dims only (mask out gripper dims).

    Gripper dims are the last dim of each 10D arm block:
      - 10D (single arm): grip at dim 9
      - 20D (dual arm): grip at dim 9 and 19
    The full action is still predicted, but grip dims are excluded from loss.
    """
    t = torch.zeros_like(delta_t, device=delta_t.device)
    act_0 = torch.zeros_like(act, device=act.device)

    obs_emb = encoder(obs, None)
    act_pred = flow_map.get_velocity(t, act_0, obs_emb)

    # Build mask: 1 for arm dims, 0 for grip dims
    act_dim = act.shape[-1]
    mask = torch.ones(act_dim, device=act.device)
    if act_dim == 20:
        mask[9] = 0.0
        mask[19] = 0.0
    elif act_dim == 10:
        mask[9] = 0.0
    else:
        mask[-1] = 0.0  # assume last dim is grip

    # Apply mask before norm
    diff_masked = (act_pred - act) * mask
    loss = get_norm(diff_masked, config.norm_type)
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}


def regression_xyz_only_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Regression loss on xyz dims only (mask out rotation and gripper).

    For 10D: only dims 0,1,2 (xyz). For 20D: dims 0,1,2 and 10,11,12.
    """
    t = torch.zeros_like(delta_t, device=delta_t.device)
    act_0 = torch.zeros_like(act, device=act.device)

    obs_emb = encoder(obs, None)
    act_pred = flow_map.get_velocity(t, act_0, obs_emb)

    act_dim = act.shape[-1]
    mask = torch.zeros(act_dim, device=act.device)
    if act_dim == 20:
        mask[0:3] = 1.0
        mask[10:13] = 1.0
    else:
        mask[0:3] = 1.0

    diff_masked = (act_pred - act) * mask
    loss = get_norm(diff_masked, config.norm_type)
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}


def mip_stage2_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Pure MIP step 2 only: gt_action + noise → denoise to gt_action.

    Training: input = gt + (1-t)*noise, predict gt. No step 1 involved.
    Eval: replace gt with regression output, then denoise.
    reference_net is only used at eval time (in sampler), not during training.
    """
    t = torch.zeros_like(delta_t, device=delta_t.device) + config.t_two_step

    obs_emb = encoder(obs, None)

    # Input: gt + noise (pure MIP step 2 training)
    noise = torch.empty_like(act).normal_(0, 1)
    act_t = act + (1 - config.t_two_step) * noise

    # Predict gt from noisy gt
    act_pred = flow_map.get_velocity(t, act_t, obs_emb)

    loss = get_norm((act_pred - act) / (1 - config.t_two_step), config.norm_type)
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}


def mip_stage2_coarse_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
    reference_encoder: "BaseEncoder | None" = None,
) -> float:
    """Stage 2 trained on regression coarse output directly (no noise).

    Training: input = frozen regression output (using its own encoder), predict gt.
    Stage 2 uses its own encoder. No coupling.
    """
    t = torch.zeros_like(delta_t, device=delta_t.device) + config.t_two_step

    # Reference encoder for regression (frozen, decoupled)
    act_0 = torch.zeros_like(act, device=act.device)
    if reference_encoder is not None:
        with torch.no_grad():
            ref_obs_emb = reference_encoder(obs, None)
            coarse = flow_map.get_reference_velocity(
                torch.zeros_like(delta_t), act_0, ref_obs_emb
            )
    else:
        obs_emb_shared = encoder(obs, None)
        with torch.no_grad():
            coarse = flow_map.get_reference_velocity(
                torch.zeros_like(delta_t), act_0, obs_emb_shared
            )

    # Stage 2: own encoder, predict gt from coarse
    obs_emb = encoder(obs, None)
    act_pred = flow_map.get_velocity(t, coarse.detach(), obs_emb)

    loss = get_norm(act_pred - act, config.norm_type)
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}


def regression_two_step_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
    reference_encoder: "BaseEncoder | None" = None,
) -> float:
    """Two-step regression: both networks trainable, loss only on final output.

    Step 1: reference_encoder + reference_net (trainable): zeros → intermediate
    Step 2: encoder + net (trainable): intermediate → final
    Loss: |final - gt|²
    """
    t0 = torch.zeros_like(delta_t, device=delta_t.device)
    t1 = torch.zeros_like(delta_t, device=delta_t.device) + config.t_two_step
    act_0 = torch.zeros_like(act, device=act.device)

    # Step 1: reference encoder + reference net (both trainable)
    if reference_encoder is not None:
        ref_obs_emb = reference_encoder(obs, None)
    else:
        ref_obs_emb = encoder(obs, None)
    intermediate = flow_map.get_reference_velocity(t0, act_0, ref_obs_emb)

    # Step 2: main encoder + main net
    obs_emb = encoder(obs, None)
    final = flow_map.get_velocity(t1, intermediate, obs_emb)

    # Loss only on final output
    loss = get_norm(final - act, config.norm_type)
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}


def regression_two_step_ln_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
    reference_encoder: "BaseEncoder | None" = None,
) -> float:
    """Two-step regression with LayerNorm between passes. No noise. Both trainable."""
    t0 = torch.zeros_like(delta_t, device=delta_t.device)
    t1 = torch.zeros_like(delta_t, device=delta_t.device) + config.t_two_step
    act_0 = torch.zeros_like(act, device=act.device)

    if reference_encoder is not None:
        ref_obs_emb = reference_encoder(obs, None)
    else:
        ref_obs_emb = encoder(obs, None)
    intermediate = flow_map.get_reference_velocity(t0, act_0, ref_obs_emb)

    # LayerNorm between passes
    if flow_map.inter_layer_norm is not None:
        intermediate = flow_map.inter_layer_norm(intermediate)

    obs_emb = encoder(obs, None)
    final = flow_map.get_velocity(t1, intermediate, obs_emb)

    loss = get_norm(final - act, config.norm_type)
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}


def regression_two_step_noise_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
    reference_encoder: "BaseEncoder | None" = None,
) -> float:
    """Two-step regression with noise injection between steps.

    Same as regression_two_step but adds noise to intermediate output.
    Both networks trainable, loss only on final output.
    """
    t0 = torch.zeros_like(delta_t, device=delta_t.device)
    t1 = torch.zeros_like(delta_t, device=delta_t.device) + config.t_two_step
    act_0 = torch.zeros_like(act, device=act.device)

    # Step 1
    if reference_encoder is not None:
        ref_obs_emb = reference_encoder(obs, None)
    else:
        ref_obs_emb = encoder(obs, None)
    intermediate = flow_map.get_reference_velocity(t0, act_0, ref_obs_emb)

    # Add noise between steps
    noise = torch.empty_like(act).normal_(0, 1)
    intermediate_noisy = intermediate + (1 - config.t_two_step) * noise

    # Step 2
    obs_emb = encoder(obs, None)
    final = flow_map.get_velocity(t1, intermediate_noisy, obs_emb)

    # Loss only on final output
    loss = get_norm(final - act, config.norm_type)
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}


def mip_stage2_coarse_noise_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
    reference_encoder: "BaseEncoder | None" = None,
) -> float:
    """Stage 2 trained on regression coarse + noise, predict gt.

    Like mip_stage2_coarse but with noise added to coarse.
    """
    t = torch.zeros_like(delta_t, device=delta_t.device) + config.t_two_step

    act_0 = torch.zeros_like(act, device=act.device)
    if reference_encoder is not None:
        with torch.no_grad():
            ref_obs_emb = reference_encoder(obs, None)
            coarse = flow_map.get_reference_velocity(
                torch.zeros_like(delta_t), act_0, ref_obs_emb
            )
    else:
        obs_emb_shared = encoder(obs, None)
        with torch.no_grad():
            coarse = flow_map.get_reference_velocity(
                torch.zeros_like(delta_t), act_0, obs_emb_shared
            )

    # Add noise to coarse
    noise = torch.empty_like(act).normal_(0, 1)
    act_t = coarse.detach() + (1 - config.t_two_step) * noise

    obs_emb = encoder(obs, None)
    act_pred = flow_map.get_velocity(t, act_t, obs_emb)

    loss = get_norm((act_pred - act) / (1 - config.t_two_step), config.norm_type)
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}


def regression_cauchy_two_step_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Two-step cauchy: shared network, pass1 output feeds pass2, both cauchy supervised."""
    s = torch.zeros_like(delta_t, device=delta_t.device)
    t = torch.zeros_like(delta_t, device=delta_t.device) + config.t_two_step
    act_0 = torch.zeros_like(act, device=act.device)

    obs_emb = encoder(obs, None)

    act_pred_0 = flow_map.get_velocity(s, act_0, obs_emb)
    act_pred_1 = flow_map.get_velocity(t, act_pred_0.detach(), obs_emb)

    c = 1 - config.t_two_step
    loss0 = torch.log(1 + ((act_pred_0 - act) / c) ** 2)
    loss1 = torch.log(1 + ((act_pred_1 - act) / c) ** 2)
    loss = loss0 + loss1
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}


def mip_stage2_coarse_cauchy_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
    reference_encoder: "BaseEncoder | None" = None,
) -> float:
    """Stage 2: frozen regression coarse (no noise) + Cauchy loss."""
    t = torch.zeros_like(delta_t, device=delta_t.device) + config.t_two_step

    act_0 = torch.zeros_like(act, device=act.device)
    if reference_encoder is not None:
        with torch.no_grad():
            ref_obs_emb = reference_encoder(obs, None)
            coarse = flow_map.get_reference_velocity(
                torch.zeros_like(delta_t), act_0, ref_obs_emb
            )
    else:
        obs_emb_shared = encoder(obs, None)
        with torch.no_grad():
            coarse = flow_map.get_reference_velocity(
                torch.zeros_like(delta_t), act_0, obs_emb_shared
            )

    # No noise, just coarse
    act_t = coarse.detach()

    obs_emb = encoder(obs, None)
    act_pred = flow_map.get_velocity(t, act_t, obs_emb)

    # Cauchy loss instead of MSE
    c = 1 - config.t_two_step
    loss = torch.log(1 + ((act_pred - act) / c) ** 2)
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}


def mip_stage2_coarse_noise_noobs_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
    reference_encoder: "BaseEncoder | None" = None,
) -> float:
    """Stage 2 with zeroed obs — pass2 only sees coarse+noise, no obs."""
    t = torch.zeros_like(delta_t, device=delta_t.device) + config.t_two_step

    act_0 = torch.zeros_like(act, device=act.device)
    if reference_encoder is not None:
        with torch.no_grad():
            ref_obs_emb = reference_encoder(obs, None)
            coarse = flow_map.get_reference_velocity(
                torch.zeros_like(delta_t), act_0, ref_obs_emb
            )
    else:
        obs_emb_shared = encoder(obs, None)
        with torch.no_grad():
            coarse = flow_map.get_reference_velocity(
                torch.zeros_like(delta_t), act_0, obs_emb_shared
            )

    noise = torch.empty_like(act).normal_(0, 1)
    act_t = coarse.detach() + (1 - config.t_two_step) * noise

    # Zero out obs for pass2
    obs_emb = encoder(obs, None)
    obs_emb = torch.zeros_like(obs_emb)
    act_pred = flow_map.get_velocity(t, act_t, obs_emb)

    loss = get_norm((act_pred - act) / (1 - config.t_two_step), config.norm_type)
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}


def regression_refine_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Two-stage regression: refine stage-1 regression output.

    Stage 1 (frozen reference_net): obs → coarse action (regression, input=zeros)
    Stage 2 (training net): obs + coarse action → refined action

    reference_net must be set on flow_map before training.
    """
    bs = act.shape[0]
    t = torch.zeros(bs, device=act.device)

    obs_emb = encoder(obs, None)

    # Stage 1: get coarse prediction from frozen reference net (no grad)
    act_0 = torch.zeros_like(act, device=act.device)
    with torch.no_grad():
        coarse_pred = flow_map.get_reference_velocity(t, act_0, obs_emb)

    # Stage 2: refine using coarse_pred as input
    refined_pred = flow_map.get_velocity(t, coarse_pred.detach(), obs_emb)

    loss = get_norm(refined_pred - act, config.norm_type)
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}


def regression_grip_only_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Regression loss on gripper dims only.

    For 10D: only dim 9. For 20D: dims 9 and 19.
    """
    t = torch.zeros_like(delta_t, device=delta_t.device)
    act_0 = torch.zeros_like(act, device=act.device)

    obs_emb = encoder(obs, None)
    act_pred = flow_map.get_velocity(t, act_0, obs_emb)

    act_dim = act.shape[-1]
    mask = torch.zeros(act_dim, device=act.device)
    if act_dim == 20:
        mask[9] = 1.0
        mask[19] = 1.0
    elif act_dim == 10:
        mask[9] = 1.0
    else:
        mask[-1] = 1.0

    diff_masked = (act_pred - act) * mask
    loss = get_norm(diff_masked, config.norm_type)
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}


def regression_per_dim_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Regression loss with per-dimension target scaling.

    Uses config.dim_target_scale (list of floats) to scale targets per dim.
    E.g. dim_target_scale=[1,0.5,0.5,1,...] makes network predict y/2, z/2.
    At eval time, predictions for scaled dims must be divided by the scale.
    """
    t = torch.zeros_like(delta_t, device=delta_t.device)
    act_0 = torch.zeros_like(act, device=act.device)

    obs_emb = encoder(obs, None)

    # Scale targets
    scale = getattr(config, "dim_target_scale", None)
    act_scaled = act
    if scale is not None:
        scale_t = torch.tensor(scale, device=act.device, dtype=act.dtype)
        act_scaled = act * scale_t

    act_pred = flow_map.get_velocity(t, act_0, obs_emb)

    loss = get_norm(act_pred - act_scaled, config.norm_type)
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}

def straight_flow_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Straight flow loss."""
    # sample
    t = torch.zeros_like(delta_t, device=delta_t.device)

    # Major difference compared to regression: use random noise instead of zeros
    act_0 = torch.randn_like(act, device=act.device)

    # get condition
    obs_emb = encoder(obs, None)

    # predict
    act_pred = flow_map.get_velocity(t, act_0, obs_emb)

    # compute loss
    loss = get_norm(act_pred - act, config.norm_type)
    loss = config.loss_scale * torch.mean(loss)
    return loss, {}

def tsd_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Two step denoising loss."""
    # sample
    s = torch.zeros_like(delta_t, device=delta_t.device)
    t = torch.zeros_like(delta_t, device=delta_t.device) + config.t_two_step
    act_0 = torch.empty_like(act).normal_(0, 1)
    noise = torch.empty_like(act).normal_(0, 1)
    act_t = act + (1 - config.t_two_step) * noise

    # get condition
    obs_emb = encoder(obs, None)

    # predict
    act_pred_0 = flow_map.get_velocity(s, act_0, obs_emb)
    act_pred_1 = flow_map.get_velocity(t, act_t, obs_emb)

    # compute loss
    loss0 = get_norm((act_pred_0 - act_t) / config.t_two_step, config.norm_type)
    loss1 = get_norm((act_pred_1 - act) / (1 - config.t_two_step), config.norm_type)
    loss = loss0 + loss1
    loss = config.loss_scale * torch.mean(loss)

    return loss, {}


def mip_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Minimum iterative policy loss."""
    # sample
    s = torch.zeros_like(delta_t, device=delta_t.device)
    t = torch.zeros_like(delta_t, device=delta_t.device) + config.t_two_step
    # major difference compared to tsd: remove stochasticity in input
    act_0 = torch.zeros_like(act, device=act.device)
    noise = torch.empty_like(act).normal_(0, 1)
    act_t = act + (1 - config.t_two_step) * noise

    # NOTE: in paper, we use
    # act_t = config.t_two_step * act + (1 - config.t_two_step) * noise
    # but we found that this is not necessary when config.t_two_step close to 1.
    # feel free to use the original form if you want to, you can refer to mip_origin_loss

    # get condition
    obs_emb = encoder(obs, None)

    # predict
    # for first step, scale network output by t_two_step to match the scale of the second step
    # equivalent form: directly let first step predict act
    act_pred_0 = flow_map.get_velocity(s, act_0, obs_emb)
    act_pred_1 = flow_map.get_velocity(t, act_t, obs_emb)

    # compute loss
    # difference compared to tsd: no stochasticity in prediction
    loss0 = get_norm((act_pred_0 - act) / config.t_two_step, config.norm_type)
    loss1 = get_norm((act_pred_1 - act) / (1 - config.t_two_step), config.norm_type)
    loss = loss0 + loss1
    loss = config.loss_scale * torch.mean(loss)

    return loss, {}


def mip_coarse_noise_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """MIP but pass2 input = sg(pass1_output) + noise instead of gt + noise."""
    s = torch.zeros_like(delta_t, device=delta_t.device)
    t = torch.zeros_like(delta_t, device=delta_t.device) + config.t_two_step
    act_0 = torch.zeros_like(act, device=act.device)
    noise = torch.empty_like(act).normal_(0, 1)

    obs_emb = encoder(obs, None)

    act_pred_0 = flow_map.get_velocity(s, act_0, obs_emb)
    act_t = act_pred_0.detach() + (1 - config.t_two_step) * noise
    act_pred_1 = flow_map.get_velocity(t, act_t, obs_emb)

    loss0 = get_norm((act_pred_0 - act) / config.t_two_step, config.norm_type)
    loss1 = get_norm((act_pred_1 - act) / (1 - config.t_two_step), config.norm_type)
    loss = loss0 + loss1
    loss = config.loss_scale * torch.mean(loss)

    return loss, {}


def mip_origin_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Minimum iterative policy loss (original form with scale in first iteration)."""
    # sample
    s = torch.zeros_like(delta_t, device=delta_t.device)
    t = torch.zeros_like(delta_t, device=delta_t.device) + config.t_two_step
    # major difference compared to tsd: remove stochasticity in input
    act_0 = torch.zeros_like(act, device=act.device)
    noise = torch.empty_like(act).normal_(0, 1)
    act_t = config.t_two_step * act + (1 - config.t_two_step) * noise

    # get condition
    obs_emb = encoder(obs, None)

    # predict
    # for first step, scale network output by t_two_step to match the scale of the second step
    # equivalent form: directly let first step predict act
    act_pred_0 = flow_map.get_velocity(s, act_0, obs_emb)
    act_target_0 = config.t_two_step * act
    act_pred_1 = flow_map.get_velocity(t, act_t, obs_emb)
    act_target_1 = act

    # compute loss
    # difference compared to tsd: no stochasticity in prediction
    loss0 = get_norm((act_pred_0 - act_target_0) / config.t_two_step, config.norm_type)
    loss1 = get_norm(
        (act_pred_1 - act_target_1) / (1 - config.t_two_step), config.norm_type
    )
    loss = loss0 + loss1
    loss = config.loss_scale * torch.mean(loss)

    return loss, {}


def rr_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Residual Regression (Appendix A.2): MIP without stochasticity.

    Pass 1: zeros → pred_0, target = t*·a
    Pass 2: sg(pred_0) → pred_1, target = a
    Equal weight, no scaling.
    """
    s = torch.zeros_like(delta_t, device=delta_t.device)
    t = torch.zeros_like(delta_t, device=delta_t.device) + config.t_two_step
    act_0 = torch.zeros_like(act, device=act.device)

    obs_emb = encoder(obs, None)

    act_pred_0 = flow_map.get_velocity(s, act_0, obs_emb)
    act_pred_1 = flow_map.get_velocity(t, act_pred_0.detach(), obs_emb)

    loss0 = get_norm(act_pred_0 - config.t_two_step * act, config.norm_type)
    loss1 = get_norm(act_pred_1 - act, config.norm_type)
    loss = loss0 + loss1
    loss = config.loss_scale * torch.mean(loss)

    return loss, {}


def lmd_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Lagrangian map matching loss for distillation."""
    # sample
    temp_batch_1 = torch.empty_like(delta_t).uniform_(0, 1)
    temp_batch_2 = torch.empty_like(delta_t).uniform_(0, 1)
    s = torch.minimum(temp_batch_1, temp_batch_2)
    t = torch.maximum(temp_batch_1, temp_batch_2)
    s = torch.maximum(s, t - delta_t)
    act_0 = torch.empty_like(act).normal_(0, 1)
    act_1 = act

    # get condition
    label = encoder(obs, None)

    # predict
    Is = interp.calc_It(s, act_0, act_1)
    Xst_Is, dt_Xst = flow_map.jvp_t(s, t, Is, label)

    # compute the target velocity field
    b_eval = flow_map.get_reference_velocity(t, Xst_Is, label)

    # lmd loss
    loss = torch.mean(
        (dt_Xst.flatten(start_dim=1) - b_eval.flatten(start_dim=1)) ** 2, dim=-1
    )
    loss = config.loss_scale * torch.mean(loss)

    return loss, {}


def ctm_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Consistency trajectory model loss."""
    # sample
    temp_batch_1 = torch.empty_like(delta_t).uniform_(0, 1)
    temp_batch_2 = torch.empty_like(delta_t).uniform_(0, 1)
    s = torch.minimum(temp_batch_1, temp_batch_2)
    t = torch.maximum(temp_batch_1, temp_batch_2)
    s = torch.maximum(s, t - delta_t)
    s_plus = s + config.discrete_dt
    t = torch.maximum(t, s_plus)
    act_0 = torch.empty_like(act).normal_(0, 1)
    act_1 = act

    # get condition
    obs_emb = encoder(obs, None)

    # predict
    Is = interp.calc_It(s, act_0, act_1)

    # compute the CTM loss
    Xst_Is_pred = flow_map(s, t, Is, obs_emb)
    b_s = flow_map.get_reference_velocity(s, Is, obs_emb)
    Is_plus = Is + config.discrete_dt * b_s
    Xst_Is_target = flow_map(s_plus, t, Is_plus, obs_emb)
    # make sure loss is not too small
    loss = config.loss_scale * torch.mean(
        ((Xst_Is_target - Xst_Is_pred) / config.discrete_dt) ** 2
    )

    return loss, {}


def psd_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Progressive Self-Distillation loss combined with flow matching.

    This loss combines:
    1. Standard flow matching loss
    2. PSD term that encourages consistency between single-step and multi-step predictions

    The PSD term uses uniform weighting between intermediate steps.
    """
    # ========== Flow matching loss ==========
    # sample
    t_flow = torch.empty_like(delta_t).uniform_(0, 1)
    act_0 = torch.empty_like(act).normal_(0, 1)
    act_1 = act

    # get condition
    obs_emb = encoder(obs, None)

    # predict
    act_t = interp.calc_It(t_flow, act_0, act_1)
    act_t_dot = interp.calc_It_dot(t_flow, act_0, act_1)
    b_t = flow_map.get_velocity(t_flow, act_t, obs_emb)

    # compute flow loss
    flow_matching_loss = get_norm(b_t - act_t_dot, config.norm_type)
    flow_matching_loss = config.loss_scale * torch.mean(flow_matching_loss)

    # ========== PSD term ==========
    # sample s, t, u like lmd loss
    temp_batch_1 = torch.empty_like(delta_t).uniform_(0, 1)
    temp_batch_2 = torch.empty_like(delta_t).uniform_(0, 1)
    s = torch.minimum(temp_batch_1, temp_batch_2)
    t = torch.maximum(temp_batch_1, temp_batch_2)
    s = torch.maximum(s, t - delta_t)

    # sample u uniformly between s and t
    h = torch.empty_like(delta_t).uniform_(0, 1)
    u = s + h * (t - s)

    # get interpolated starting point
    Is = interp.calc_It(s, act_0, act_1)

    # compute full jump s -> t (student)
    _, f_xst = flow_map.get_map_and_velocity(s, t, Is, obs_emb)

    # compute two-step jump s -> u -> t (teacher, no stopgrad)
    xsu, f_xsu = flow_map.get_map_and_velocity(s, u, Is, obs_emb)
    _, f_xut = flow_map.get_map_and_velocity(u, t, xsu, obs_emb)

    # uniform PSD: teacher = (1 - h) * phi_su + h * phi_ut
    # where h is the relative position of u between s and t
    student = f_xst
    # expand h to match f_xsu dimensions: [batch, horizon, act_dim]
    h_expanded = h.view(-1, 1, 1)
    teacher = (1 - h_expanded) * f_xsu + h_expanded * f_xut

    # compute PSD loss using get_norm (ignore weight_st as requested)
    psd_term = get_norm(student - teacher, config.norm_type)
    psd_term = config.loss_scale * torch.mean(psd_term)

    # combine losses
    total_loss = flow_matching_loss + psd_term

    return total_loss, {
        "flow_loss": flow_matching_loss.item(),
        "psd_term": psd_term.item(),
    }


def lsd_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Lagrangian self-distillation loss combined with flow matching.

    This loss combines:
    1. Standard flow matching loss
    2. LSD term that encourages consistency in the velocity field

    The LSD term uses uniform sampling between s and t without stopgrad.
    """
    # ========== Flow matching loss ==========
    # sample
    t_flow = torch.empty_like(delta_t).uniform_(0, 1)
    act_0 = torch.empty_like(act).normal_(0, 1)
    act_1 = act

    # get condition
    obs_emb = encoder(obs, None)

    # predict
    act_t = interp.calc_It(t_flow, act_0, act_1)
    act_t_dot = interp.calc_It_dot(t_flow, act_0, act_1)
    b_t = flow_map.get_velocity(t_flow, act_t, obs_emb)

    # compute flow loss
    flow_matching_loss = get_norm(b_t - act_t_dot, config.norm_type)
    flow_matching_loss = config.loss_scale * torch.mean(flow_matching_loss)

    # ========== LSD term ==========
    # sample s, t like lmd loss
    temp_batch_1 = torch.empty_like(delta_t).uniform_(0, 1)
    temp_batch_2 = torch.empty_like(delta_t).uniform_(0, 1)
    s = torch.minimum(temp_batch_1, temp_batch_2)
    t = torch.maximum(temp_batch_1, temp_batch_2)
    s = torch.maximum(s, t - delta_t)

    # get interpolated starting point
    Is = interp.calc_It(s, act_0, act_1)

    # compute Xst and dt_Xst using jvp_t
    xst, dt_xst = flow_map.jvp_t(s, t, Is, obs_emb)

    # compute the velocity field at the endpoint (no stopgrad)
    b_eval = flow_map.get_velocity(t, xst, obs_emb)

    # lsd loss (ignore weight_st)
    error = b_eval - dt_xst
    lsd_term = get_norm(error, config.norm_type)
    lsd_term = config.loss_scale * torch.mean(lsd_term)

    # combine losses
    total_loss = flow_matching_loss + lsd_term

    return total_loss, {
        "flow_loss": flow_matching_loss.item(),
        "lsd_term": lsd_term.item(),
    }


def esd_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Euler self-distillation loss."""
    # ========== Flow matching loss ==========
    # sample
    t_flow = torch.empty_like(delta_t).uniform_(0, 1)
    act_0 = torch.empty_like(act).normal_(0, 1)
    act_1 = act

    # get condition
    obs_emb = encoder(obs, None)

    # predict
    act_t = interp.calc_It(t_flow, act_0, act_1)
    act_t_dot = interp.calc_It_dot(t_flow, act_0, act_1)
    b_t = flow_map.get_velocity(t_flow, act_t, obs_emb)

    # compute flow loss
    flow_matching_loss = get_norm(b_t - act_t_dot, config.norm_type)
    flow_matching_loss = config.loss_scale * torch.mean(flow_matching_loss)

    # ========== ESD term ==========
    # sample s, t like lmd loss
    temp_batch_1 = torch.empty_like(delta_t).uniform_(0, 1)
    temp_batch_2 = torch.empty_like(delta_t).uniform_(0, 1)
    s = torch.minimum(temp_batch_1, temp_batch_2)
    t = torch.maximum(temp_batch_1, temp_batch_2)
    s = torch.maximum(s, t - delta_t)

    # get interpolated starting point
    Is = interp.calc_It(s, act_0, act_1)

    # compute Xst and ds_Xst using jvp_t
    xst, ds_xst = flow_map.jvp_s(s, t, Is, obs_emb)

    # compute the velocity field at the endpoint (stopgrad)
    with torch.no_grad():
        b_eval = flow_map.get_velocity(t, xst, obs_emb)

    # compute jvp
    _, grad_xst_b = flow_map.jvp_x(s, t, Is, b_eval, obs_emb)

    # esd loss
    error = ds_xst + grad_xst_b
    esd_term = get_norm(error, config.norm_type)
    esd_term = config.loss_scale * torch.mean(esd_term)

    # combine losses
    total_loss = flow_matching_loss + esd_term

    return total_loss, {
        "flow_loss": flow_matching_loss.item(),
        "esd_term": esd_term.item(),
    }


def mf_loss(
    config: OptimizationConfig,
    flow_map: FlowMap,
    encoder: BaseEncoder,
    interp: Interpolant,
    act: torch.Tensor,
    obs: torch.Tensor,
    delta_t: torch.Tensor,
) -> float:
    """Mean flow loss."""
    # ========== Flow matching loss ==========
    # sample
    t_flow = torch.empty_like(delta_t).uniform_(0, 1)
    act_0 = torch.empty_like(act).normal_(0, 1)
    act_1 = act

    # get condition
    obs_emb = encoder(obs, None)

    # predict
    act_t = interp.calc_It(t_flow, act_0, act_1)
    act_t_dot = interp.calc_It_dot(t_flow, act_0, act_1)
    b_t = flow_map.get_velocity(t_flow, act_t, obs_emb)

    # compute flow loss
    flow_matching_loss = get_norm(b_t - act_t_dot, config.norm_type)
    flow_matching_loss = config.loss_scale * torch.mean(flow_matching_loss)

    # ========== Mean flow term ==========
    # sample s, t
    temp_batch_1 = torch.empty_like(delta_t).uniform_(0, 1)
    temp_batch_2 = torch.empty_like(delta_t).uniform_(0, 1)
    s = torch.minimum(temp_batch_1, temp_batch_2)
    t = torch.maximum(temp_batch_1, temp_batch_2)
    s = torch.maximum(s, t - delta_t)

    # get interpolated starting point
    Is = interp.calc_It(s, act_0, act_1)
    dot_Is = interp.calc_It_dot(s, act_0, act_1)

    # compute Xst and ds_Xst using jvp_t
    xst, ds_xst = flow_map.jvp_s(s, t, Is, obs_emb)

    # compute the velocity field at the endpoint (stopgrad)
    with torch.no_grad():
        # Difference 1: use dot_Is instead of b_eval
        # Difference 2: also disable gradient for jvp_x
        # compute jvp
        _, grad_xst_b = flow_map.jvp_x(s, t, Is, dot_Is, obs_emb)

    # mf loss
    error = ds_xst + grad_xst_b
    mf_term = get_norm(error, config.norm_type)
    mf_term = config.loss_scale * torch.mean(mf_term)

    # combine losses
    total_loss = flow_matching_loss + mf_term

    return total_loss, {
        "flow_loss": flow_matching_loss.item(),
        "mf_term": mf_term.item(),
    }
