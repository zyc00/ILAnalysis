"""Single scatter plot: per-sample MIP gradient vs Cauchy gradient.

One-shot answer to: "do MIP and Cauchy agree on which samples matter?"
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("MUJOCO_GL", "egl")

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import hydra
from omegaconf import open_dict
from scipy.stats import pearsonr, spearmanr

from mip.agent import TrainingAgent
from mip.datasets.robomimic_dataset import make_dataset


def compute_grad_norm(agent):
    total = 0.0
    for p in list(agent.flow_map.parameters()) + list(agent.encoder.parameters()):
        if p.grad is not None:
            total += p.grad.norm().item() ** 2
    return total ** 0.5


@hydra.main(version_base=None, config_path="../examples/configs/", config_name="main")
def main(config):
    if config.network.network_type == "chiunet":
        h = config.task.horizon
        new_h = 2 ** (int(np.log2(max(h - 1, 1))) + 1)
        if new_h != h:
            with open_dict(config):
                config.task.horizon = new_h

    dataset = make_dataset(config.task)
    obs_sample = dataset.replay_buffer["obs"][0]
    with open_dict(config):
        config.task.obs_dim = obs_sample.shape[-1]

    device = config.optimization.device
    act_dim = config.task.act_dim
    horizon = config.task.horizon
    obs_steps = config.task.obs_steps
    t_two_step = config.optimization.t_two_step

    agent = TrainingAgent(config)
    agent.load(config.optimization.model_path, load_optimizer=False)
    agent.flow_map.train(); agent.encoder.train()

    normalizer = dataset.get_normalizer()
    replay = dataset.replay_buffer
    episode_ends = replay.episode_ends

    np.random.seed(42)
    torch.manual_seed(42)
    N = len(replay["obs"])
    n_samples = 500
    indices = np.random.choice(N - horizon, n_samples, replace=False)

    mip_grads, cauchy_grads = [], []
    c_scale = 0.2

    for idx in indices:
        ep_idx = np.searchsorted(episode_ends, idx, side="right")
        ep_end = episode_ends[ep_idx]
        if idx + horizon > ep_end:
            continue
        ep_start = 0 if ep_idx == 0 else episode_ends[ep_idx - 1]

        obs_indices = [max(idx - obs_steps + 1 + j, ep_start) for j in range(obs_steps)]
        obs_window = np.stack([replay["obs"][j] for j in obs_indices])
        gt_act = replay["action"][idx:idx + horizon]
        obs_normed = normalizer["obs"]["state"].normalize(obs_window[None].astype(np.float32))
        gt_normed = normalizer["action"].normalize(gt_act[None].astype(np.float32))

        obs_tensor = torch.tensor(obs_normed, dtype=torch.float32, device=device)
        act_tensor = torch.tensor(gt_normed, dtype=torch.float32, device=device)
        obs_dict = {"state": obs_tensor}

        s = torch.zeros(1, device=device)
        t = torch.full((1,), t_two_step, device=device)
        act_0 = torch.zeros(1, horizon, act_dim, device=device)
        noise = torch.randn(1, horizon, act_dim, device=device)
        act_t = act_tensor + (1 - t_two_step) * noise

        # MIP total gradient (loss0 + loss1)
        agent.flow_map.zero_grad(); agent.encoder.zero_grad()
        obs_emb = agent.encoder(obs_dict, None)
        pred_0 = agent.flow_map.get_velocity(s, act_0, obs_emb)
        pred_1 = agent.flow_map.get_velocity(t, act_t, obs_emb)
        loss0 = ((pred_0 - act_tensor) / t_two_step).pow(2).mean()
        loss1 = ((pred_1 - act_tensor) / (1 - t_two_step)).pow(2).mean()
        (loss0 + loss1).backward()
        mip_grads.append(compute_grad_norm(agent))

        # Cauchy gradient (on pass1 output, regression style)
        agent.flow_map.zero_grad(); agent.encoder.zero_grad()
        obs_emb = agent.encoder(obs_dict, None)
        pred_0 = agent.flow_map.get_velocity(s, act_0, obs_emb)
        cauchy_loss = torch.log(1 + ((pred_0 - act_tensor) / c_scale) ** 2).mean()
        cauchy_loss.backward()
        cauchy_grads.append(compute_grad_norm(agent))

    mip_grads = np.array(mip_grads)
    cauchy_grads = np.array(cauchy_grads)

    r_pearson, _ = pearsonr(mip_grads, cauchy_grads)
    r_spearman, _ = spearmanr(mip_grads, cauchy_grads)

    fig, ax = plt.subplots(1, 1, figsize=(7, 7))
    ax.scatter(mip_grads, cauchy_grads, alpha=0.45, s=22, edgecolors="none")

    lo = min(mip_grads.min(), cauchy_grads.min())
    hi = max(mip_grads.max(), cauchy_grads.max())
    slope = cauchy_grads.mean() / mip_grads.mean()
    xs = np.array([lo, hi])
    ax.plot(xs, slope * xs, "k--", alpha=0.4, label=f"y = {slope:.2f}x (mean ratio)")

    ax.set_xlabel("MIP training gradient norm (per sample)", fontsize=12)
    ax.set_ylabel("Cauchy training gradient norm (per sample)", fontsize=12)
    ax.set_title(
        f"Per-sample gradient: MIP vs Cauchy  (N={len(mip_grads)})\n"
        f"Pearson r = {r_pearson:.3f},  Spearman ρ = {r_spearman:.3f}",
        fontsize=13,
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")

    out_dir = Path("analysis/results/mip_gradient")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "mip_vs_cauchy_scatter.png"
    plt.tight_layout()
    plt.savefig(out, dpi=160)
    print(f"Saved: {out}")
    print(f"Pearson r = {r_pearson:.3f}, Spearman ρ = {r_spearman:.3f}")


if __name__ == "__main__":
    main()
