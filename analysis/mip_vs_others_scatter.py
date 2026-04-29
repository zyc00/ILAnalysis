"""5-panel scatter: MIP gradient vs [Cauchy, MSE, Cauchy-adaptive @ q={0.1,0.3,0.7}].

Answers: does MIP's per-sample weighting match any regression variant?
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
    if config.optimization.model_path and config.optimization.model_path.lower() not in ("none", "random", ""):
        agent.load(config.optimization.model_path, load_optimizer=False)
        ckpt_label = Path(config.optimization.model_path).name
    else:
        ckpt_label = "random_init"
        print("[random init] no checkpoint loaded")
    agent.flow_map.train(); agent.encoder.train()

    normalizer = dataset.get_normalizer()
    replay = dataset.replay_buffer
    episode_ends = replay.episode_ends

    np.random.seed(42)
    torch.manual_seed(42)
    N = len(replay["obs"])
    n_samples = 500
    indices = np.random.choice(N - horizon, n_samples, replace=False)

    # Pre-pass: collect per-sample residuals to compute adaptive-c quantiles
    samples = []  # (obs_tensor, act_tensor, noise, residual_norm)
    print("Pre-pass: computing residuals...")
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
        noise = torch.randn(1, horizon, act_dim, device=device)

        with torch.no_grad():
            obs_emb = agent.encoder({"state": obs_tensor}, None)
            pred_0 = agent.flow_map.get_velocity(
                torch.zeros(1, device=device),
                torch.zeros(1, horizon, act_dim, device=device),
                obs_emb,
            )
            r_norm = ((pred_0 - act_tensor) ** 2).flatten(1).sum(-1).sqrt().item()
        samples.append((obs_tensor, act_tensor, noise, r_norm))

    residuals = np.array([s[3] for s in samples])
    c_adaptive = {q: float(np.quantile(residuals, q)) for q in [0.1, 0.3, 0.7]}
    print(f"residual stats: min={residuals.min():.3f} median={np.median(residuals):.3f} max={residuals.max():.3f}")
    print(f"adaptive c by quantile: {c_adaptive}")

    # Main pass: compute gradients for each loss variant per sample
    def grad_for(loss_fn):
        g = []
        for (obs_tensor, act_tensor, noise, _) in samples:
            agent.flow_map.zero_grad(); agent.encoder.zero_grad()
            obs_emb = agent.encoder({"state": obs_tensor}, None)
            loss = loss_fn(obs_emb, act_tensor, noise)
            loss.backward()
            g.append(compute_grad_norm(agent))
        return np.array(g)

    def mip_loss(obs_emb, act_tensor, noise):
        s = torch.zeros(1, device=device)
        t = torch.full((1,), t_two_step, device=device)
        act_0 = torch.zeros(1, horizon, act_dim, device=device)
        act_t = act_tensor + (1 - t_two_step) * noise
        pred_0 = agent.flow_map.get_velocity(s, act_0, obs_emb)
        pred_1 = agent.flow_map.get_velocity(t, act_t, obs_emb)
        loss0 = ((pred_0 - act_tensor) / t_two_step).pow(2).mean()
        loss1 = ((pred_1 - act_tensor) / (1 - t_two_step)).pow(2).mean()
        return loss0 + loss1

    def cauchy_loss_factory(c):
        def fn(obs_emb, act_tensor, noise):
            s = torch.zeros(1, device=device)
            act_0 = torch.zeros(1, horizon, act_dim, device=device)
            pred_0 = agent.flow_map.get_velocity(s, act_0, obs_emb)
            return torch.log(1 + ((pred_0 - act_tensor) / c) ** 2).mean()
        return fn

    def mse_loss(obs_emb, act_tensor, noise):
        s = torch.zeros(1, device=device)
        act_0 = torch.zeros(1, horizon, act_dim, device=device)
        pred_0 = agent.flow_map.get_velocity(s, act_0, obs_emb)
        return ((pred_0 - act_tensor) ** 2).mean()

    print("Computing MIP gradients...")
    g_mip = grad_for(mip_loss)
    print("Computing Cauchy (c=0.2) gradients...")
    g_cauchy = grad_for(cauchy_loss_factory(0.2))
    print("Computing MSE gradients...")
    g_mse = grad_for(mse_loss)
    print(f"Computing adaptive Cauchy q=0.1 (c={c_adaptive[0.1]:.3f}) gradients...")
    g_adp01 = grad_for(cauchy_loss_factory(c_adaptive[0.1]))
    print(f"Computing adaptive Cauchy q=0.3 (c={c_adaptive[0.3]:.3f}) gradients...")
    g_adp03 = grad_for(cauchy_loss_factory(c_adaptive[0.3]))
    print(f"Computing adaptive Cauchy q=0.7 (c={c_adaptive[0.7]:.3f}) gradients...")
    g_adp07 = grad_for(cauchy_loss_factory(c_adaptive[0.7]))

    # Plot 2×3 grid: 5 comparisons
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    def scatter_panel(ax, y, ylabel, title_prefix):
        r_p, _ = pearsonr(g_mip, y)
        r_s, _ = spearmanr(g_mip, y)
        ax.scatter(g_mip, y, alpha=0.45, s=22, edgecolors="none")
        lo = min(g_mip.min(), y.min())
        hi = max(g_mip.max(), y.max())
        slope = y.mean() / g_mip.mean()
        xs = np.array([lo, hi])
        ax.plot(xs, slope * xs, "k--", alpha=0.4, label=f"y = {slope:.2f}·x")
        ax.set_xlabel("MIP gradient norm", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(f"{title_prefix}\nPearson r={r_p:.3f}  Spearman ρ={r_s:.3f}", fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9, loc="upper left")

    scatter_panel(axes[0, 0], g_cauchy, "Cauchy grad (c=0.2)", "MIP vs Cauchy (fixed c=0.2)")
    scatter_panel(axes[0, 1], g_mse, "MSE grad", "MIP vs MSE")
    scatter_panel(axes[0, 2], g_adp01, "Cauchy grad (q=0.1)", f"MIP vs Adaptive Cauchy q=0.1 (c={c_adaptive[0.1]:.3f})")
    scatter_panel(axes[1, 0], g_adp03, "Cauchy grad (q=0.3)", f"MIP vs Adaptive Cauchy q=0.3 (c={c_adaptive[0.3]:.3f})")
    scatter_panel(axes[1, 1], g_adp07, "Cauchy grad (q=0.7)", f"MIP vs Adaptive Cauchy q=0.7 (c={c_adaptive[0.7]:.3f})")
    axes[1, 2].axis("off")

    summary = (
        f"Checkpoint: {ckpt_label}\n"
        f"Samples: N={len(g_mip)}\n\n"
        f"Correlations with MIP grad (Pearson):\n"
        f"  Cauchy c=0.2     r = {pearsonr(g_mip, g_cauchy)[0]:.3f}\n"
        f"  MSE              r = {pearsonr(g_mip, g_mse)[0]:.3f}\n"
        f"  Adaptive q=0.1   r = {pearsonr(g_mip, g_adp01)[0]:.3f}  (c={c_adaptive[0.1]:.3f})\n"
        f"  Adaptive q=0.3   r = {pearsonr(g_mip, g_adp03)[0]:.3f}  (c={c_adaptive[0.3]:.3f})\n"
        f"  Adaptive q=0.7   r = {pearsonr(g_mip, g_adp07)[0]:.3f}  (c={c_adaptive[0.7]:.3f})\n"
    )
    axes[1, 2].text(0.05, 0.5, summary, fontsize=11, family="monospace",
                    verticalalignment="center", transform=axes[1, 2].transAxes)

    plt.tight_layout()
    out_dir = Path("analysis/results/mip_gradient")
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = ckpt_label.replace(".pt", "").replace("/", "_")
    out = out_dir / f"mip_vs_others_scatter_{tag}.png"
    plt.savefig(out, dpi=150)
    print(f"\nSaved: {out}")
    print(summary)


if __name__ == "__main__":
    main()
