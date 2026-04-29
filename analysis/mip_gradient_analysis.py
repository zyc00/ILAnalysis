"""Analyze MIP's gradient pattern vs inference error.

For each sample:
1. Compute MIP inference error (pass1 → pass2, using pass1 output as pass2 input)
2. Compute MIP training gradient norm (from loss0 + loss1)
3. Compare gradient norm vs inference error, overlay Cauchy gradient curve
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

from mip.agent import TrainingAgent
from mip.datasets.robomimic_dataset import make_dataset


def compute_grad_norm(agent):
    total = 0.0
    for p in list(agent.flow_map.parameters()) + list(agent.encoder.parameters()):
        if p.grad is not None:
            total += p.grad.norm().item() ** 2
    return total ** 0.5


def analyze_checkpoint(ckpt_name, ckpt_path, dataset, config, indices, noise_seed=42):
    agent = TrainingAgent(config)
    if ckpt_path is not None:
        agent.load(ckpt_path, load_optimizer=False)
    agent.flow_map.train()
    agent.encoder.train()

    normalizer = dataset.get_normalizer()
    device = config.optimization.device
    act_dim = config.task.act_dim
    horizon = config.task.horizon
    obs_steps = config.task.obs_steps
    act_start = obs_steps - 1
    t_two_step = config.optimization.t_two_step
    replay = dataset.replay_buffer
    episode_ends = replay.episode_ends

    results = {
        "inference_errors": [],
        "pass1_errors": [],
        "grad_pass1": [],
        "grad_pass2": [],
        "grad_total": [],
        "grad_cauchy_mse_like": [],  # Cauchy loss applied to pass1 output
        "grad_mse_like": [],  # MSE loss applied to pass1 output (for ref)
    }

    torch.manual_seed(noise_seed)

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

        # === 1. Inference mode: pass1 → pass2 (pass1 output as pass2 input)
        with torch.no_grad():
            obs_emb_eval = agent.encoder(obs_dict, None)
            pred_0_eval = agent.flow_map.get_velocity(s, act_0, obs_emb_eval)
            pred_1_eval = agent.flow_map.get_velocity(t, pred_0_eval, obs_emb_eval)
            inference_err = (pred_1_eval - act_tensor).abs().mean().item()
            pass1_err = (pred_0_eval - act_tensor).abs().mean().item()

        # === 2. Training mode: pass2 input is GT+noise
        noise = torch.randn(1, horizon, act_dim, device=device)
        act_t = act_tensor + (1 - t_two_step) * noise

        # Pass1 grad only
        agent.flow_map.zero_grad()
        agent.encoder.zero_grad()
        obs_emb = agent.encoder(obs_dict, None)
        pred_0 = agent.flow_map.get_velocity(s, act_0, obs_emb)
        loss0 = ((pred_0 - act_tensor) / t_two_step).pow(2).mean()
        loss0.backward()
        grad_pass1 = compute_grad_norm(agent)

        # Pass2 grad only
        agent.flow_map.zero_grad()
        agent.encoder.zero_grad()
        obs_emb = agent.encoder(obs_dict, None)
        pred_1 = agent.flow_map.get_velocity(t, act_t, obs_emb)
        loss1 = ((pred_1 - act_tensor) / (1 - t_two_step)).pow(2).mean()
        loss1.backward()
        grad_pass2 = compute_grad_norm(agent)

        # Total
        agent.flow_map.zero_grad()
        agent.encoder.zero_grad()
        obs_emb = agent.encoder(obs_dict, None)
        pred_0 = agent.flow_map.get_velocity(s, act_0, obs_emb)
        pred_1 = agent.flow_map.get_velocity(t, act_t, obs_emb)
        loss0 = ((pred_0 - act_tensor) / t_two_step).pow(2).mean()
        loss1 = ((pred_1 - act_tensor) / (1 - t_two_step)).pow(2).mean()
        (loss0 + loss1).backward()
        grad_total = compute_grad_norm(agent)

        # Cauchy gradient on pass1 output (what a Cauchy regression would give)
        agent.flow_map.zero_grad()
        agent.encoder.zero_grad()
        obs_emb = agent.encoder(obs_dict, None)
        pred_0 = agent.flow_map.get_velocity(s, act_0, obs_emb)
        c_scale = 0.2
        cauchy_loss = torch.log(1 + ((pred_0 - act_tensor) / c_scale) ** 2).mean()
        cauchy_loss.backward()
        grad_cauchy = compute_grad_norm(agent)

        # MSE reference (no t_two_step scaling)
        agent.flow_map.zero_grad()
        agent.encoder.zero_grad()
        obs_emb = agent.encoder(obs_dict, None)
        pred_0 = agent.flow_map.get_velocity(s, act_0, obs_emb)
        mse_loss = ((pred_0 - act_tensor) ** 2).mean()
        mse_loss.backward()
        grad_mse = compute_grad_norm(agent)

        results["inference_errors"].append(inference_err)
        results["pass1_errors"].append(pass1_err)
        results["grad_pass1"].append(grad_pass1)
        results["grad_pass2"].append(grad_pass2)
        results["grad_total"].append(grad_total)
        results["grad_cauchy_mse_like"].append(grad_cauchy)
        results["grad_mse_like"].append(grad_mse)

    for k in results:
        results[k] = np.array(results[k])
    results["name"] = ckpt_name
    return results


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

    N = len(dataset.replay_buffer["obs"])
    horizon = config.task.horizon
    np.random.seed(42)
    n_samples = 500
    indices = np.random.choice(N - horizon, min(n_samples, N - horizon), replace=False)

    checkpoints = [
        ("random init", None),
        ("final", config.optimization.model_path),
    ]

    all_results = {}
    for name, path in checkpoints:
        print(f"Analyzing: {name}")
        all_results[name] = analyze_checkpoint(name, path, dataset, config, indices)

    out_dir = Path("analysis/results/mip_gradient")
    out_dir.mkdir(parents=True, exist_ok=True)

    c = 0.2  # cauchy scale

    # Plot: rows = checkpoints, cols = [pass1 grad, pass2 grad, total grad], x = inference error
    fig, axes = plt.subplots(len(checkpoints), 3, figsize=(18, 5 * len(checkpoints)))
    if len(checkpoints) == 1:
        axes = axes[None, :]

    def bin_means(errs, vals, n_bins=10):
        percentiles = np.percentile(errs, np.linspace(0, 100, n_bins + 1))
        be, bv = [], []
        for i in range(n_bins):
            mask = (errs >= percentiles[i]) & (errs < percentiles[i + 1] + 1e-10)
            if mask.sum() > 0:
                be.append(errs[mask].mean())
                bv.append(vals[mask].mean())
        return be, bv

    for row, (name, _) in enumerate(checkpoints):
        r = all_results[name]
        errs = r["inference_errors"]

        # Col 0: pass1 vs pass2 vs total
        ax = axes[row, 0]
        for key, color, label in [
            ("grad_pass1", "tab:blue", "Pass1 grad"),
            ("grad_pass2", "tab:orange", "Pass2 grad"),
            ("grad_total", "tab:red", "Total (MIP)"),
        ]:
            be, bv = bin_means(errs, r[key])
            ax.plot(be, bv, "o-", color=color, linewidth=2, markersize=6, label=label)
        ax.set_xlabel("MIP inference |error|")
        ax.set_ylabel("Gradient norm")
        ax.set_title(f"{name}: MIP gradient breakdown")
        ax.set_yscale("log")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        # Col 1: MIP total vs Cauchy vs MSE
        ax = axes[row, 1]
        for key, color, label in [
            ("grad_total", "tab:red", "MIP (total)"),
            ("grad_cauchy_mse_like", "tab:green", "Cauchy (on pass1 out)"),
            ("grad_mse_like", "tab:blue", "MSE (on pass1 out)"),
        ]:
            be, bv = bin_means(errs, r[key])
            ax.plot(be, bv, "o-", color=color, linewidth=2, markersize=6, label=label)
        ax.set_xlabel("MIP inference |error|")
        ax.set_ylabel("Gradient norm")
        ax.set_title(f"{name}: MIP vs Cauchy vs MSE (binned)")
        ax.set_yscale("log")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        # Col 2: Normalized shapes (divide each by its peak)
        ax = axes[row, 2]
        for key, color, label in [
            ("grad_total", "tab:red", "MIP (total)"),
            ("grad_cauchy_mse_like", "tab:green", "Cauchy"),
            ("grad_mse_like", "tab:blue", "MSE"),
        ]:
            be, bv = bin_means(errs, r[key])
            bv = np.array(bv)
            ax.plot(be, bv / bv.max(), "o-", color=color, linewidth=2, markersize=6, label=label)
        ax.set_xlabel("MIP inference |error|")
        ax.set_ylabel("Normalized gradient (divided by peak)")
        ax.set_title(f"{name}: Normalized gradient shapes")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "gradient_vs_inference_error.png", dpi=150)
    print(f"Saved to {out_dir}/gradient_vs_inference_error.png")

    # Summary correlations
    for name in [c[0] for c in checkpoints]:
        r = all_results[name]
        errs = r["inference_errors"]
        print(f"\n{name} correlations with inference error:")
        for key in ["grad_pass1", "grad_pass2", "grad_total", "grad_cauchy_mse_like", "grad_mse_like"]:
            corr = np.corrcoef(errs, r[key])[0, 1]
            print(f"  {key}: corr={corr:.3f}, mean={r[key].mean():.2f}")

    # Summary
    print("\n=== Summary ===")
    for name in [c[0] for c in checkpoints]:
        r = all_results[name]
        print(f"\n{name}:")
        print(f"  Inference error: [{r['inference_errors'].min():.4f}, {r['inference_errors'].max():.4f}], mean={r['inference_errors'].mean():.4f}")
        print(f"  Pass1 error: [{r['pass1_errors'].min():.4f}, {r['pass1_errors'].max():.4f}], mean={r['pass1_errors'].mean():.4f}")
        for key in ["grad_pass1", "grad_pass2", "grad_total"]:
            corr_inf = np.corrcoef(r["inference_errors"], r[key])[0, 1]
            corr_p1 = np.corrcoef(r["pass1_errors"], r[key])[0, 1]
            print(f"  {key}: mean={r[key].mean():.2f}, corr(inf_err)={corr_inf:.3f}, corr(p1_err)={corr_p1:.3f}")


if __name__ == "__main__":
    main()
