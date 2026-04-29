"""Analyze cauchy vs MSE error at multimodal vs unimodal timesteps."""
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

    # Load MSE regression model
    mse_config = config.copy()
    with open_dict(mse_config):
        mse_config.optimization.loss_type = "regression"
    agent_mse = TrainingAgent(mse_config)
    agent_mse.load(config.optimization.model_path, load_optimizer=False)
    agent_mse.eval()

    # Load Cauchy model
    cauchy_path = config.log.get("cauchy_path", None)
    if cauchy_path is None:
        print("Need +log.cauchy_path=<path> for cauchy checkpoint")
        return

    cauchy_config = config.copy()
    with open_dict(cauchy_config):
        cauchy_config.optimization.loss_type = "regression_cauchy"
    agent_cauchy = TrainingAgent(cauchy_config)
    agent_cauchy.load(cauchy_path, load_optimizer=False)
    agent_cauchy.eval()

    normalizer = dataset.get_normalizer()
    device = config.optimization.device
    act_dim = config.task.act_dim
    horizon = config.task.horizon
    obs_steps = config.task.obs_steps
    act_start = obs_steps - 1

    replay = dataset.replay_buffer
    N = len(replay["obs"])
    episode_ends = replay.episode_ends

    # Step 1: Compute action variance per obs using KNN
    print("Computing action variance per timestep...")
    all_obs = replay["obs"]  # (N, obs_dim)
    all_act = replay["action"]  # (N, act_dim)

    # For each timestep, find K nearest neighbors in obs space and compute action variance
    from sklearn.neighbors import NearestNeighbors
    K = 10
    nn = NearestNeighbors(n_neighbors=K, algorithm="auto")
    nn.fit(all_obs)

    # Sample subset for efficiency
    np.random.seed(42)
    sample_size = min(5000, N - horizon)
    sample_indices = np.random.choice(N - horizon, sample_size, replace=False)

    action_variances = []
    mse_errors = []
    cauchy_errors = []
    gt_actions = []

    batch_size = 256
    for batch_start in range(0, len(sample_indices), batch_size):
        batch_idx = sample_indices[batch_start:batch_start + batch_size]

        # Compute KNN action variance
        batch_obs_flat = all_obs[batch_idx]
        _, nn_indices = nn.kneighbors(batch_obs_flat)
        nn_actions = all_act[nn_indices]  # (B, K, act_dim)
        var = nn_actions.var(axis=1).mean(axis=1)  # (B,) mean variance across dims
        action_variances.append(var)

        # Get obs windows and GT actions
        batch_obs = []
        batch_gt = []
        valid = []
        for idx in batch_idx:
            ep_idx = np.searchsorted(episode_ends, idx, side="right")
            ep_end = episode_ends[ep_idx]
            if idx + horizon > ep_end:
                valid.append(False)
                continue
            valid.append(True)
            ep_start = 0 if ep_idx == 0 else episode_ends[ep_idx - 1]
            obs_indices = [max(idx - obs_steps + 1 + i, ep_start) for i in range(obs_steps)]
            obs_window = np.stack([replay["obs"][i] for i in obs_indices], axis=0)
            gt_act = replay["action"][idx:idx + horizon]
            batch_obs.append(obs_window)
            batch_gt.append(gt_act[act_start])

        if len(batch_obs) == 0:
            continue

        batch_obs = np.stack(batch_obs)
        batch_gt = np.stack(batch_gt)

        obs_normed = normalizer["obs"]["state"].normalize(batch_obs.astype(np.float32))
        obs_tensor = torch.tensor(obs_normed, dtype=torch.float32, device=device)
        obs_dict = {"state": obs_tensor}

        bs = len(batch_obs)
        act_0 = torch.zeros((bs, horizon, act_dim), device=device)
        t0 = torch.zeros(bs, device=device)

        with torch.no_grad():
            # MSE prediction
            obs_emb_mse = agent_mse.encoder(obs_dict, None)
            pred_mse = agent_mse.flow_map.get_velocity(t0, act_0, obs_emb_mse)
            pred_mse = normalizer["action"].unnormalize(pred_mse.cpu().numpy())[:, act_start]

            # Cauchy prediction
            obs_emb_cauchy = agent_cauchy.encoder(obs_dict, None)
            pred_cauchy = agent_cauchy.flow_map.get_velocity(t0, act_0, obs_emb_cauchy)
            pred_cauchy = normalizer["action"].unnormalize(pred_cauchy.cpu().numpy())[:, act_start]

        mse_err = np.sqrt(((pred_mse - batch_gt) ** 2).mean(axis=1))
        cauchy_err = np.sqrt(((pred_cauchy - batch_gt) ** 2).mean(axis=1))

        # Filter valid
        valid_arr = np.array(valid[:len(mse_err)])
        mse_errors.append(mse_err[valid_arr[:len(mse_err)]])
        cauchy_errors.append(cauchy_err[valid_arr[:len(cauchy_err)]])
        gt_actions.append(batch_gt)

    action_variances = np.concatenate(action_variances)[:len(np.concatenate(mse_errors))]
    mse_errors = np.concatenate(mse_errors)
    cauchy_errors = np.concatenate(cauchy_errors)

    # Truncate to same length
    min_len = min(len(action_variances), len(mse_errors), len(cauchy_errors))
    action_variances = action_variances[:min_len]
    mse_errors = mse_errors[:min_len]
    cauchy_errors = cauchy_errors[:min_len]

    print(f"Total samples: {min_len}")

    # Split into quantiles by action variance
    n_bins = 5
    percentiles = np.percentile(action_variances, np.linspace(0, 100, n_bins + 1))

    out_dir = Path("analysis/results/multimodal_analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'Bin':>5} | {'Var Range':>20} | {'MSE err':>10} | {'Cauchy err':>10} | {'Improvement':>12}")
    print("-" * 70)

    bin_vars = []
    bin_mse = []
    bin_cauchy = []
    bin_improve = []

    for i in range(n_bins):
        mask = (action_variances >= percentiles[i]) & (action_variances < percentiles[i + 1] + 1e-10)
        if mask.sum() == 0:
            continue
        m = mse_errors[mask].mean()
        c = cauchy_errors[mask].mean()
        imp = (m - c) / m * 100
        label = f"[{percentiles[i]:.4f}, {percentiles[i+1]:.4f})"
        print(f"{i:>5} | {label:>20} | {m:>10.4f} | {c:>10.4f} | {imp:>+10.1f}%")
        bin_vars.append((percentiles[i] + percentiles[i + 1]) / 2)
        bin_mse.append(m)
        bin_cauchy.append(c)
        bin_improve.append(imp)

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].bar(np.arange(n_bins) - 0.15, bin_mse, 0.3, label="MSE regression", alpha=0.8)
    axes[0].bar(np.arange(n_bins) + 0.15, bin_cauchy, 0.3, label="Cauchy regression", alpha=0.8)
    axes[0].set_xlabel("Action variance bin (low → high multimodality)")
    axes[0].set_ylabel("Mean prediction error (RMSE)")
    axes[0].set_xticks(range(n_bins))
    axes[0].set_xticklabels([f"Q{i+1}" for i in range(n_bins)])
    axes[0].legend()
    axes[0].set_title("Error by multimodality level")

    axes[1].bar(range(n_bins), bin_improve, alpha=0.8, color="green")
    axes[1].set_xlabel("Action variance bin (low → high multimodality)")
    axes[1].set_ylabel("Cauchy improvement over MSE (%)")
    axes[1].set_xticks(range(n_bins))
    axes[1].set_xticklabels([f"Q{i+1}" for i in range(n_bins)])
    axes[1].axhline(y=0, color="gray", linestyle="--")
    axes[1].set_title("Where does Cauchy help?")

    plt.tight_layout()
    plt.savefig(out_dir / "multimodal_vs_unimodal.png", dpi=150)
    plt.close()
    print(f"\nSaved to {out_dir / 'multimodal_vs_unimodal.png'}")


if __name__ == "__main__":
    main()
