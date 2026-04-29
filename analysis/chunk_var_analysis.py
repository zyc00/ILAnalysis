"""Analyze action chunk variance vs prediction error for cauchy and MSE."""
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

    # Load MSE model
    mse_config = config.copy()
    with open_dict(mse_config):
        mse_config.optimization.loss_type = "regression"
    agent_mse = TrainingAgent(mse_config)
    agent_mse.load(config.optimization.model_path, load_optimizer=False)
    agent_mse.eval()

    # Load Cauchy model
    cauchy_path = config.log.get("cauchy_path", None)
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
    act_end = act_start + config.task.act_steps

    replay = dataset.replay_buffer
    N = len(replay["obs"])
    episode_ends = replay.episode_ends

    # KNN for action chunk variance
    from sklearn.neighbors import NearestNeighbors
    K = 10
    nn = NearestNeighbors(n_neighbors=K, algorithm="auto")
    nn.fit(replay["obs"])

    np.random.seed(42)
    sample_size = min(5000, N - horizon)
    sample_indices = np.random.choice(N - horizon, sample_size, replace=False)

    chunk_variances = []
    mse_chunk_errors = []
    cauchy_chunk_errors = []

    batch_size = 256
    for batch_start in range(0, len(sample_indices), batch_size):
        batch_idx = sample_indices[batch_start:batch_start + batch_size]

        batch_obs = []
        batch_gt_chunks = []
        batch_vars = []

        for idx in batch_idx:
            ep_idx = np.searchsorted(episode_ends, idx, side="right")
            ep_end = episode_ends[ep_idx]
            if idx + horizon > ep_end:
                continue
            ep_start = 0 if ep_idx == 0 else episode_ends[ep_idx - 1]

            # Obs window
            obs_indices = [max(idx - obs_steps + 1 + i, ep_start) for i in range(obs_steps)]
            obs_window = np.stack([replay["obs"][i] for i in obs_indices], axis=0)

            # GT action chunk
            gt_chunk = replay["action"][idx:idx + horizon]  # (horizon, act_dim)

            # KNN action chunk variance
            _, nn_idx = nn.kneighbors(replay["obs"][idx:idx+1])
            nn_chunks = []
            for ni in nn_idx[0]:
                ni_ep = np.searchsorted(episode_ends, ni, side="right")
                ni_end = episode_ends[ni_ep]
                if ni + horizon <= ni_end:
                    nn_chunks.append(replay["action"][ni:ni + horizon])
            if len(nn_chunks) < 3:
                continue

            nn_chunks = np.stack(nn_chunks)  # (K', horizon, act_dim)
            # Variance of full chunk: mean over (horizon, act_dim)
            chunk_var = nn_chunks.var(axis=0).mean()

            batch_obs.append(obs_window)
            batch_gt_chunks.append(gt_chunk[act_start:act_end])  # executed chunk
            batch_vars.append(chunk_var)

        if len(batch_obs) == 0:
            continue

        batch_obs = np.stack(batch_obs)
        batch_gt = np.stack(batch_gt_chunks)  # (B, act_steps, act_dim)

        obs_normed = normalizer["obs"]["state"].normalize(batch_obs.astype(np.float32))
        obs_tensor = torch.tensor(obs_normed, dtype=torch.float32, device=device)
        obs_dict = {"state": obs_tensor}

        bs = len(batch_obs)
        act_0 = torch.zeros((bs, horizon, act_dim), device=device)
        t0 = torch.zeros(bs, device=device)

        with torch.no_grad():
            obs_emb_mse = agent_mse.encoder(obs_dict, None)
            pred_mse = agent_mse.flow_map.get_velocity(t0, act_0, obs_emb_mse)
            pred_mse = normalizer["action"].unnormalize(pred_mse.cpu().numpy())[:, act_start:act_end]

            obs_emb_cauchy = agent_cauchy.encoder(obs_dict, None)
            pred_cauchy = agent_cauchy.flow_map.get_velocity(t0, act_0, obs_emb_cauchy)
            pred_cauchy = normalizer["action"].unnormalize(pred_cauchy.cpu().numpy())[:, act_start:act_end]

        # Chunk RMSE per sample
        mse_err = np.sqrt(((pred_mse - batch_gt) ** 2).mean(axis=(1, 2)))
        cauchy_err = np.sqrt(((pred_cauchy - batch_gt) ** 2).mean(axis=(1, 2)))

        chunk_variances.append(np.array(batch_vars))
        mse_chunk_errors.append(mse_err)
        cauchy_chunk_errors.append(cauchy_err)

    chunk_variances = np.concatenate(chunk_variances)
    mse_chunk_errors = np.concatenate(mse_chunk_errors)
    cauchy_chunk_errors = np.concatenate(cauchy_chunk_errors)

    min_len = min(len(chunk_variances), len(mse_chunk_errors))
    chunk_variances = chunk_variances[:min_len]
    mse_chunk_errors = mse_chunk_errors[:min_len]
    cauchy_chunk_errors = cauchy_chunk_errors[:min_len]

    print(f"Total samples: {min_len}")

    # Bin analysis
    n_bins = 5
    percentiles = np.percentile(chunk_variances, np.linspace(0, 100, n_bins + 1))

    print(f"\n{'Bin':>5} | {'Chunk Var Range':>25} | {'MSE err':>10} | {'Cauchy err':>10} | {'Improve':>10}")
    print("-" * 75)

    bin_mse = []
    bin_cauchy = []
    bin_improve = []

    for i in range(n_bins):
        mask = (chunk_variances >= percentiles[i]) & (chunk_variances < percentiles[i + 1] + 1e-10)
        if mask.sum() == 0:
            continue
        m = mse_chunk_errors[mask].mean()
        c = cauchy_chunk_errors[mask].mean()
        imp = (m - c) / m * 100
        print(f"{i:>5} | [{percentiles[i]:.5f}, {percentiles[i+1]:.5f}) | {m:>10.4f} | {c:>10.4f} | {imp:>+9.1f}%")
        bin_mse.append(m)
        bin_cauchy.append(c)
        bin_improve.append(imp)

    # Scatter plot
    out_dir = Path("analysis/results/multimodal_analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].scatter(chunk_variances, mse_chunk_errors, alpha=0.1, s=3, label="MSE")
    axes[0].scatter(chunk_variances, cauchy_chunk_errors, alpha=0.1, s=3, label="Cauchy")
    axes[0].set_xlabel("Action chunk variance (KNN)")
    axes[0].set_ylabel("Chunk RMSE")
    axes[0].set_title("Chunk variance vs prediction error")
    axes[0].legend()
    axes[0].set_xlim(0, np.percentile(chunk_variances, 95))

    axes[1].bar(np.arange(n_bins) - 0.15, bin_mse, 0.3, label="MSE", alpha=0.8)
    axes[1].bar(np.arange(n_bins) + 0.15, bin_cauchy, 0.3, label="Cauchy", alpha=0.8)
    axes[1].set_xlabel("Chunk variance bin (Q1=unimodal → Q5=multimodal)")
    axes[1].set_ylabel("Mean chunk RMSE")
    axes[1].set_xticks(range(n_bins))
    axes[1].set_xticklabels([f"Q{i+1}" for i in range(n_bins)])
    axes[1].legend()
    axes[1].set_title("Error by multimodality")

    axes[2].bar(range(n_bins), bin_improve, alpha=0.8, color="green")
    axes[2].set_xlabel("Chunk variance bin")
    axes[2].set_ylabel("Cauchy improvement (%)")
    axes[2].set_xticks(range(n_bins))
    axes[2].set_xticklabels([f"Q{i+1}" for i in range(n_bins)])
    axes[2].axhline(y=0, color="gray", linestyle="--")
    axes[2].set_title("Where does Cauchy help? (chunk level)")

    plt.tight_layout()
    plt.savefig(out_dir / "chunk_var_analysis.png", dpi=150)
    plt.close()
    print(f"\nSaved to {out_dir / 'chunk_var_analysis.png'}")


if __name__ == "__main__":
    main()
