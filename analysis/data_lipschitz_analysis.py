"""Data Lipschitz analysis: measure local Lipschitz of F: obs -> action from data.

For each data point, find K nearest neighbors in obs space,
compute |a_i - a_j| / |obs_i - obs_j| to estimate local Lipschitz constant.
Uses the same MinMax normalization as MIP training.

Obs keys (square): ["object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]
Obs keys (transport): + ["robot1_eef_pos", "robot1_eef_quat", "robot1_gripper_qpos"]
"""

import h5py
import numpy as np
import matplotlib.pyplot as plt
from huggingface_hub import hf_hub_download
from sklearn.neighbors import NearestNeighbors

REPO_ID = "ChaoyiPan/mip-dataset"
OUTDIR = "analysis/results/data_lipschitz"
K = 10  # number of nearest neighbors

import os
os.makedirs(OUTDIR, exist_ok=True)

TASK_OBS_KEYS = {
    "square": ["object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"],
    "transport": ["object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos",
                  "robot1_eef_pos", "robot1_eef_quat", "robot1_gripper_qpos"],
}


def get_dataset_path(filename):
    return hf_hub_download(repo_id=REPO_ID, filename=filename, repo_type="dataset")


def load_obs_and_actions(hdf5_path, obs_keys):
    """Load all (obs, action) pairs from HDF5, concatenating obs keys like training."""
    all_obs = []
    all_actions = []
    with h5py.File(hdf5_path, "r") as f:
        demos = f["data"]
        for key in sorted(demos.keys()):
            obs_parts = [demos[key]["obs"][k][:].astype(np.float32) for k in obs_keys]
            obs = np.concatenate(obs_parts, axis=-1)
            actions = demos[key]["actions"][:].astype(np.float32)
            all_obs.append(obs)
            all_actions.append(actions)
    return np.concatenate(all_obs, axis=0), np.concatenate(all_actions, axis=0)


def minmax_normalize(data):
    """MinMax normalize to [-1, 1], same as MIP training."""
    d_min = data.min(axis=0)
    d_max = data.max(axis=0)
    d_range = d_max - d_min
    d_range[d_range == 0] = 1
    normed = (data - d_min) / d_range * 2 - 1
    return normed


def compute_data_lipschitz(obs, actions, k=K, subsample=5000):
    """Compute local Lipschitz of F: obs -> action using KNN.

    For each point, find K nearest neighbors in obs space,
    compute |a_i - a_j| / |obs_i - obs_j| for each neighbor.

    Returns per-point max and mean Lipschitz estimates.
    """
    n = len(obs)
    if n > subsample:
        idx = np.random.RandomState(42).choice(n, subsample, replace=False)
        obs_sub = obs[idx]
        act_sub = actions[idx]
    else:
        obs_sub = obs
        act_sub = actions

    nn = NearestNeighbors(n_neighbors=k + 1, algorithm="auto")
    nn.fit(obs)

    distances, indices = nn.kneighbors(obs_sub)
    # distances[:, 0] is self (=0), skip it
    nn_dists = distances[:, 1:]  # (subsample, K)
    nn_indices = indices[:, 1:]  # (subsample, K)

    # Compute action distances to each neighbor
    act_dists = np.zeros_like(nn_dists)
    for i in range(len(obs_sub)):
        neighbor_actions = actions[nn_indices[i]]  # (K, act_dim)
        act_diffs = np.linalg.norm(neighbor_actions - act_sub[i], axis=1)  # (K,)
        act_dists[i] = act_diffs

    # Local Lipschitz: |a_i - a_j| / |obs_i - obs_j|
    lipschitz = act_dists / (nn_dists + 1e-10)  # (subsample, K)

    per_point_max = lipschitz.max(axis=1)  # (subsample,)
    per_point_mean = lipschitz.mean(axis=1)  # (subsample,)

    return per_point_max, per_point_mean, lipschitz


def analyze_task(task, env_type="ph"):
    print(f"\n{'='*60}")
    print(f"Data Lipschitz: {task} {env_type}")
    print(f"{'='*60}")

    obs_keys = TASK_OBS_KEYS[task]

    # Both abs and delta HDF5 have the SAME obs, only actions differ
    abs_path = get_dataset_path(f"robomimic/{task}/{env_type}/low_dim_abs.hdf5")
    delta_path = get_dataset_path(f"robomimic/{task}/{env_type}/low_dim.hdf5")

    abs_obs, abs_actions = load_obs_and_actions(abs_path, obs_keys)
    delta_obs, delta_actions = load_obs_and_actions(delta_path, obs_keys)

    print(f"Abs: {abs_obs.shape[0]} points, obs_dim={abs_obs.shape[1]}, act_dim={abs_actions.shape[1]}")
    print(f"Delta: {delta_obs.shape[0]} points, obs_dim={delta_obs.shape[1]}, act_dim={delta_actions.shape[1]}")

    # MinMax normalize (same as training)
    abs_obs_n = minmax_normalize(abs_obs)
    abs_act_n = minmax_normalize(abs_actions)
    delta_obs_n = minmax_normalize(delta_obs)
    delta_act_n = minmax_normalize(delta_actions)

    print("Computing KNN Lipschitz (abs)...")
    abs_max, abs_mean, abs_all = compute_data_lipschitz(abs_obs_n, abs_act_n)
    print("Computing KNN Lipschitz (delta)...")
    delta_max, delta_mean, delta_all = compute_data_lipschitz(delta_obs_n, delta_act_n)

    print(f"Abs  — mean Lipschitz: {abs_mean.mean():.3f}, median: {np.median(abs_mean):.3f}, 95th: {np.percentile(abs_mean, 95):.3f}, max: {abs_max.max():.3f}")
    print(f"Delta — mean Lipschitz: {delta_mean.mean():.3f}, median: {np.median(delta_mean):.3f}, 95th: {np.percentile(delta_mean, 95):.3f}, max: {delta_max.max():.3f}")

    prefix = f"{task}_{env_type}"

    # --- Figure 1: Histogram of per-point mean Lipschitz ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.hist(abs_mean, bins=100, alpha=0.6, label=f"Abs (median={np.median(abs_mean):.2f})", density=True)
    ax.hist(delta_mean, bins=100, alpha=0.6, label=f"Delta (median={np.median(delta_mean):.2f})", density=True)
    ax.set_xlabel("Mean Local Lipschitz (K-NN avg)")
    ax.set_ylabel("Density")
    ax.set_title(f"Data Lipschitz Distribution — {task} {env_type}\n|F(obs₁)-F(obs₂)| / |obs₁-obs₂|, K={K}")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.hist(abs_max, bins=100, alpha=0.6, label=f"Abs (median={np.median(abs_max):.2f})", density=True)
    ax.hist(delta_max, bins=100, alpha=0.6, label=f"Delta (median={np.median(delta_max):.2f})", density=True)
    ax.set_xlabel("Max Local Lipschitz (K-NN max)")
    ax.set_ylabel("Density")
    ax.set_title(f"Data Lipschitz (worst neighbor) — {task} {env_type}")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/{prefix}_data_lipschitz_hist.png", dpi=150, bbox_inches="tight")
    print(f"Saved: {OUTDIR}/{prefix}_data_lipschitz_hist.png")

    # --- Figure 2: CDF comparison ---
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))

    for data, label in [(abs_mean, "Abs (mean)"), (delta_mean, "Delta (mean)"),
                         (abs_max, "Abs (max)"), (delta_max, "Delta (max)")]:
        sorted_d = np.sort(data)
        cdf = np.arange(1, len(sorted_d) + 1) / len(sorted_d)
        style = "-" if "mean" in label else "--"
        ax.plot(sorted_d, cdf, label=label, linewidth=2, linestyle=style)

    ax.set_xlabel("Local Lipschitz Constant")
    ax.set_ylabel("CDF")
    ax.set_title(f"Data Lipschitz CDF — {task} {env_type}")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, np.percentile(np.concatenate([abs_max, delta_max]), 99))

    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/{prefix}_data_lipschitz_cdf.png", dpi=150, bbox_inches="tight")
    print(f"Saved: {OUTDIR}/{prefix}_data_lipschitz_cdf.png")

    # --- Figure 3: Scatter — obs neighbor distance vs action distance ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, (obs_n, act_n, title) in zip(axes, [
        (abs_obs_n, abs_act_n, "Abs"),
        (delta_obs_n, delta_act_n, "Delta"),
    ]):
        # Use a random subset of all KNN pairs for scatter
        n_sub = min(5000, len(obs_n))
        rng = np.random.RandomState(42)
        idx = rng.choice(len(obs_n), n_sub, replace=False)
        nn = NearestNeighbors(n_neighbors=K + 1, algorithm="auto")
        nn.fit(obs_n)
        dists, inds = nn.kneighbors(obs_n[idx])

        obs_d = dists[:, 1:].flatten()
        act_d = np.array([
            np.linalg.norm(act_n[inds[i, 1:]] - act_n[idx[i]], axis=1)
            for i in range(n_sub)
        ]).flatten()

        ax.scatter(obs_d, act_d, alpha=0.05, s=1, rasterized=True)
        # Plot y=x line for reference
        max_val = max(obs_d.max(), act_d.max())
        ax.plot([0, max_val], [0, max_val], "r--", alpha=0.5, label="y=x (Lipschitz=1)")
        ax.set_xlabel("|obs₁ - obs₂|")
        ax.set_ylabel("|action₁ - action₂|")
        ax.set_title(f"{title} — {task} {env_type}")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/{prefix}_data_lipschitz_scatter.png", dpi=150, bbox_inches="tight")
    print(f"Saved: {OUTDIR}/{prefix}_data_lipschitz_scatter.png")


analyze_task("square", env_type="ph")
analyze_task("square", env_type="mh")
analyze_task("transport", env_type="ph")
analyze_task("transport", env_type="mh")

print("\nDone!")
