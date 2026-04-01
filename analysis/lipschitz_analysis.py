"""Lipschitz analysis: compare abs vs delta after MinMax normalization.

Compute |a(t+1) - a(t)| / |obs(t+1) - obs(t)| along each trajectory
to measure local Lipschitz of the mapping F: obs -> action.
"""

import h5py
import numpy as np
import matplotlib.pyplot as plt
from huggingface_hub import hf_hub_download

REPO_ID = "ChaoyiPan/mip-dataset"
OUTDIR = "analysis/results/lipschitz"

import os
os.makedirs(OUTDIR, exist_ok=True)

TASK_OBS_KEYS = {
    "square": ["object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"],
    "transport": ["object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos",
                  "robot1_eef_pos", "robot1_eef_quat", "robot1_gripper_qpos"],
}


def get_dataset_path(filename):
    return hf_hub_download(repo_id=REPO_ID, filename=filename, repo_type="dataset")


def load_trajectories(hdf5_path, obs_keys):
    """Load (obs, action) trajectories from HDF5."""
    obs_trajs = []
    act_trajs = []
    with h5py.File(hdf5_path, "r") as f:
        demos = f["data"]
        for key in sorted(demos.keys()):
            obs_parts = [demos[key]["obs"][k][:].astype(np.float32) for k in obs_keys]
            obs = np.concatenate(obs_parts, axis=-1)
            actions = demos[key]["actions"][:].astype(np.float32)
            obs_trajs.append(obs)
            act_trajs.append(actions)
    return obs_trajs, act_trajs


def minmax_normalize(trajectories):
    all_data = np.concatenate(trajectories, axis=0)
    d_min = all_data.min(axis=0, keepdims=True)
    d_max = all_data.max(axis=0, keepdims=True)
    d_range = d_max - d_min
    d_range[d_range == 0] = 1
    normed = []
    for traj in trajectories:
        normed.append((traj - d_min) / d_range * 2 - 1)
    return normed


def compute_lipschitz_stats(obs_trajs, act_trajs):
    """Compute |Δa| / |Δobs| for consecutive timesteps in each trajectory.

    Returns:
        all_lip: list of (T-1,) arrays — per-step Lipschitz
        all_lip_flat: (total_steps,) all Lipschitz values concatenated
    """
    all_lip = []
    for obs, act in zip(obs_trajs, act_trajs):
        obs_diff = np.linalg.norm(np.diff(obs, axis=0), axis=1)  # (T-1,)
        act_diff = np.linalg.norm(np.diff(act, axis=0), axis=1)  # (T-1,)
        lip = act_diff / (obs_diff + 1e-10)  # (T-1,)
        all_lip.append(lip)
    all_lip_flat = np.concatenate(all_lip, axis=0)
    return all_lip, all_lip_flat


def analyze_task(task, env_type="ph"):
    print(f"\n{'='*60}")
    print(f"Analyzing: {task} {env_type}")
    print(f"{'='*60}")

    obs_keys = TASK_OBS_KEYS[task]

    abs_path = get_dataset_path(f"robomimic/{task}/{env_type}/low_dim_abs.hdf5")
    delta_path = get_dataset_path(f"robomimic/{task}/{env_type}/low_dim.hdf5")

    abs_obs, abs_act = load_trajectories(abs_path, obs_keys)
    delta_obs, delta_act = load_trajectories(delta_path, obs_keys)

    # MinMax normalize obs and actions separately (same as training)
    abs_obs_n = minmax_normalize(abs_obs)
    abs_act_n = minmax_normalize(abs_act)
    delta_obs_n = minmax_normalize(delta_obs)
    delta_act_n = minmax_normalize(delta_act)

    abs_lip_list, abs_lip_flat = compute_lipschitz_stats(abs_obs_n, abs_act_n)
    delta_lip_list, delta_lip_flat = compute_lipschitz_stats(delta_obs_n, delta_act_n)

    print(f"Abs  — mean: {abs_lip_flat.mean():.4f}, median: {np.median(abs_lip_flat):.4f}, 95th: {np.percentile(abs_lip_flat, 95):.4f}, max: {abs_lip_flat.max():.4f}")
    print(f"Delta — mean: {delta_lip_flat.mean():.4f}, median: {np.median(delta_lip_flat):.4f}, 95th: {np.percentile(delta_lip_flat, 95):.4f}, max: {delta_lip_flat.max():.4f}")

    prefix = f"{task}_{env_type}"

    # --- Figure 1: Histogram ---
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))

    ax.hist(abs_lip_flat, bins=100, alpha=0.6,
            label=f"Abs (mean={abs_lip_flat.mean():.4f}, max={abs_lip_flat.max():.4f})", density=True)
    ax.hist(delta_lip_flat, bins=100, alpha=0.6,
            label=f"Delta (mean={delta_lip_flat.mean():.4f}, max={delta_lip_flat.max():.4f})", density=True)
    ax.set_xlabel("|Δaction| / |Δobs|  (consecutive timesteps)")
    ax.set_ylabel("Density")
    ax.set_title(f"Trajectory Lipschitz Distribution — {task} {env_type}\n(after MinMax norm to [-1,1])")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/{prefix}_lipschitz_histogram.png", dpi=150, bbox_inches="tight")
    print(f"Saved: {OUTDIR}/{prefix}_lipschitz_histogram.png")

    # --- Figure 2: Per-trajectory scatter (mean vs max) ---
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))

    abs_traj_max = np.array([lip.max() for lip in abs_lip_list])
    abs_traj_mean = np.array([lip.mean() for lip in abs_lip_list])
    delta_traj_max = np.array([lip.max() for lip in delta_lip_list])
    delta_traj_mean = np.array([lip.mean() for lip in delta_lip_list])

    ax.scatter(abs_traj_mean, abs_traj_max, alpha=0.5, label="Abs", s=30)
    ax.scatter(delta_traj_mean, delta_traj_max, alpha=0.5, label="Delta", s=30)
    ax.set_xlabel("Mean |Δa|/|Δobs| per trajectory")
    ax.set_ylabel("Max |Δa|/|Δobs| per trajectory")
    ax.set_title(f"Per-Trajectory Lipschitz: Mean vs Max — {task} {env_type}")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/{prefix}_lipschitz_scatter.png", dpi=150, bbox_inches="tight")
    print(f"Saved: {OUTDIR}/{prefix}_lipschitz_scatter.png")


analyze_task("square", env_type="ph")
analyze_task("square", env_type="mh")
analyze_task("transport", env_type="ph")
analyze_task("transport", env_type="mh")

print("\nDone!")
