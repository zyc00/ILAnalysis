"""Generate histogram of data Lipschitz in same style as step-to-step Lipschitz histogram."""

import h5py
import numpy as np
import matplotlib.pyplot as plt
from huggingface_hub import hf_hub_download
from sklearn.neighbors import NearestNeighbors

REPO_ID = "ChaoyiPan/mip-dataset"
OUTDIR = "analysis/results/data_lipschitz"
K = 10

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
    all_obs, all_actions = [], []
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
    d_min = data.min(axis=0)
    d_max = data.max(axis=0)
    d_range = d_max - d_min
    d_range[d_range == 0] = 1
    return (data - d_min) / d_range * 2 - 1


def compute_knn_lipschitz(obs, actions, k=K, subsample=5000):
    n = len(obs)
    rng = np.random.RandomState(42)
    if n > subsample:
        idx = rng.choice(n, subsample, replace=False)
        obs_sub, act_sub = obs[idx], actions[idx]
    else:
        obs_sub, act_sub = obs, actions
        idx = np.arange(n)

    nn = NearestNeighbors(n_neighbors=k + 1, algorithm="auto")
    nn.fit(obs)
    distances, indices = nn.kneighbors(obs_sub)

    nn_dists = distances[:, 1:]
    nn_indices = indices[:, 1:]

    act_dists = np.array([
        np.linalg.norm(actions[nn_indices[i]] - act_sub[i], axis=1)
        for i in range(len(obs_sub))
    ])

    lipschitz = act_dists / (nn_dists + 1e-10)
    return lipschitz.mean(axis=1)  # per-point mean over K neighbors


def analyze_task(task, env_type="ph"):
    print(f"Processing {task} {env_type}...")
    obs_keys = TASK_OBS_KEYS[task]

    abs_path = get_dataset_path(f"robomimic/{task}/{env_type}/low_dim_abs.hdf5")
    delta_path = get_dataset_path(f"robomimic/{task}/{env_type}/low_dim.hdf5")

    abs_obs, abs_act = load_obs_and_actions(abs_path, obs_keys)
    delta_obs, delta_act = load_obs_and_actions(delta_path, obs_keys)

    abs_obs_n, abs_act_n = minmax_normalize(abs_obs), minmax_normalize(abs_act)
    delta_obs_n, delta_act_n = minmax_normalize(delta_obs), minmax_normalize(delta_act)

    abs_lip = compute_knn_lipschitz(abs_obs_n, abs_act_n)
    delta_lip = compute_knn_lipschitz(delta_obs_n, delta_act_n)

    # Plot in same style as step-to-step histogram
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))

    ax.hist(abs_lip, bins=100, alpha=0.6,
            label=f"Abs (mean={abs_lip.mean():.4f}, max={abs_lip.max():.4f})", density=True)
    ax.hist(delta_lip, bins=100, alpha=0.6,
            label=f"Delta (mean={delta_lip.mean():.4f}, max={delta_lip.max():.4f})", density=True)
    ax.set_xlabel("|F(obs₁)-F(obs₂)| / |obs₁-obs₂|  (KNN mean, K=10)")
    ax.set_ylabel("Density")
    ax.set_title(f"Data Lipschitz Distribution — {task} {env_type}\n(after MinMax norm to [-1,1])")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/{task}_{env_type}_data_lipschitz_histogram.png", dpi=150, bbox_inches="tight")
    print(f"Saved: {OUTDIR}/{task}_{env_type}_data_lipschitz_histogram.png")


analyze_task("square", "ph")
analyze_task("square", "mh")
analyze_task("transport", "ph")
analyze_task("transport", "mh")
print("Done!")
