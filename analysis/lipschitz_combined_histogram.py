"""Combined histogram: trajectory Lipschitz vs global KNN Lipschitz for square."""

import h5py
import numpy as np
import matplotlib.pyplot as plt
from huggingface_hub import hf_hub_download
from sklearn.neighbors import NearestNeighbors

REPO_ID = "ChaoyiPan/mip-dataset"
OUTDIR = "analysis/results/data_lipschitz"
K = 10

TASK_OBS_KEYS = {
    "square": ["object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"],
}


def get_dataset_path(filename):
    return hf_hub_download(repo_id=REPO_ID, filename=filename, repo_type="dataset")


def load_trajectories(hdf5_path, obs_keys):
    obs_trajs, act_trajs = [], []
    with h5py.File(hdf5_path, "r") as f:
        demos = f["data"]
        for key in sorted(demos.keys()):
            obs = np.concatenate([demos[key]["obs"][k][:].astype(np.float32) for k in obs_keys], axis=-1)
            act = demos[key]["actions"][:].astype(np.float32)
            obs_trajs.append(obs)
            act_trajs.append(act)
    return obs_trajs, act_trajs


def minmax_norm_trajs(trajs):
    all_data = np.concatenate(trajs, axis=0)
    d_min = all_data.min(axis=0, keepdims=True)
    d_max = all_data.max(axis=0, keepdims=True)
    d_range = d_max - d_min
    d_range[d_range == 0] = 1
    return [(t - d_min) / d_range * 2 - 1 for t in trajs]


def minmax_norm_flat(data):
    d_min = data.min(axis=0)
    d_max = data.max(axis=0)
    d_range = d_max - d_min
    d_range[d_range == 0] = 1
    return (data - d_min) / d_range * 2 - 1


def traj_lipschitz(obs_trajs, act_trajs):
    all_lip = []
    for obs, act in zip(obs_trajs, act_trajs):
        obs_diff = np.linalg.norm(np.diff(obs, axis=0), axis=1)
        act_diff = np.linalg.norm(np.diff(act, axis=0), axis=1)
        all_lip.append(act_diff / (obs_diff + 1e-10))
    return np.concatenate(all_lip)


def knn_lipschitz(obs, actions, k=K, subsample=5000):
    n = len(obs)
    rng = np.random.RandomState(42)
    idx = rng.choice(n, min(n, subsample), replace=False)
    obs_sub, act_sub = obs[idx], actions[idx]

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
    return lipschitz.mean(axis=1)  # K-mean


def knn_lipschitz_k1(obs, actions, subsample=5000):
    """K=1: only use the single nearest neighbor."""
    n = len(obs)
    rng = np.random.RandomState(42)
    idx = rng.choice(n, min(n, subsample), replace=False)
    obs_sub, act_sub = obs[idx], actions[idx]

    nn = NearestNeighbors(n_neighbors=2, algorithm="auto")
    nn.fit(obs)
    distances, indices = nn.kneighbors(obs_sub)

    nn_dists = distances[:, 1]  # (subsample,)
    nn_indices = indices[:, 1]  # (subsample,)

    act_dists = np.linalg.norm(actions[nn_indices] - act_sub, axis=1)  # (subsample,)
    lipschitz = act_dists / (nn_dists + 1e-10)
    return lipschitz


def compute_all(task, env_type):
    obs_keys = TASK_OBS_KEYS[task]
    abs_path = get_dataset_path(f"robomimic/{task}/{env_type}/low_dim_abs.hdf5")
    delta_path = get_dataset_path(f"robomimic/{task}/{env_type}/low_dim.hdf5")

    abs_obs, abs_act = load_trajectories(abs_path, obs_keys)
    delta_obs, delta_act = load_trajectories(delta_path, obs_keys)

    abs_obs_n = minmax_norm_trajs(abs_obs)
    abs_act_n = minmax_norm_trajs(abs_act)
    delta_obs_n = minmax_norm_trajs(delta_obs)
    delta_act_n = minmax_norm_trajs(delta_act)

    # Trajectory Lipschitz
    abs_traj = traj_lipschitz(abs_obs_n, abs_act_n)
    delta_traj = traj_lipschitz(delta_obs_n, delta_act_n)

    # KNN Lipschitz
    abs_obs_flat = np.concatenate(abs_obs_n, axis=0)
    abs_act_flat = np.concatenate(abs_act_n, axis=0)
    delta_obs_flat = np.concatenate(delta_obs_n, axis=0)
    delta_act_flat = np.concatenate(delta_act_n, axis=0)

    abs_knn = knn_lipschitz(abs_obs_flat, abs_act_flat)
    delta_knn = knn_lipschitz(delta_obs_flat, delta_act_flat)

    abs_knn1 = knn_lipschitz_k1(abs_obs_flat, abs_act_flat)
    delta_knn1 = knn_lipschitz_k1(delta_obs_flat, delta_act_flat)

    return abs_traj, delta_traj, abs_knn, delta_knn, abs_knn1, delta_knn1


# Compute for square ph and mh
print("Computing square ph...")
abs_traj_ph, delta_traj_ph, abs_knn_ph, delta_knn_ph, abs_knn1_ph, delta_knn1_ph = compute_all("square", "ph")
print("Computing square mh...")
abs_traj_mh, delta_traj_mh, abs_knn_mh, delta_knn_mh, abs_knn1_mh, delta_knn1_mh = compute_all("square", "mh")

# 2x3 figure: rows = ph/mh, cols = trajectory / KNN K=1 / KNN K=10
fig, axes = plt.subplots(2, 3, figsize=(20, 10))

clip = 20

for row, (env, abs_t, delta_t, abs_k1, delta_k1, abs_k, delta_k) in enumerate([
    ("ph", abs_traj_ph, delta_traj_ph, abs_knn1_ph, delta_knn1_ph, abs_knn_ph, delta_knn_ph),
    ("mh", abs_traj_mh, delta_traj_mh, abs_knn1_mh, delta_knn1_mh, abs_knn_mh, delta_knn_mh),
]):
    # Trajectory (consecutive)
    ax = axes[row, 0]
    ax.hist(abs_t[abs_t < clip], bins=100, alpha=0.6,
            label=f"Abs (mean={abs_t.mean():.2f}, med={np.median(abs_t):.2f})", density=True)
    ax.hist(delta_t[delta_t < clip], bins=100, alpha=0.6,
            label=f"Delta (mean={delta_t.mean():.2f}, med={np.median(delta_t):.2f})", density=True)
    ax.set_xlabel("|Δa|/|Δobs| (consecutive timesteps)")
    ax.set_ylabel("Density")
    ax.set_title(f"Trajectory (t→t+1) — square {env}")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # KNN K=1
    ax = axes[row, 1]
    ax.hist(abs_k1[abs_k1 < clip], bins=100, alpha=0.6,
            label=f"Abs (mean={abs_k1.mean():.2f}, med={np.median(abs_k1):.2f})", density=True)
    ax.hist(delta_k1[delta_k1 < clip], bins=100, alpha=0.6,
            label=f"Delta (mean={delta_k1.mean():.2f}, med={np.median(delta_k1):.2f})", density=True)
    ax.set_xlabel("|Δa|/|Δobs| (KNN, K=1)")
    ax.set_ylabel("Density")
    ax.set_title(f"Global KNN K=1 — square {env}")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # KNN K=10
    ax = axes[row, 2]
    ax.hist(abs_k[abs_k < clip], bins=100, alpha=0.6,
            label=f"Abs (mean={abs_k.mean():.2f}, med={np.median(abs_k):.2f})", density=True)
    ax.hist(delta_k[delta_k < clip], bins=100, alpha=0.6,
            label=f"Delta (mean={delta_k.mean():.2f}, med={np.median(delta_k):.2f})", density=True)
    ax.set_xlabel("|Δa|/|Δobs| (KNN, K=10 mean)")
    ax.set_ylabel("Density")
    ax.set_title(f"Global KNN K=10 — square {env}")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

fig.suptitle("Data Lipschitz: Trajectory vs Global KNN — Square\n(after MinMax norm to [-1,1])", fontsize=14)
plt.tight_layout()
plt.savefig(f"{OUTDIR}/square_combined_lipschitz.png", dpi=150, bbox_inches="tight")
print(f"Saved: {OUTDIR}/square_combined_lipschitz.png")
