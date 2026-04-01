"""Action distribution analysis: per-dimension density after MinMax norm.

Compare abs vs delta, showing how action values are distributed
across the normalized [-1, 1] range.
"""

import h5py
import numpy as np
import matplotlib.pyplot as plt
from huggingface_hub import hf_hub_download

REPO_ID = "ChaoyiPan/mip-dataset"
OUTDIR = "analysis/results/action_dist"

import os
os.makedirs(OUTDIR, exist_ok=True)


def get_dataset_path(filename):
    return hf_hub_download(repo_id=REPO_ID, filename=filename, repo_type="dataset")


def load_actions(hdf5_path):
    all_actions = []
    with h5py.File(hdf5_path, "r") as f:
        demos = f["data"]
        for key in sorted(demos.keys()):
            actions = demos[key]["actions"][:].astype(np.float32)
            all_actions.append(actions)
    return np.concatenate(all_actions, axis=0)


def minmax_normalize(data):
    d_min = data.min(axis=0)
    d_max = data.max(axis=0)
    d_range = d_max - d_min
    d_range[d_range == 0] = 1
    return (data - d_min) / d_range * 2 - 1


def analyze_task(task_name, env_type="ph"):
    abs_path = get_dataset_path(f"robomimic/{task_name}/{env_type}/low_dim_abs.hdf5")
    delta_path = get_dataset_path(f"robomimic/{task_name}/{env_type}/low_dim.hdf5")

    abs_act = load_actions(abs_path)
    delta_act = load_actions(delta_path)

    abs_norm = minmax_normalize(abs_act)
    delta_norm = minmax_normalize(delta_act)

    dim_labels = ["x", "y", "z", "rx", "ry", "rz", "grip"]

    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes_flat = axes.flatten()

    for d in range(7):
        ax = axes_flat[d]
        ax.hist(abs_norm[:, d], bins=150, density=True, alpha=0.5, color="C0", label="Abs")
        ax.hist(delta_norm[:, d], bins=150, density=True, alpha=0.5, color="C1", label="Delta")
        ax.set_title(f"{dim_labels[d]}", fontsize=14)
        ax.set_xlabel("a (normalized)", fontsize=11)
        if d % 4 == 0:
            ax.set_ylabel("Density", fontsize=11)
        ax.set_xlim(-1.05, 1.05)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)

    axes_flat[7].axis("off")

    fig.suptitle(f"Action Distribution per Dim — {task_name} {env_type}\n(after MinMax norm to [-1,1])", fontsize=16)
    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/{task_name}_{env_type}_action_dist.png", dpi=150, bbox_inches="tight")
    print(f"Saved: {OUTDIR}/{task_name}_{env_type}_action_dist.png")
    plt.close()


analyze_task("square", "ph")
analyze_task("can", "ph")
print("Done!")
