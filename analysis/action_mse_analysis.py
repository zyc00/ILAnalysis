"""Overlay action density with per-bin MSE from trained abs policy."""

import sys
sys.path.insert(0, ".")

import os
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
import matplotlib.pyplot as plt
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from mip.agent import TrainingAgent
from mip.datasets.robomimic_dataset import make_dataset

OUTDIR = "analysis/results/action_dist"
import argparse
_parser = argparse.ArgumentParser()
_parser.add_argument("--task", default="square_ph_state")
_parser.add_argument("--ckpt", default="checkpoints/square_ph_state_mip_chiunet_256_seed0_success82.pt")
_parser.add_argument("--label", default=None)
_parser.add_argument("--nfe", type=int, default=1)
_parser.add_argument("--loss_type", default="mip")
_args = _parser.parse_args()
CHECKPOINT = _args.ckpt
TASK = _args.task
LABEL = _args.label or TASK
NFE = _args.nfe
LOSS_TYPE = _args.loss_type
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_BATCHES = 20
NUM_NOISE = 3

os.makedirs(OUTDIR, exist_ok=True)

# Load config via hydra (same as train script)
with initialize_config_dir(config_dir=os.path.abspath("examples/configs"), version_base=None):
    config = compose(config_name="main", overrides=[
        f"task={TASK}",
        "network=chiunet",
        f"optimization.loss_type={LOSS_TYPE}",
    ])

# Post-process (same as train script)
if config.network.network_type == "chiunet":
    h = config.task.horizon
    OmegaConf.update(config, "task.horizon", int(2 ** np.ceil(np.log2(h))))

# Need obs_dim — set it manually for state obs
# square: object(14) + eef_pos(3) + eef_quat(4) + gripper_qpos(2) = 23
# but env gives different dim. Let's get it from data.
dataset = make_dataset(config.task)
normalizer = dataset.get_normalizer()

# Get obs_dim from first sample
sample0 = dataset[0]
obs_dim = sample0["obs"]["state"].shape[-1]
OmegaConf.update(config, "task.obs_dim", obs_dim)
print(f"obs_dim={obs_dim}, act_dim={config.task.act_dim}, horizon={config.task.horizon}")

dataloader = torch.utils.data.DataLoader(dataset, batch_size=256, shuffle=True, num_workers=4)

# Agent
agent = TrainingAgent(config)
agent.load(CHECKPOINT)
agent.eval()
DEVICE = config.optimization.device
print(f"Loaded: {CHECKPOINT}, device={DEVICE}")

# Collect predictions
all_gt = []
all_pred = []

with torch.no_grad():
    for i, batch in enumerate(dataloader):
        if i >= NUM_BATCHES:
            break
        obs = batch["obs"]["state"].to(DEVICE)[:, :config.task.obs_steps, :]
        gt = batch["action"].to(DEVICE)[:, :config.task.horizon, :]

        preds = []
        for _ in range(NUM_NOISE):
            noise = torch.randn_like(gt)
            pred = agent.sample(noise, obs, num_steps=NFE)
            preds.append(pred.cpu().numpy())

        all_gt.append(gt.cpu().numpy())
        all_pred.append(np.mean(preds, axis=0))
        print(f"  batch {i+1}/{NUM_BATCHES}")

all_gt = np.concatenate(all_gt, axis=0).reshape(-1, config.task.act_dim)
all_pred = np.concatenate(all_pred, axis=0).reshape(-1, config.task.act_dim)

# Unnormalize to physical space
act_normalizer = normalizer["action"]
all_gt_phys = act_normalizer.unnormalize(all_gt)
all_pred_phys = act_normalizer.unnormalize(all_pred)
per_point_mse = (all_gt_phys - all_pred_phys) ** 2

print(f"DEBUG: gt_norm range [{all_gt.min():.4f}, {all_gt.max():.4f}]")
print(f"DEBUG: gt_phys range [{all_gt_phys.min():.6f}, {all_gt_phys.max():.6f}]")
print(f"DEBUG: pred_phys range [{all_pred_phys.min():.6f}, {all_pred_phys.max():.6f}]")
print(f"DEBUG: global MSE (physical) = {per_point_mse.mean():.8f}")
print(f"DEBUG: per-dim MSE (physical) = {per_point_mse.mean(axis=0)}")
print(f"DEBUG: max per-point MSE (physical) = {per_point_mse.max():.6f}")

act_dim = config.task.act_dim
if act_dim == 20:
    dim_labels = [f"r0_{s}" for s in ["x","y","z","r1","r2","r3","r4","r5","r6","grip"]] + \
                 [f"r1_{s}" for s in ["x","y","z","r1","r2","r3","r4","r5","r6","grip"]]
elif act_dim == 10:
    dim_labels = ["x", "y", "z", "r1", "r2", "r3", "r4", "r5", "r6", "grip"]
else:
    dim_labels = ["x", "y", "z", "rx", "ry", "rz", "grip"]

n_bins = 50
plt.rcParams.update({"font.size": 14})
ncols = 4
nrows = int(np.ceil(act_dim / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(28, 6 * nrows))
axes_flat = axes.flatten()

for d in range(act_dim):
    ax = axes_flat[d]
    vals = all_gt_phys[:, d]
    mse_vals = per_point_mse[:, d]

    ax.hist(vals, bins=150, density=True, alpha=0.4, color="C0", label="Density")

    bin_edges = np.linspace(vals.min(), vals.max(), n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_mse = []
    for b in range(n_bins):
        mask = (vals >= bin_edges[b]) & (vals < bin_edges[b + 1])
        bin_mse.append(mse_vals[mask].mean() if mask.sum() > 20 else np.nan)

    ax2 = ax.twinx()
    ax2.plot(bin_centers, bin_mse, color="C3", linewidth=2.5, label="MSE")
    ax2.set_ylabel("MSE", color="C3", fontsize=14)
    ax2.tick_params(axis="y", labelcolor="C3")

    label = dim_labels[d] if d < len(dim_labels) else f"dim{d}"
    ax.set_title(label, fontsize=18)
    ax.set_xlabel("a (physical)", fontsize=14)
    if d % ncols == 0:
        ax.set_ylabel("Density", fontsize=14)
    ax.grid(True, alpha=0.3)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=12)

for d in range(act_dim, len(axes_flat)):
    axes_flat[d].axis("off")

fig.suptitle(f"Density vs MSE (physical) per Dim — {LABEL} (NFE={NFE})", fontsize=20)
plt.tight_layout()
plt.savefig(f"{OUTDIR}/{LABEL}_density_vs_mse.png", dpi=150, bbox_inches="tight")
print(f"Saved: {OUTDIR}/{LABEL}_density_vs_mse.png")
