"""Plot MSE vs |action| on val set. Separate plots for non-grip dims and grip dim."""

import sys
sys.path.insert(0, ".")

import os
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from mip.agent import TrainingAgent
from mip.datasets.robomimic_dataset import make_dataset

OUTDIR = "analysis/results/action_dist"
os.makedirs(OUTDIR, exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--ckpt", required=True)
parser.add_argument("--label", required=True)
parser.add_argument("--loss_type", default="mip")
parser.add_argument("--nfe", type=int, default=1)
parser.add_argument("--num_batches", type=int, default=30)
args = parser.parse_args()

with initialize_config_dir(config_dir=os.path.abspath("examples/configs"), version_base=None):
    config = compose(config_name="main", overrides=[
        f"task={args.task}",
        "network=chiunet",
        f"optimization.loss_type={args.loss_type}",
        "task.val_dataset_percentage=0.1",
    ])

if config.network.network_type == "chiunet":
    OmegaConf.update(config, "task.horizon", int(2 ** np.ceil(np.log2(config.task.horizon))))

train_dataset = make_dataset(config.task, mode="train")
train_normalizer = train_dataset.get_normalizer()
act_normalizer = train_normalizer["action"]

val_dataset = make_dataset(config.task, mode="val")
val_dataset.normalizer = train_normalizer

sample0 = train_dataset[0]
OmegaConf.update(config, "task.obs_dim", sample0["obs"]["state"].shape[-1])

agent = TrainingAgent(config)
agent.load(args.ckpt)
agent.eval()
device = config.optimization.device

start = config.task.obs_steps - 1
end = start + config.task.act_steps
act_dim = config.task.act_dim

# Grip indices: last dim of each arm
if act_dim == 20:
    grip_dims = [9, 19]
    non_grip_dims = [d for d in range(20) if d not in grip_dims]
elif act_dim == 10:
    grip_dims = [9]
    non_grip_dims = [d for d in range(10) if d != 9]
else:
    grip_dims = [6]
    non_grip_dims = [d for d in range(7) if d != 6]

print(f"Task: {args.task}, act_dim={act_dim}, grip_dims={grip_dims}")

# Collect val predictions
dataloader = torch.utils.data.DataLoader(val_dataset, batch_size=256, shuffle=False, num_workers=4)
all_gt, all_pred = [], []
with torch.no_grad():
    for i, batch in enumerate(dataloader):
        if i >= args.num_batches:
            break
        obs = batch["obs"]["state"].to(device)[:, :config.task.obs_steps, :]
        gt = batch["action"].to(device)[:, :config.task.horizon, :]
        noise = torch.randn_like(gt)
        pred = agent.sample(noise, obs, num_steps=args.nfe)
        all_gt.append(gt[:, start:end, :].cpu().numpy())
        all_pred.append(pred[:, start:end, :].cpu().numpy())

all_gt = np.concatenate(all_gt, axis=0).reshape(-1, act_dim)
all_pred = np.concatenate(all_pred, axis=0).reshape(-1, act_dim)
gt_phys = act_normalizer.unnormalize(all_gt)
pred_phys = act_normalizer.unnormalize(all_pred)
per_point_se = (gt_phys - pred_phys) ** 2

n_bins = 50
plt.rcParams.update({"font.size": 14})

fig, axes = plt.subplots(1, 2, figsize=(20, 7))

# --- Non-grip dims ---
ax = axes[0]
x = np.abs(gt_phys[:, non_grip_dims]).flatten()
y = per_point_se[:, non_grip_dims].flatten()

bin_edges = np.linspace(0, np.percentile(x, 99), n_bins + 1)
bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
bin_mse, bin_count = [], []
for b in range(n_bins):
    mask = (x >= bin_edges[b]) & (x < bin_edges[b + 1])
    bin_mse.append(y[mask].mean() if mask.sum() > 50 else np.nan)
    bin_count.append(mask.sum())

ax.plot(bin_centers, bin_mse, "C3-o", linewidth=2, markersize=4, label="MSE")
ax.set_xlabel("|a| (physical)", fontsize=14)
ax.set_ylabel("MSE", fontsize=14)
ax.set_title(f"Non-grip dims — Val MSE={y.mean():.2e}", fontsize=16)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=12)

ax2 = ax.twinx()
ax2.bar(bin_centers, bin_count, width=bin_centers[1]-bin_centers[0], alpha=0.15, color="C0")
ax2.set_ylabel("Count", color="C0", fontsize=12)
ax2.tick_params(axis="y", labelcolor="C0")

# --- Grip dim ---
ax = axes[1]
x_grip = np.abs(gt_phys[:, grip_dims]).flatten()
y_grip = per_point_se[:, grip_dims].flatten()

bin_edges_g = np.linspace(0, np.percentile(x_grip, 99), n_bins + 1)
bin_centers_g = (bin_edges_g[:-1] + bin_edges_g[1:]) / 2
bin_mse_g, bin_count_g = [], []
for b in range(n_bins):
    mask = (x_grip >= bin_edges_g[b]) & (x_grip < bin_edges_g[b + 1])
    bin_mse_g.append(y_grip[mask].mean() if mask.sum() > 50 else np.nan)
    bin_count_g.append(mask.sum())

ax.plot(bin_centers_g, bin_mse_g, "C3-o", linewidth=2, markersize=4, label="MSE")
ax.set_xlabel("|a| (physical)", fontsize=14)
ax.set_ylabel("MSE", fontsize=14)
ax.set_title(f"Grip dim — Val MSE={y_grip.mean():.2e}", fontsize=16)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=12)

ax2 = ax.twinx()
ax2.bar(bin_centers_g, bin_count_g, width=max(bin_centers_g[1]-bin_centers_g[0], 0.01), alpha=0.15, color="C0")
ax2.set_ylabel("Count", color="C0", fontsize=12)
ax2.tick_params(axis="y", labelcolor="C0")

fig.suptitle(f"Val |a| vs MSE — {args.label} (NFE={args.nfe})", fontsize=18)
plt.tight_layout()
plt.savefig(f"{OUTDIR}/{args.label}_val_mag_mse.png", dpi=150, bbox_inches="tight")
print(f"Saved: {OUTDIR}/{args.label}_val_mag_mse.png")
