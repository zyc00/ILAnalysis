"""Plot MSE vs |action| magnitude. All dims collapsed into one plot."""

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


def collect(dataset, max_batches):
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=256, shuffle=False, num_workers=4)
    all_gt, all_pred = [], []
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= max_batches:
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
    mse = (gt_phys - pred_phys) ** 2
    return gt_phys, mse


print("Collecting train...")
train_gt, train_mse = collect(train_dataset, args.num_batches)
print("Collecting val...")
val_gt, val_mse = collect(val_dataset, args.num_batches)

# Flatten all dims together
train_x = np.abs(train_gt).flatten()
train_y = train_mse.flatten()
val_x = np.abs(val_gt).flatten()
val_y = val_mse.flatten()

# Bin by |x|
n_bins = 50
fig, axes = plt.subplots(1, 2, figsize=(20, 7))

for ax, (x, y, title) in zip(axes, [
    (train_x, train_y, "TRAIN"),
    (val_x, val_y, "VAL"),
]):
    bin_edges = np.linspace(0, np.percentile(x, 99), n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_mse = []
    bin_count = []
    for b in range(n_bins):
        mask = (x >= bin_edges[b]) & (x < bin_edges[b + 1])
        if mask.sum() > 50:
            bin_mse.append(y[mask].mean())
            bin_count.append(mask.sum())
        else:
            bin_mse.append(np.nan)
            bin_count.append(0)

    ax.plot(bin_centers, bin_mse, "C3-o", linewidth=2, markersize=4, label="MSE")
    ax.set_xlabel("|a| (physical)", fontsize=14)
    ax.set_ylabel("MSE", fontsize=14)
    ax.set_title(f"{title} — {args.label} (NFE={args.nfe})\nglobal MSE={y.mean():.2e}", fontsize=16)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=12)

    # Add count on secondary axis
    ax2 = ax.twinx()
    ax2.bar(bin_centers, bin_count, width=bin_centers[1]-bin_centers[0], alpha=0.15, color="C0", label="Count")
    ax2.set_ylabel("Count", color="C0", fontsize=12)
    ax2.tick_params(axis="y", labelcolor="C0")

plt.suptitle(f"|a| vs MSE — {args.label}", fontsize=18)
plt.tight_layout()
plt.savefig(f"{OUTDIR}/{args.label}_magnitude_vs_mse.png", dpi=150, bbox_inches="tight")
print(f"Saved: {OUTDIR}/{args.label}_magnitude_vs_mse.png")
