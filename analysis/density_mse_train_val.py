"""Density vs MSE plots on both train and val sets.

Uses correct action slicing (obs_steps-1 : obs_steps-1+act_steps) and
train normalizer for both sets.
"""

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

# Load config
with initialize_config_dir(config_dir=os.path.abspath("examples/configs"), version_base=None):
    config = compose(config_name="main", overrides=[
        f"task={args.task}",
        "network=chiunet",
        f"optimization.loss_type={args.loss_type}",
        "task.val_dataset_percentage=0.1",
    ])

if config.network.network_type == "chiunet":
    OmegaConf.update(config, "task.horizon", int(2 ** np.ceil(np.log2(config.task.horizon))))

# Load datasets
train_dataset = make_dataset(config.task, mode="train")
train_normalizer = train_dataset.get_normalizer()
act_normalizer = train_normalizer["action"]

val_dataset = make_dataset(config.task, mode="val")
val_dataset.normalizer = train_normalizer  # use train normalizer for val

# obs_dim
sample0 = train_dataset[0]
obs_dim = sample0["obs"]["state"].shape[-1]
OmegaConf.update(config, "task.obs_dim", obs_dim)

# Agent
agent = TrainingAgent(config)
agent.load(args.ckpt)
agent.eval()
device = config.optimization.device

# Action slicing (match eval)
start = config.task.obs_steps - 1
end = start + config.task.act_steps
act_dim = config.task.act_dim

print(f"Task: {args.task}, Loss: {args.loss_type}, NFE: {args.nfe}")
print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")
print(f"Action slice: [{start}:{end}] of horizon {config.task.horizon}")

if act_dim == 20:
    dim_labels = [f"r0_{s}" for s in ["x","y","z","r1","r2","r3","r4","r5","r6","grip"]] + \
                 [f"r1_{s}" for s in ["x","y","z","r1","r2","r3","r4","r5","r6","grip"]]
elif act_dim == 10:
    dim_labels = ["x", "y", "z", "r1", "r2", "r3", "r4", "r5", "r6", "grip"]
else:
    dim_labels = ["x", "y", "z", "rx", "ry", "rz", "grip"]


def collect_predictions(dataset, max_batches):
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=256, shuffle=False, num_workers=4
    )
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
    return gt_phys, pred_phys, mse


print("Computing train set...")
train_gt, train_pred, train_mse = collect_predictions(train_dataset, args.num_batches)
print(f"  Train MSE: {train_mse.mean():.8f}, n={len(train_gt)}")

print("Computing val set...")
val_gt, val_pred, val_mse = collect_predictions(val_dataset, args.num_batches)
print(f"  Val MSE:   {val_mse.mean():.8f}, n={len(val_gt)}")


def plot_density_mse(gt_phys, mse_per_point, title, save_path):
    n_bins = 50
    plt.rcParams.update({"font.size": 14})
    ncols = 4
    nrows = int(np.ceil(act_dim / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(28, 6 * nrows))
    axes_flat = axes.flatten()

    for d in range(act_dim):
        ax = axes_flat[d]
        vals = gt_phys[:, d]
        mse_vals = mse_per_point[:, d]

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

    fig.suptitle(title, fontsize=20)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


plot_density_mse(
    train_gt, train_mse,
    f"TRAIN — {args.label} (NFE={args.nfe}, MSE={train_mse.mean():.2e})",
    f"{OUTDIR}/{args.label}_train_density_mse.png",
)
plot_density_mse(
    val_gt, val_mse,
    f"VAL — {args.label} (NFE={args.nfe}, MSE={val_mse.mean():.2e})",
    f"{OUTDIR}/{args.label}_val_density_mse.png",
)
