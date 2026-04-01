"""Detailed error breakdown on val set: per-dim, per-timestep, tail analysis."""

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

OUTDIR = "analysis/results/error_analysis"
os.makedirs(OUTDIR, exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--label", required=True)
parser.add_argument("--num_batches", type=int, default=30)
args = parser.parse_args()

# Configs for all 3 methods
methods = [
    ("mip", 1, f"{args.task}_mip_chiunet_256_seed2"),
    ("flow", 9, f"{args.task}_flow_chiunet_256_seed2"),
    ("regression", 1, f"{args.task}_regression_chiunet_256_seed2"),
]

# Find checkpoints
ckpt_dir = "checkpoints"
method_ckpts = {}
for loss, nfe, prefix in methods:
    matches = [f for f in os.listdir(ckpt_dir) if f.startswith(prefix)]
    if matches:
        method_ckpts[loss] = (nfe, os.path.join(ckpt_dir, sorted(matches)[-1]))
        print(f"{loss}: {method_ckpts[loss][1]}")
    else:
        print(f"{loss}: NO CHECKPOINT FOUND for {prefix}")

# Load config and datasets once
with initialize_config_dir(config_dir=os.path.abspath("examples/configs"), version_base=None):
    config = compose(config_name="main", overrides=[
        f"task={args.task}",
        "network=chiunet",
        "optimization.loss_type=mip",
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

act_dim = config.task.act_dim
start = config.task.obs_steps - 1
end = start + config.task.act_steps
act_steps = config.task.act_steps

if act_dim == 20:
    dim_labels = [f"r0_{s}" for s in ["x","y","z","r1","r2","r3","r4","r5","r6","grip"]] + \
                 [f"r1_{s}" for s in ["x","y","z","r1","r2","r3","r4","r5","r6","grip"]]
elif act_dim == 10:
    dim_labels = ["x", "y", "z", "r1", "r2", "r3", "r4", "r5", "r6", "grip"]
else:
    dim_labels = ["x", "y", "z", "rx", "ry", "rz", "grip"]

print(f"Task: {args.task}, act_dim={act_dim}, act_steps={act_steps}, slice=[{start}:{end}]")


def collect_val(loss_type, nfe, ckpt_path):
    """Collect val predictions, return (N, act_steps, act_dim) arrays."""
    with initialize_config_dir(config_dir=os.path.abspath("examples/configs"), version_base=None):
        cfg = compose(config_name="main", overrides=[
            f"task={args.task}",
            "network=chiunet",
            f"optimization.loss_type={loss_type}",
            "task.val_dataset_percentage=0.1",
        ])
    if cfg.network.network_type == "chiunet":
        OmegaConf.update(cfg, "task.horizon", int(2 ** np.ceil(np.log2(cfg.task.horizon))))
    OmegaConf.update(cfg, "task.obs_dim", sample0["obs"]["state"].shape[-1])

    agent = TrainingAgent(cfg)
    agent.load(ckpt_path)
    agent.eval()
    device = cfg.optimization.device

    dl = torch.utils.data.DataLoader(val_dataset, batch_size=256, shuffle=False, num_workers=4)
    all_gt, all_pred = [], []
    with torch.no_grad():
        for i, batch in enumerate(dl):
            if i >= args.num_batches:
                break
            obs = batch["obs"]["state"].to(device)[:, :config.task.obs_steps, :]
            gt = batch["action"].to(device)[:, :config.task.horizon, :]
            noise = torch.randn_like(gt)
            pred = agent.sample(noise, obs, num_steps=nfe)
            all_gt.append(gt[:, start:end, :].cpu().numpy())
            all_pred.append(pred[:, start:end, :].cpu().numpy())

    all_gt = np.concatenate(all_gt, axis=0)   # (N, act_steps, act_dim)
    all_pred = np.concatenate(all_pred, axis=0)

    gt_phys = act_normalizer.unnormalize(all_gt.reshape(-1, act_dim)).reshape(all_gt.shape)
    pred_phys = act_normalizer.unnormalize(all_pred.reshape(-1, act_dim)).reshape(all_pred.shape)
    se = (gt_phys - pred_phys) ** 2  # (N, act_steps, act_dim)
    return gt_phys, pred_phys, se


# Collect for all methods
results = {}
for loss, (nfe, ckpt) in method_ckpts.items():
    print(f"\nCollecting {loss}...")
    gt, pred, se = collect_val(loss, nfe, ckpt)
    results[loss] = {"gt": gt, "pred": pred, "se": se}
    print(f"  shape: {se.shape}, global MSE: {se.mean():.6f}")

method_names = list(results.keys())
colors = {"mip": "C0", "flow": "C1", "regression": "C2"}

# ========== 1. Per-dimension val MSE ==========
print("\n=== Per-dimension val MSE ===")
fig, ax = plt.subplots(1, 1, figsize=(max(14, act_dim * 1.2), 6))

x = np.arange(act_dim)
width = 0.25
for i, m in enumerate(method_names):
    per_dim_mse = results[m]["se"].reshape(-1, act_dim).mean(axis=0)
    ax.bar(x + i * width, per_dim_mse, width, label=m, color=colors[m], alpha=0.7)
    for d in range(act_dim):
        print(f"  {m} {dim_labels[d]}: {per_dim_mse[d]:.6f}")

ax.set_xticks(x + width)
ax.set_xticklabels(dim_labels, fontsize=11, rotation=45 if act_dim > 10 else 0)
ax.set_ylabel("MSE (physical)", fontsize=14)
ax.set_title(f"Per-Dimension Val MSE — {args.label}", fontsize=16)
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(f"{OUTDIR}/{args.label}_per_dim_mse.png", dpi=150, bbox_inches="tight")
print(f"Saved: {OUTDIR}/{args.label}_per_dim_mse.png")

# ========== 2. Per-timestep val MSE ==========
print("\n=== Per-timestep val MSE ===")
fig, ax = plt.subplots(1, 1, figsize=(10, 6))

for m in method_names:
    per_step_mse = results[m]["se"].mean(axis=(0, 2))  # (act_steps,)
    ax.plot(range(act_steps), per_step_mse, "-o", label=m, color=colors[m], linewidth=2, markersize=6)
    for t in range(act_steps):
        print(f"  {m} step {t}: {per_step_mse[t]:.6f}")

ax.set_xlabel("Action Timestep", fontsize=14)
ax.set_ylabel("MSE (physical)", fontsize=14)
ax.set_title(f"Per-Timestep Val MSE — {args.label}", fontsize=16)
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTDIR}/{args.label}_per_step_mse.png", dpi=150, bbox_inches="tight")
print(f"Saved: {OUTDIR}/{args.label}_per_step_mse.png")

# ========== 3. Error tail analysis ==========
print("\n=== Error tail analysis ===")
fig, ax = plt.subplots(1, 1, figsize=(10, 6))

for m in method_names:
    se_flat = results[m]["se"].reshape(-1)
    sorted_se = np.sort(se_flat)
    cdf = np.arange(1, len(sorted_se) + 1) / len(sorted_se)
    ax.plot(sorted_se, cdf, label=m, color=colors[m], linewidth=2)

    p50 = np.median(se_flat)
    p95 = np.percentile(se_flat, 95)
    p99 = np.percentile(se_flat, 99)
    max_se = se_flat.max()
    print(f"  {m}: median={p50:.6f}, 95th={p95:.4f}, 99th={p99:.4f}, max={max_se:.4f}")

ax.set_xlabel("Squared Error", fontsize=14)
ax.set_ylabel("CDF", fontsize=14)
ax.set_title(f"Error Distribution CDF — {args.label}", fontsize=16)
ax.set_xlim(0, np.percentile(np.concatenate([results[m]["se"].flatten() for m in method_names]), 99))
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTDIR}/{args.label}_error_cdf.png", dpi=150, bbox_inches="tight")
print(f"Saved: {OUTDIR}/{args.label}_error_cdf.png")

# ========== 4. Per-dim per-timestep heatmap ==========
print("\n=== Per-dim per-timestep heatmap ===")
fig, axes = plt.subplots(1, len(method_names), figsize=(8 * len(method_names), 6))
if len(method_names) == 1:
    axes = [axes]

for ax, m in zip(axes, method_names):
    heatmap = results[m]["se"].mean(axis=0)  # (act_steps, act_dim)
    im = ax.imshow(heatmap.T, aspect="auto", cmap="Reds")
    ax.set_xlabel("Timestep", fontsize=12)
    ax.set_ylabel("Action Dim", fontsize=12)
    ax.set_yticks(range(act_dim))
    ax.set_yticklabels(dim_labels, fontsize=9)
    ax.set_title(f"{m}", fontsize=14)
    plt.colorbar(im, ax=ax, label="MSE")

fig.suptitle(f"MSE Heatmap (timestep × dim) — {args.label}", fontsize=16)
plt.tight_layout()
plt.savefig(f"{OUTDIR}/{args.label}_heatmap.png", dpi=150, bbox_inches="tight")
print(f"Saved: {OUTDIR}/{args.label}_heatmap.png")

print("\nDone!")
