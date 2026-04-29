"""Plot |a| vs MSE for x, y, z dims, all methods."""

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

OUTDIR = "analysis/results/error_analysis"
os.makedirs(OUTDIR, exist_ok=True)

task = 'tool_hang_ph_state_delta_legacy'

with initialize_config_dir(config_dir=os.path.abspath("examples/configs"), version_base=None):
    cfg = compose(config_name="main", overrides=[f"task={task}", "network=chiunet", "optimization.loss_type=mip", "task.val_dataset_percentage=0.1"])
OmegaConf.update(cfg, "task.horizon", int(2 ** np.ceil(np.log2(cfg.task.horizon))))
train_ds = make_dataset(cfg.task, mode="train")
tn = train_ds.get_normalizer()
an = tn["action"]
val_ds = make_dataset(cfg.task, mode="val")
val_ds.normalizer = tn
OmegaConf.update(cfg, "task.obs_dim", train_ds[0]["obs"]["state"].shape[-1])
device = cfg.optimization.device
si = cfg.task.obs_steps - 1
ei = si + cfg.task.act_steps

configs = [
    ("Flow (SR=0.835)", "flow", "tool_hang_ph_state_flow_chiunet_256_seed5_success87", 9, "C1"),
    ("MIP (SR=0.74)", "mip", "tool_hang_ph_state_mip_chiunet_256_seed5_success82", 1, "C0"),
    ("Regression (SR=0.34)", "regression", "tool_hang_ph_state_regression_chiunet_256_seed5_success52", 1, "C2"),
    ("Arm_only (SR=0.465)", "regression_arm_only", "tool_hang_ph_state_regression_arm_only_chiunet_256_seed5_final", 1, "C3"),
]

dl = torch.utils.data.DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=4)

method_data = {}
for name, loss_type, prefix, nfe, color in configs:
    with initialize_config_dir(config_dir=os.path.abspath("examples/configs"), version_base=None):
        c = compose(config_name="main", overrides=[f"task={task}", "network=chiunet", f"optimization.loss_type={loss_type}", "task.val_dataset_percentage=0.1"])
    OmegaConf.update(c, "task.horizon", int(2 ** np.ceil(np.log2(c.task.horizon))))
    OmegaConf.update(c, "task.obs_dim", cfg.task.obs_dim)
    ckpts = [f for f in os.listdir("checkpoints") if f.startswith(prefix)]
    if not ckpts: continue
    agent = TrainingAgent(c)
    agent.load(f"checkpoints/{sorted(ckpts)[-1]}")
    agent.eval()

    all_gt, all_pred = [], []
    with torch.no_grad():
        for i, batch in enumerate(dl):
            if i >= 30: break
            obs = batch["obs"]["state"].to(device)[:, :cfg.task.obs_steps, :]
            gt = batch["action"].to(device)[:, :cfg.task.horizon, :]
            noise = torch.randn_like(gt)
            pred = agent.sample(noise, obs, num_steps=nfe)
            all_gt.append(gt[:, si:ei, :].cpu().numpy())
            all_pred.append(pred[:, si:ei, :].cpu().numpy())

    g = np.concatenate(all_gt, axis=0).reshape(-1, 10)
    p = np.concatenate(all_pred, axis=0).reshape(-1, 10)
    method_data[name] = (an.unnormalize(g), an.unnormalize(p), color)

n_bins = 15
plt.rcParams.update({"font.size": 14})
fig, axes = plt.subplots(1, 3, figsize=(24, 7))

for ax, (dim_idx, dim_name) in zip(axes, [(0, "x"), (1, "y"), (2, "z")]):
    gt_vals = np.abs(method_data[list(method_data.keys())[0]][0][:, dim_idx])
    bin_edges = np.linspace(0, np.percentile(gt_vals, 99), n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    for name in method_data:
        gp, pp, color = method_data[name]
        vals = np.abs(gp[:, dim_idx])
        se = (gp[:, dim_idx] - pp[:, dim_idx]) ** 2
        bin_mse = []
        for b in range(n_bins):
            mask = (vals >= bin_edges[b]) & (vals < bin_edges[b + 1])
            bin_mse.append(se[mask].mean() if mask.sum() > 100 else np.nan)
        ax.plot(bin_centers, bin_mse, "-o", color=color, linewidth=2, markersize=4, label=name)

    ax.set_xlabel(f"|{dim_name}| (physical)", fontsize=14)
    ax.set_ylabel("MSE", fontsize=14)
    ax.set_title(f"{dim_name} dimension", fontsize=16)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

fig.suptitle("Tool Hang Delta Legacy — |a| vs MSE per xyz dim (val set)", fontsize=18)
plt.tight_layout()
plt.savefig(f"{OUTDIR}/tool_hang_delta_legacy_a_vs_mse_xyz.png", dpi=150, bbox_inches="tight")
print(f"Saved: {OUTDIR}/tool_hang_delta_legacy_a_vs_mse_xyz.png")
