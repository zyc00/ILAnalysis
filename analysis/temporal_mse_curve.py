"""Plot MSE as a function of trajectory progress (normalized time) for 3 methods.

Averages across val trajectories, shows where errors start to grow.
"""

import sys
sys.path.insert(0, ".")

import os
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import numpy as np
import torch
import h5py
import matplotlib.pyplot as plt
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from mip.agent import TrainingAgent
from mip.datasets.robomimic_dataset import make_dataset, data_to_obs
from mip.dataset_utils import RotationTransformer

OUTDIR = "analysis/results/error_analysis"
os.makedirs(OUTDIR, exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--label", required=True)
parser.add_argument("--n_trajs", type=int, default=10)
args = parser.parse_args()

rotation_transformer = RotationTransformer(from_rep="axis_angle", to_rep="rotation_6d")

with initialize_config_dir(config_dir=os.path.abspath("examples/configs"), version_base=None):
    cfg = compose(config_name="main", overrides=[
        f"task={args.task}", "network=chiunet", "optimization.loss_type=mip",
        "task.val_dataset_percentage=0.1",
    ])
OmegaConf.update(cfg, "task.horizon", int(2 ** np.ceil(np.log2(cfg.task.horizon))))
train_ds = make_dataset(cfg.task, mode="train")
train_norm = train_ds.get_normalizer()
act_normalizer = train_norm["action"]
OmegaConf.update(cfg, "task.obs_dim", train_ds[0]["obs"]["state"].shape[-1])

from huggingface_hub import hf_hub_download
hdf5_path = hf_hub_download(repo_id=cfg.task.dataset_repo, filename=cfg.task.dataset_filename, repo_type="dataset")

val_trajs = []
with h5py.File(hdf5_path, "r") as f:
    keys = sorted(f["data"].keys())
    for k in keys[int(len(keys) * 0.9):int(len(keys) * 0.9) + args.n_trajs]:
        raw_obs = {ok: f["data"][k]["obs"][ok][:].astype(np.float32) for ok in cfg.task.obs_keys}
        raw_act = f["data"][k]["actions"][:].astype(np.float32)
        data = data_to_obs(raw_obs, raw_act, cfg.task.obs_keys,
                          abs_action=cfg.task.abs_action, rotation_transformer=rotation_transformer)
        val_trajs.append((data["obs"], data["action"]))

device = cfg.optimization.device
obs_steps = cfg.task.obs_steps
horizon = cfg.task.horizon
start = obs_steps - 1
act_dim = cfg.task.act_dim

if act_dim == 20:
    ng = [d for d in range(20) if d not in [9, 19]]
elif act_dim == 10:
    ng = [d for d in range(10) if d != 9]
else:
    ng = list(range(act_dim - 1))

methods = [
    ("mip", 1, f"{args.task}_mip_chiunet_256_seed2"),
    ("flow", 9, f"{args.task}_flow_chiunet_256_seed2"),
    ("regression", 1, f"{args.task}_regression_chiunet_256_seed2"),
]
colors = {"mip": "C0", "flow": "C1", "regression": "C2"}

# Bin into 20 time segments (normalized 0-1)
n_bins = 20


def predict_traj(agent, nfe, obs_traj):
    T = len(obs_traj)
    obs_norm = train_norm["obs"]["state"].normalize(obs_traj)
    preds = np.zeros((T, act_dim))
    with torch.no_grad():
        for t in range(T):
            s = max(0, t - obs_steps + 1)
            ow = obs_norm[s:t+1]
            if len(ow) < obs_steps:
                ow = np.concatenate([np.repeat(ow[:1], obs_steps - len(ow), axis=0), ow])
            obs_in = torch.tensor(ow, dtype=torch.float32).unsqueeze(0).to(device)
            noise = torch.randn(1, horizon, act_dim, device=device)
            pred = agent.sample(noise, obs_in, num_steps=nfe)
            preds[t] = act_normalizer.unnormalize(pred[0, start, :].cpu().numpy().reshape(1, -1)).flatten()
    return preds


# Collect per-bin MSE for each method
method_bin_mse = {}

for loss, nfe, prefix in methods:
    print(f"Processing {loss}...")
    with initialize_config_dir(config_dir=os.path.abspath("examples/configs"), version_base=None):
        c = compose(config_name="main", overrides=[
            f"task={args.task}", "network=chiunet", f"optimization.loss_type={loss}",
            "task.val_dataset_percentage=0.1",
        ])
    OmegaConf.update(c, "task.horizon", int(2 ** np.ceil(np.log2(c.task.horizon))))
    OmegaConf.update(c, "task.obs_dim", cfg.task.obs_dim)
    ckpts = [f for f in os.listdir("checkpoints") if f.startswith(prefix)]
    if not ckpts:
        continue
    agent = TrainingAgent(c)
    agent.load(f"checkpoints/{sorted(ckpts)[-1]}")
    agent.eval()

    # For each bin, accumulate SE values
    bin_se_all = [[] for _ in range(n_bins)]
    bin_se_xyz = [[] for _ in range(n_bins)]
    bin_se_rot = [[] for _ in range(n_bins)]

    for i, (obs_t, act_t) in enumerate(val_trajs):
        print(f"  traj {i}...")
        T = len(obs_t)
        preds = predict_traj(agent, nfe, obs_t)
        gt = act_normalizer.unnormalize(act_normalizer.normalize(act_t))
        se = (preds - gt) ** 2

        for t in range(T):
            progress = t / T  # 0 to 1
            b = min(int(progress * n_bins), n_bins - 1)
            bin_se_all[b].append(se[t, ng].mean())
            bin_se_xyz[b].append(se[t, :3].mean())
            if act_dim == 20:
                bin_se_rot[b].append(se[t, 3:9].mean() + se[t, 13:19].mean())
            elif act_dim == 10:
                bin_se_rot[b].append(se[t, 3:9].mean())

    method_bin_mse[loss] = {
        "all": [np.mean(b) if b else 0 for b in bin_se_all],
        "xyz": [np.mean(b) if b else 0 for b in bin_se_xyz],
        "rot": [np.mean(b) if b else 0 for b in bin_se_rot],
    }

# Plot
bin_centers = np.linspace(0.025, 0.975, n_bins)

fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)

for ax, group, title in zip(axes, ["xyz", "rot", "all"], ["Position (xyz)", "Rotation (rot6d)", "All non-grip"]):
    for loss, _, _ in methods:
        if loss not in method_bin_mse:
            continue
        ax.plot(bin_centers * 100, method_bin_mse[loss][group], "-o", color=colors[loss],
                linewidth=2, markersize=4, label=loss)
    ax.set_ylabel("MSE", fontsize=14)
    ax.set_title(title, fontsize=16)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)

axes[-1].set_xlabel("Trajectory Progress (%)", fontsize=14)
fig.suptitle(f"MSE vs Trajectory Progress — {args.label}\n(averaged over {args.n_trajs} val trajectories)", fontsize=18)
plt.tight_layout()
plt.savefig(f"{OUTDIR}/{args.label}_temporal_mse.png", dpi=150, bbox_inches="tight")
print(f"Saved: {OUTDIR}/{args.label}_temporal_mse.png")
