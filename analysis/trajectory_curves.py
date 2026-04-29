"""Plot predicted vs GT action curves on val trajectories for 3 methods."""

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

OUTDIR = "analysis/results/trajectory_curves"
os.makedirs(OUTDIR, exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--label", required=True)
parser.add_argument("--n_trajs", type=int, default=5)
parser.add_argument("--seed", default=None, help="Checkpoint seed to use (e.g. seed2)")
args = parser.parse_args()

methods = [
    ("mip", 1),
    ("flow", 9),
    ("regression", 1),
    ("regression_arm_only", 1),
]

# Load config and val dataset
with initialize_config_dir(config_dir=os.path.abspath("examples/configs"), version_base=None):
    cfg0 = compose(config_name="main", overrides=[
        f"task={args.task}", "network=chiunet", "optimization.loss_type=mip",
        "task.val_dataset_percentage=0.1",
    ])
OmegaConf.update(cfg0, "task.horizon", int(2 ** np.ceil(np.log2(cfg0.task.horizon))))

train_ds = make_dataset(cfg0.task, mode="train")
train_norm = train_ds.get_normalizer()
act_norm = train_norm["action"]
val_ds = make_dataset(cfg0.task, mode="val")
val_ds.normalizer = train_norm

sample0 = train_ds[0]
obs_dim = sample0["obs"]["state"].shape[-1]
OmegaConf.update(cfg0, "task.obs_dim", obs_dim)

act_dim = cfg0.task.act_dim
horizon = cfg0.task.horizon
obs_steps = cfg0.task.obs_steps
act_steps = cfg0.task.act_steps
start = obs_steps - 1
end = start + act_steps

if act_dim == 20:
    dim_labels = [f"r0_{s}" for s in ["x","y","z","r1","r2","r3","r4","r5","r6","grip"]] + \
                 [f"r1_{s}" for s in ["x","y","z","r1","r2","r3","r4","r5","r6","grip"]]
elif act_dim == 10:
    dim_labels = ["x", "y", "z", "r1", "r2", "r3", "r4", "r5", "r6", "grip"]
else:
    dim_labels = ["x", "y", "z", "rx", "ry", "rz", "grip"]

# Load val trajectories from val dataset buffer (correct split)
val_trajs_obs = []
val_trajs_act = []
ep_ends = list(val_ds.replay_buffer.episode_ends)
for i in range(min(args.n_trajs, len(ep_ends))):
    ep_start = 0 if i == 0 else ep_ends[i - 1]
    ep_end = ep_ends[i]
    obs_traj = val_ds.replay_buffer["obs"][ep_start:ep_end]
    act_traj = val_ds.replay_buffer["action"][ep_start:ep_end]
    val_trajs_obs.append(obs_traj)
    val_trajs_act.append(act_traj)

print(f"Loaded {len(val_trajs_obs)} val trajectories")
print(f"Traj lengths: {[t.shape[0] for t in val_trajs_obs]}")

# For each trajectory, do autoregressive prediction:
# slide a window of obs_steps, predict act_steps, take first prediction at each step
def predict_trajectory(agent, loss_type, nfe, obs_traj, act_traj):
    """Predict action for each timestep using sliding window.

    obs_traj and act_traj are raw (unnormalized) from replay buffer.
    """
    T = len(obs_traj)
    obs_normed = train_norm["obs"]["state"].normalize(obs_traj)
    act_normed = train_norm["action"].normalize(act_traj)

    predictions = np.zeros_like(act_traj)

    device = cfg0.optimization.device

    with torch.no_grad():
        for t in range(T):
            obs_s = max(0, t - obs_steps + 1)
            obs_window = obs_normed[obs_s:t+1]
            if len(obs_window) < obs_steps:
                pad = np.repeat(obs_window[:1], obs_steps - len(obs_window), axis=0)
                obs_window = np.concatenate([pad, obs_window], axis=0)

            obs_t = torch.tensor(obs_window, dtype=torch.float32).unsqueeze(0).to(device)
            noise = torch.randn(1, horizon, act_dim, device=device)
            pred = agent.sample(noise, obs_t, num_steps=nfe)
            pred_np = pred[0, start, :].cpu().numpy()
            predictions[t] = train_norm["action"].unnormalize(pred_np.reshape(1, -1)).flatten()

    gt_phys = act_traj.copy()  # already in physical space
    return gt_phys, predictions


# Load agents and predict
colors = {"mip": "C0", "flow": "C1", "regression": "C2", "regression_arm_only": "C3"}
all_predictions = {}

for loss, nfe in methods:
    with initialize_config_dir(config_dir=os.path.abspath("examples/configs"), version_base=None):
        cfg = compose(config_name="main", overrides=[
            f"task={args.task}", "network=chiunet", f"optimization.loss_type={loss}",
            "task.val_dataset_percentage=0.1",
        ])
    OmegaConf.update(cfg, "task.horizon", int(2 ** np.ceil(np.log2(cfg.task.horizon))))
    OmegaConf.update(cfg, "task.obs_dim", obs_dim)

    # Try final checkpoint first, then regular, for multiple seeds
    # Checkpoint names use env_name_env_type_obs_type (no action type suffix)
    task_base = f"{cfg0.task.env_name}_{cfg0.task.env_type}_{cfg0.task.obs_type}"
    prefix = None
    seed_list = [args.seed] if args.seed else ["seed5", "seed3", "seed2"]
    for seed in seed_list:
        p = f"{task_base}_{loss}_chiunet_256_{seed}_final"
        if any(f.startswith(p) for f in os.listdir("checkpoints")):
            prefix = p
            break
        p = f"{task_base}_{loss}_chiunet_256_{seed}"
        if any(f.startswith(p) for f in os.listdir("checkpoints")):
            prefix = p
            break
    if prefix is None:
        prefix = f"{task_base}_{loss}_chiunet_256_seed2"
    ckpts = [f for f in os.listdir("checkpoints") if f.startswith(prefix)]
    if not ckpts:
        print(f"No checkpoint for {loss}")
        continue
    ckpt = f"checkpoints/{sorted(ckpts)[-1]}"

    agent = TrainingAgent(cfg)
    agent.load(ckpt)
    agent.eval()

    preds_all = []
    for i in range(len(val_trajs_obs)):
        print(f"  {loss} traj {i}...")
        gt, pred = predict_trajectory(agent, loss, nfe, val_trajs_obs[i], val_trajs_act[i])
        preds_all.append((gt, pred))
    all_predictions[loss] = preds_all

# Plot: for each trajectory, plot dims (focus on xyz + grip)
plot_dims = list(range(act_dim))

for traj_idx in range(len(val_trajs_obs)):
    n_plot = len(plot_dims)
    fig, axes = plt.subplots(n_plot, 1, figsize=(16, 3 * n_plot), sharex=True)

    gt = all_predictions[methods[0][0]][traj_idx][0]  # GT is same for all methods
    T = len(gt)

    for ax_idx, d in enumerate(plot_dims):
        ax = axes[ax_idx]
        ax.plot(range(T), gt[:, d], "k-", linewidth=2, label="GT", alpha=0.8)

        for loss, nfe in methods:
            if loss not in all_predictions:
                continue
            pred = all_predictions[loss][traj_idx][1]
            ax.plot(range(T), pred[:, d], "-", color=colors[loss], linewidth=1.2,
                    label=loss, alpha=0.7)

        ax.set_ylabel(dim_labels[d], fontsize=12)
        if ax_idx == 0:
            ax.legend(fontsize=10, ncol=4)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Timestep", fontsize=12)
    fig.suptitle(f"Val Traj {traj_idx} — {args.label}", fontsize=16)
    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/{args.label}_traj{traj_idx}.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {OUTDIR}/{args.label}_traj{traj_idx}.png")

print("Done!")
