"""Compute train and val MSE for val-split models.

Normalizer statistics come from train set only (180 trajectories).
Both train and val MSE use the same normalizer.
"""

import sys
sys.path.insert(0, ".")

import os
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from mip.agent import TrainingAgent
from mip.datasets.robomimic_dataset import make_dataset

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--ckpt", required=True)
parser.add_argument("--loss_type", default="mip")
parser.add_argument("--nfe", type=int, default=1)
parser.add_argument("--num_batches", type=int, default=20)
parser.add_argument("--num_noise", type=int, default=3)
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

# Load train dataset — normalizer comes from here
train_dataset = make_dataset(config.task, mode="train")
train_normalizer = train_dataset.get_normalizer()
act_normalizer = train_normalizer["action"]

# Load val dataset — uses same config but mode="val"
val_dataset = make_dataset(config.task, mode="val")

# CRITICAL: override val dataset's normalizer with train normalizer
# so val data is in the same normalized space as the model
val_dataset.normalizer = train_normalizer

# Get obs_dim
sample0 = train_dataset[0]
obs_dim = sample0["obs"]["state"].shape[-1]
OmegaConf.update(config, "task.obs_dim", obs_dim)

print(f"Train: {len(train_dataset)} samples, Val: {len(val_dataset)} samples")
print(f"obs_dim={obs_dim}, act_dim={config.task.act_dim}, horizon={config.task.horizon}")

# Load agent
agent = TrainingAgent(config)
agent.load(args.ckpt)
agent.eval()
device = config.optimization.device
print(f"Loaded: {args.ckpt}")


def compute_mse(dataset, normalizer_action, label):
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=256, shuffle=False, num_workers=4
    )

    # Match eval slicing: act[:, start:end, :]
    start = config.task.obs_steps - 1
    end = start + config.task.act_steps

    all_gt = []
    all_pred = []

    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= args.num_batches:
                break
            obs = batch["obs"]["state"].to(device)[:, :config.task.obs_steps, :]
            gt = batch["action"].to(device)[:, :config.task.horizon, :]

            # Single noise sample, same as eval
            noise = torch.randn_like(gt)
            pred = agent.sample(noise, obs, num_steps=args.nfe)

            # Slice to match eval: only act_steps used
            gt_slice = gt[:, start:end, :].cpu().numpy()
            pred_slice = pred[:, start:end, :].cpu().numpy()

            all_gt.append(gt_slice)
            all_pred.append(pred_slice)

    all_gt = np.concatenate(all_gt, axis=0).reshape(-1, config.task.act_dim)
    all_pred = np.concatenate(all_pred, axis=0).reshape(-1, config.task.act_dim)

    # Unnormalize using TRAIN normalizer
    gt_phys = normalizer_action.unnormalize(all_gt)
    pred_phys = normalizer_action.unnormalize(all_pred)
    mse_phys = ((gt_phys - pred_phys) ** 2).mean()

    # Also compute normalized MSE
    mse_norm = ((all_gt - all_pred) ** 2).mean()

    print(f"{label}: MSE(physical)={mse_phys:.8f}, MSE(normalized)={mse_norm:.8f}, n_points={len(all_gt)}")
    return mse_phys, mse_norm


print(f"\n--- {args.task} / {args.loss_type} / NFE={args.nfe} ---")
train_mse_phys, train_mse_norm = compute_mse(train_dataset, act_normalizer, "TRAIN")
val_mse_phys, val_mse_norm = compute_mse(val_dataset, act_normalizer, "VAL")

print(f"\nSummary:")
print(f"  Train MSE (phys): {train_mse_phys:.8f}")
print(f"  Val   MSE (phys): {val_mse_phys:.8f}")
print(f"  Ratio val/train:  {val_mse_phys/train_mse_phys:.1f}x")
