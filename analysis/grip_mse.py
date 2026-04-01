"""Compute grip MSE for grip=1 and grip=-1 separately on val set."""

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

grip_dims = [9, 19] if act_dim == 20 else [9] if act_dim == 10 else [6]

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

for gd in grip_dims:
    gt_g = gt_phys[:, gd]
    se_g = (gt_phys[:, gd] - pred_phys[:, gd]) ** 2

    mask_pos = gt_g > 0
    mask_neg = gt_g <= 0

    mse_pos = se_g[mask_pos].mean() if mask_pos.sum() > 0 else float('nan')
    mse_neg = se_g[mask_neg].mean() if mask_neg.sum() > 0 else float('nan')

    print(f"{args.label} grip_dim={gd}: grip=+1 MSE={mse_pos:.6f} (n={mask_pos.sum()}) | grip=-1 MSE={mse_neg:.6f} (n={mask_neg.sum()})")
