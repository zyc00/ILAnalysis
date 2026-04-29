"""Eval chimera: arm from arm_only model, grip from regression model.

Uses the existing eval code from train_robomimic.py by patching the agent.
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
from mip.envs.robomimic.robomimic_env import make_vec_env

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--arm_ckpt", required=True)
parser.add_argument("--grip_ckpt", required=True)
parser.add_argument("--eval_episodes", type=int, default=50)
parser.add_argument("--grip_loss_type", default="regression")
args = parser.parse_args()

# Load arm agent
with initialize_config_dir(config_dir=os.path.abspath("examples/configs"), version_base=None):
    arm_config = compose(config_name="main", overrides=[
        f"task={args.task}", "network=chiunet", "optimization.loss_type=regression_arm_only",
        "task.val_dataset_percentage=0.1",
    ])
OmegaConf.update(arm_config, "task.horizon", int(2 ** np.ceil(np.log2(arm_config.task.horizon))))

envs = make_vec_env(arm_config.task, seed=2)
obs_reset, _ = envs.reset()
OmegaConf.update(arm_config, "task.obs_dim", obs_reset.shape[-1])

dataset = make_dataset(arm_config.task, mode="train")

arm_agent = TrainingAgent(arm_config)
arm_agent.load(args.arm_ckpt)
arm_agent.eval()

# Load grip agent
with initialize_config_dir(config_dir=os.path.abspath("examples/configs"), version_base=None):
    grip_config = compose(config_name="main", overrides=[
        f"task={args.task}", "network=chiunet", f"optimization.loss_type={args.grip_loss_type}",
        "task.val_dataset_percentage=0.1",
    ])
OmegaConf.update(grip_config, "task.horizon", arm_config.task.horizon)
OmegaConf.update(grip_config, "task.obs_dim", arm_config.task.obs_dim)

grip_agent = TrainingAgent(grip_config)
grip_agent.load(args.grip_ckpt)
grip_agent.eval()

act_dim = arm_config.task.act_dim
grip_dims = [9, 19] if act_dim == 20 else [9] if act_dim == 10 else [act_dim - 1]

print(f"Task: {args.task}, act_dim={act_dim}, grip_dims={grip_dims}")

# Create chimera agent: patch arm_agent's sample to merge grip from grip_agent
original_sample = arm_agent.sample

def chimera_sample(act_0, obs, num_steps=-1, use_ema=True):
    arm_pred = original_sample(act_0, obs, num_steps=num_steps, use_ema=use_ema)
    with torch.no_grad():
        grip_pred = grip_agent.sample(act_0, obs, num_steps=1, use_ema=use_ema)
    result = arm_pred.clone()
    for gd in grip_dims:
        result[:, :, gd] = grip_pred[:, :, gd]
    return result

arm_agent.sample = chimera_sample

# Use existing eval function
sys.path.insert(0, "examples")
from train_robomimic import eval as eval_fn

config = arm_config
OmegaConf.update(config, "log.eval_episodes", args.eval_episodes)

from mip.logger import Logger
logger = Logger(config)

metrics = eval_fn(config, envs, dataset, arm_agent, logger, num_steps=1)

for k, v in metrics.items():
    if "success" in k or "reward" in k:
        print(f"{k}: {v}")
