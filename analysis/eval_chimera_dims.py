"""Eval chimera with different dim combinations from arm_only and MIP."""

import sys
sys.path.insert(0, ".")
sys.path.insert(0, "examples")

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
from train_robomimic import eval as eval_fn
from mip.logger import Logger

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--arm_ckpt", required=True)
parser.add_argument("--mip_ckpt", required=True)
parser.add_argument("--eval_episodes", type=int, default=50)
args = parser.parse_args()

# Load arm_only agent
with initialize_config_dir(config_dir=os.path.abspath("examples/configs"), version_base=None):
    arm_config = compose(config_name="main", overrides=[
        f"task={args.task}", "network=chiunet", "optimization.loss_type=regression_arm_only",
        "task.val_dataset_percentage=0.1",
    ])
OmegaConf.update(arm_config, "task.horizon", int(2 ** np.ceil(np.log2(arm_config.task.horizon))))

envs = make_vec_env(arm_config.task, seed=42)
obs, _ = envs.reset()
OmegaConf.update(arm_config, "task.obs_dim", obs.shape[-1])
OmegaConf.update(arm_config, "log.eval_episodes", args.eval_episodes)

dataset = make_dataset(arm_config.task, mode="train")

arm_agent = TrainingAgent(arm_config)
arm_agent.load(args.arm_ckpt)
arm_agent.eval()

# Load MIP agent
with initialize_config_dir(config_dir=os.path.abspath("examples/configs"), version_base=None):
    mip_config = compose(config_name="main", overrides=[
        f"task={args.task}", "network=chiunet", "optimization.loss_type=mip",
        "task.val_dataset_percentage=0.1",
    ])
OmegaConf.update(mip_config, "task.horizon", arm_config.task.horizon)
OmegaConf.update(mip_config, "task.obs_dim", arm_config.task.obs_dim)

mip_agent = TrainingAgent(mip_config)
mip_agent.load(args.mip_ckpt)
mip_agent.eval()

act_dim = arm_config.task.act_dim
dim_labels = ["x", "y", "z", "r1", "r2", "r3", "r4", "r5", "r6", "grip"]

logger = Logger(arm_config)

original_arm_sample = arm_agent.sample

# Test different combinations: base = arm_only, swap in MIP dims
combos = [
    ("all_mip", list(range(act_dim))),
    ("all_arm_only", []),
    ("grip_only", [9]),
    ("xyz", [0, 1, 2]),
    ("xyz+grip", [0, 1, 2, 9]),
    ("rot", [3, 4, 5, 6, 7, 8]),
    ("rot+grip", [3, 4, 5, 6, 7, 8, 9]),
    ("xyz+rot", [0, 1, 2, 3, 4, 5, 6, 7, 8]),
    ("x", [0]),
    ("y", [1]),
    ("z", [2]),
    ("r1", [3]),
    ("r2", [4]),
    ("r3", [5]),
    ("r4", [6]),
    ("r5", [7]),
    ("r6", [8]),
]

print(f"Base: arm_only, swap in MIP dims")
print(f"Task: {args.task}, eval_episodes: {args.eval_episodes}")
print()

for combo_name, mip_dims in combos:
    def make_chimera(mip_dims_local=mip_dims):
        def chimera_sample(act_0, obs, num_steps=-1, use_ema=True):
            arm_pred = original_arm_sample(act_0, obs, num_steps=num_steps, use_ema=use_ema)
            if len(mip_dims_local) == act_dim:
                return mip_agent.sample(act_0, obs, num_steps=1, use_ema=use_ema)
            if len(mip_dims_local) == 0:
                return arm_pred
            with torch.no_grad():
                mip_pred = mip_agent.sample(act_0, obs, num_steps=1, use_ema=use_ema)
            result = arm_pred.clone()
            for d in mip_dims_local:
                result[:, :, d] = mip_pred[:, :, d]
            return result
        return chimera_sample

    arm_agent.sample = make_chimera()

    metrics = eval_fn(arm_config, envs, dataset, arm_agent, logger, num_steps=1)
    sr = metrics.get("mean_success_1", 0)
    dims_str = ",".join(dim_labels[d] for d in mip_dims) if mip_dims else "none"
    print(f"{combo_name:15s} (MIP dims: {dims_str:30s}): SR = {sr:.3f}")

# Restore
arm_agent.sample = original_arm_sample
