"""Render chimera eval episodes (arm_only arm + grip from another model)."""

import sys
sys.path.insert(0, ".")
sys.path.insert(0, "examples")

import os
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import numpy as np
import torch
import imageio
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from mip.agent import TrainingAgent
from mip.datasets.robomimic_dataset import make_dataset
from mip.envs.robomimic.robomimic_env import make_vec_env
from train_robomimic import eval as eval_fn

OUTDIR = "analysis/results/videos"
os.makedirs(OUTDIR, exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--arm_ckpt", required=True)
parser.add_argument("--grip_ckpt", required=True)
parser.add_argument("--grip_loss_type", default="mip")
parser.add_argument("--label", required=True)
parser.add_argument("--n_episodes", type=int, default=10)
args = parser.parse_args()

# Arm agent
with initialize_config_dir(config_dir=os.path.abspath("examples/configs"), version_base=None):
    arm_config = compose(config_name="main", overrides=[
        f"task={args.task}", "network=chiunet", "optimization.loss_type=regression_arm_only",
        "task.val_dataset_percentage=0.1",
    ])
OmegaConf.update(arm_config, "task.horizon", int(2 ** np.ceil(np.log2(arm_config.task.horizon))))
OmegaConf.update(arm_config, "task.save_video", True)

envs = make_vec_env(arm_config.task, seed=42)
obs, _ = envs.reset()
OmegaConf.update(arm_config, "task.obs_dim", obs.shape[-1])
OmegaConf.update(arm_config, "log.eval_episodes", args.n_episodes)

dataset = make_dataset(arm_config.task, mode="train")

arm_agent = TrainingAgent(arm_config)
arm_agent.load(args.arm_ckpt)
arm_agent.eval()

# Grip agent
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

# Patch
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

# Render using same logic as render_episodes.py
config = arm_config
normalizer = dataset.normalizer
action_type = getattr(config.task, "action_type", "absolute")
device = config.optimization.device

# Get robosuite env for rendering
inner_env = envs.envs[0].env.env
robosuite_env = inner_env.env.env
def capture_frame():
    return robosuite_env.sim.render(height=480, width=640, camera_name="agentview")[::-1]

test_frame = capture_frame()
print(f"Render OK: {test_frame.shape}")

saved = 0
total_ep = 0

while saved < args.n_episodes:
    ep_reward = [0.0] * config.task.num_envs
    obs, _ = envs.reset()
    t = 0
    frames = []

    while t < config.task.max_episode_steps:
        frames.append(capture_frame())

        obs_raw_np = obs.astype(np.float32)
        obs_normed = dataset.normalizer["obs"]["state"].normalize(obs_raw_np)
        obs_tensor = torch.tensor(obs_normed, device=device, dtype=torch.float32)
        obs_input = {"state": obs_tensor}

        act_0 = torch.randn(
            (config.task.num_envs, config.task.horizon, config.task.act_dim), device=device
        )

        with torch.no_grad():
            act_normed = arm_agent.sample(act_0=act_0, obs=obs_input, num_steps=1, use_ema=True)

        act_normed = act_normed.detach().cpu().numpy()
        act = dataset.normalizer["action"].unnormalize(act_normed)

        start = config.task.obs_steps - 1
        end = start + config.task.act_steps
        act = act[:, start:end, :]

        if config.task.abs_action and config.task.env_name in ["can", "lift", "square", "tool_hang", "transport"]:
            act = dataset.undo_transform_action(act)

        obs, reward, terminated, truncated, info = envs.step(act)
        ep_reward = [ep_reward[i] + reward[i] for i in range(config.task.num_envs)]
        t += config.task.act_steps

    success = ep_reward[0] > 0
    total_ep += 1
    status = "success" if success else "failure"
    video_path = f"{OUTDIR}/{args.label}_ep{total_ep}_{status}.mp4"
    if frames:
        imageio.mimsave(video_path, frames, fps=20)
        print(f"Ep {total_ep}: {status}, reward={ep_reward[0]:.1f}, frames={len(frames)}, saved to {video_path}")
    saved += 1

print(f"Done! Saved {saved} episodes.")
