"""Render eval episodes with frame capture.

Directly adapted from train_robomimic.py eval function with video recording added.
"""

import sys
sys.path.insert(0, ".")

import os
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import numpy as np
import torch
import imageio
from contextlib import contextmanager
import time

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from mip.agent import TrainingAgent
from mip.action_utils import action_rel_to_abs, get_eef_state_from_obs
from mip.datasets.robomimic_dataset import make_dataset
from mip.envs.robomimic.robomimic_env import make_vec_env

OUTDIR = "analysis/results/videos"
os.makedirs(OUTDIR, exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--ckpt", required=True)
parser.add_argument("--loss_type", default="regression")
parser.add_argument("--label", required=True)
parser.add_argument("--n_episodes", type=int, default=10)
parser.add_argument("--only_failures", action="store_true")
args = parser.parse_args()

# Config
with initialize_config_dir(config_dir=os.path.abspath("examples/configs"), version_base=None):
    config = compose(config_name="main", overrides=[
        f"task={args.task}", "network=chiunet", f"optimization.loss_type={args.loss_type}",
        "task.val_dataset_percentage=0.1", "task.num_envs=1",
    ])

OmegaConf.update(config, "task.horizon", int(2 ** np.ceil(np.log2(config.task.horizon))))

# Env — need save_video=True to enable offscreen renderer
OmegaConf.update(config, "task.save_video", True)
envs = make_vec_env(config.task, seed=42)
obs, _ = envs.reset()
OmegaConf.update(config, "task.obs_dim", obs.shape[-1])

# Dataset (for normalizer + undo_transform_action)
dataset = make_dataset(config.task, mode="train")

# Agent
agent = TrainingAgent(config)
agent.load(args.ckpt)
agent.eval()

action_type = getattr(config.task, "action_type", "absolute")
num_steps = 1  # NFE

print(f"Task: {args.task}, label: {args.label}")
print(f"Checkpoint: {args.ckpt}")

# Get robosuite env for rendering
inner_env = envs.envs[0].env.env  # RobomimicLowdimWrapper
robosuite_env = inner_env.env.env  # robosuite TwoArmTransport

def capture_frame():
    return robosuite_env.sim.render(height=480, width=640, camera_name="agentview")[::-1]

# Test render
test_frame = capture_frame()
print(f"Render OK: {test_frame.shape}")

# --- Eval loop (copied from train_robomimic.py eval, with frame capture) ---
saved = 0
total_ep = 0

while saved < args.n_episodes:
    ep_reward = [0.0] * config.task.num_envs
    obs, _ = envs.reset()
    t = 0
    frames = []

    while t < config.task.max_episode_steps:
        # Capture frame
        frames.append(capture_frame())

        # --- Normalize (same as train_robomimic.py) ---
        if config.task.obs_type == "state":
            obs_raw_np = obs.astype(np.float32)

            if action_type == "relative":
                ref_obs = obs_raw_np[:, -1, :]
                eef_pos_batch, eef_rotmat_batch = get_eef_state_from_obs(
                    ref_obs, dataset.obs_keys, dataset.obs_key_dims
                )
                if "robot1_eef_pos" in dataset.obs_keys:
                    eef_pos_batch_1, eef_rotmat_batch_1 = get_eef_state_from_obs(
                        ref_obs, dataset.obs_keys, dataset.obs_key_dims, robot_prefix="robot1"
                    )

            obs_normed = dataset.normalizer["obs"]["state"].normalize(obs_raw_np)
            obs_tensor = torch.tensor(obs_normed, device=config.optimization.device, dtype=torch.float32)
            obs_input = {"state": obs_tensor}

        act_0 = torch.randn(
            (config.task.num_envs, config.task.horizon, config.task.act_dim),
            device=config.optimization.device,
        )

        # --- Sample ---
        with torch.no_grad():
            act_normed = agent.sample(act_0=act_0, obs=obs_input, num_steps=num_steps, use_ema=True)

        # --- Unnormalize (same as train_robomimic.py) ---
        act_normed = act_normed.detach().to("cpu").numpy()
        act = dataset.normalizer["action"].unnormalize(act_normed)

        start = config.task.obs_steps - 1
        end = start + config.task.act_steps
        act = act[:, start:end, :]

        if action_type == "relative":
            act_dim = act.shape[-1]
            for env_idx in range(config.task.num_envs):
                if act_dim == 20:
                    act_2arm = act[env_idx].reshape(-1, 2, 10)
                    act_2arm[:, 0] = action_rel_to_abs(eef_pos_batch[env_idx], eef_rotmat_batch[env_idx], act_2arm[:, 0])
                    act_2arm[:, 1] = action_rel_to_abs(eef_pos_batch_1[env_idx], eef_rotmat_batch_1[env_idx], act_2arm[:, 1])
                    act[env_idx] = act_2arm.reshape(-1, 20)
                else:
                    act[env_idx] = action_rel_to_abs(eef_pos_batch[env_idx], eef_rotmat_batch[env_idx], act[env_idx])

        if config.task.abs_action and config.task.env_name in ["can", "lift", "square", "tool_hang", "transport"]:
            act = dataset.undo_transform_action(act)

        # --- Step env ---
        obs, reward, terminated, truncated, info = envs.step(act)
        ep_reward = [ep_reward[i] + reward[i] for i in range(config.task.num_envs)]
        t += config.task.act_steps

    success = ep_reward[0] > 0
    total_ep += 1

    if args.only_failures and success:
        print(f"  Ep {total_ep}: success (skipping)")
        continue

    status = "success" if success else "failure"
    video_path = f"{OUTDIR}/{args.label}_ep{total_ep}_{status}.mp4"
    if frames:
        imageio.mimsave(video_path, frames, fps=20)
        print(f"Ep {total_ep}: {status}, reward={ep_reward[0]:.1f}, frames={len(frames)}, saved to {video_path}")
    else:
        print(f"Ep {total_ep}: {status}, reward={ep_reward[0]:.1f}, no frames captured")
    saved += 1

print(f"\nDone! Saved {saved} episodes to {OUTDIR}/")
