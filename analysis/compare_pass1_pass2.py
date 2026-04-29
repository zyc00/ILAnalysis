"""Compare pass1 (regression) and pass2 (stage2) action predictions."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("MUJOCO_GL", "egl")

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import hydra

from mip.agent import TrainingAgent
from mip.datasets.robomimic_dataset import make_dataset
from mip.envs.robomimic.robomimic_env import make_vec_env


def sample_both_passes(config, flow_map, encoder, act_0, obs):
    bs = act_0.shape[0]
    act_zeros = torch.zeros_like(act_0, device=act_0.device)
    t0 = torch.zeros(bs, device=act_0.device)
    t1 = torch.full((bs,), config.optimization.t_two_step, device=act_0.device)

    ref_encoder = flow_map.reference_encoder
    with torch.no_grad():
        ref_obs_emb = ref_encoder(obs, None)
        coarse = flow_map.get_reference_velocity(t0, act_zeros, ref_obs_emb)
        obs_emb = encoder(obs, None)
        refined = flow_map.get_velocity(t1, coarse, obs_emb)

    return coarse, refined


@hydra.main(version_base=None, config_path="../examples/configs/", config_name="main")
def main(config):
    if config.network.network_type == "chiunet":
        h = config.task.horizon
        new_h = 2 ** (int(np.log2(max(h - 1, 1))) + 1)
        if new_h != h:
            from omegaconf import open_dict
            with open_dict(config):
                config.task.horizon = new_h

    dataset = make_dataset(config.task)

    # Resolve obs_dim from data (same as train script line 530)
    obs_sample = dataset.replay_buffer["obs"][0]
    from omegaconf import open_dict
    with open_dict(config):
        config.task.obs_dim = obs_sample.shape[-1]

    envs = make_vec_env(config.task, seed=config.optimization.seed)
    agent = TrainingAgent(config)
    agent.load(config.optimization.model_path, load_optimizer=False)
    agent.eval()

    normalizer = dataset.get_normalizer()
    device = config.optimization.device
    act_dim = config.task.act_dim
    num_envs = config.task.num_envs
    num_episodes = 10

    all_episodes_pass1 = []
    all_episodes_pass2 = []

    for i in range(num_episodes // num_envs + 1):
        if len(all_episodes_pass1) >= num_episodes:
            break

        obs, _ = envs.reset()
        ep_pass1 = [[] for _ in range(num_envs)]
        ep_pass2 = [[] for _ in range(num_envs)]
        ep_reward = [0.0] * num_envs
        t = 0

        while t < config.task.max_episode_steps:
            obs_normed = normalizer["obs"]["state"].normalize(obs.astype(np.float32))
            obs_tensor = torch.tensor(obs_normed, dtype=torch.float32, device=device)
            obs_dict = {"state": obs_tensor}

            act_0 = torch.zeros((num_envs, config.task.horizon, act_dim), device=device)
            coarse, refined = sample_both_passes(config, agent.flow_map, agent.encoder, act_0, obs_dict)

            coarse_np = normalizer["action"].unnormalize(coarse.cpu().numpy())
            refined_np = normalizer["action"].unnormalize(refined.cpu().numpy())

            act_start = config.task.obs_steps - 1
            for env_i in range(num_envs):
                ep_pass1[env_i].append(coarse_np[env_i, act_start])
                ep_pass2[env_i].append(refined_np[env_i, act_start])

            act_chunk = refined_np[:, act_start:act_start + config.task.act_steps]
            if config.task.abs_action:
                act_chunk = dataset.undo_transform_action(act_chunk)
            obs, reward, terminated, truncated, info = envs.step(act_chunk)
            ep_reward = [ep_reward[j] + reward[j] for j in range(num_envs)]
            t += config.task.act_steps

        success = [1.0 if r > 0 else 0.0 for r in ep_reward]
        for env_i in range(num_envs):
            if len(all_episodes_pass1) < num_episodes:
                all_episodes_pass1.append(np.array(ep_pass1[env_i]))
                all_episodes_pass2.append(np.array(ep_pass2[env_i]))
        print(f"Batch {i}: rewards={[f'{r:.1f}' for r in ep_reward]}, success={success}")

    # Plot
    out_dir = Path("analysis/results/pass1_vs_pass2")
    out_dir.mkdir(parents=True, exist_ok=True)

    for ep_idx in range(min(len(all_episodes_pass1), 5)):
        p1 = all_episodes_pass1[ep_idx]
        p2 = all_episodes_pass2[ep_idx]
        T = len(p1)

        fig, axes = plt.subplots(act_dim, 1, figsize=(14, 2 * act_dim), sharex=True)
        if act_dim == 1:
            axes = [axes]

        for d in range(act_dim):
            axes[d].plot(range(T), p1[:, d], label="pass1 (regression)", alpha=0.7, linewidth=1)
            axes[d].plot(range(T), p2[:, d], label="pass2 (stage2)", alpha=0.7, linewidth=1)
            axes[d].set_ylabel(f"dim {d}")
            if d == 0:
                axes[d].legend(fontsize=8)

        axes[-1].set_xlabel("action chunk index")
        fig.suptitle(f"Episode {ep_idx}: Pass1 (regression) vs Pass2 (stage2)")
        plt.tight_layout()
        plt.savefig(out_dir / f"episode_{ep_idx}.png", dpi=150)
        plt.close()
        print(f"Saved episode_{ep_idx}.png")

    # Stats
    all_diffs = []
    for p1, p2 in zip(all_episodes_pass1, all_episodes_pass2):
        all_diffs.append(np.abs(p1 - p2))
    all_diffs = np.concatenate(all_diffs, axis=0)
    print(f"\nMean |pass2 - pass1| per dim:")
    for d in range(act_dim):
        print(f"  dim {d}: {all_diffs[:, d].mean():.4f}")
    print(f"  overall: {all_diffs.mean():.4f}")


if __name__ == "__main__":
    main()
