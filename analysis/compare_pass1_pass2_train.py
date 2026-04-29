"""Compare pass1, pass2, and GT actions on training trajectories."""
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

    # Resolve obs_dim
    obs_sample = dataset.replay_buffer["obs"][0]
    from omegaconf import open_dict
    with open_dict(config):
        config.task.obs_dim = obs_sample.shape[-1]

    agent = TrainingAgent(config)
    agent.load(config.optimization.model_path, load_optimizer=False)
    agent.eval()

    normalizer = dataset.get_normalizer()
    device = config.optimization.device
    act_dim = config.task.act_dim
    horizon = config.task.horizon
    obs_steps = config.task.obs_steps
    act_start = obs_steps - 1

    # Get trajectory boundaries from replay buffer
    replay = dataset.replay_buffer
    episode_ends = replay.episode_ends  # cumulative end indices

    num_trajs = 5
    out_dir = Path("analysis/results/pass1_vs_pass2_train")
    out_dir.mkdir(parents=True, exist_ok=True)

    for traj_idx in range(num_trajs):
        start = 0 if traj_idx == 0 else episode_ends[traj_idx - 1]
        end = episode_ends[traj_idx]
        traj_len = end - start

        gt_actions_all = []
        pass1_actions_all = []
        pass2_actions_all = []

        # Slide window through trajectory
        for t in range(traj_len - horizon + 1):
            idx = start + t

            # Get obs window: (obs_steps, obs_dim)
            obs_indices = [max(idx - obs_steps + 1 + i, start) for i in range(obs_steps)]
            obs_window = np.stack([replay["obs"][i] for i in obs_indices], axis=0)  # (obs_steps, obs_dim)

            # Get GT action window: (horizon, act_dim)
            act_end = min(idx + horizon, end)
            gt_act = replay["action"][idx:act_end]  # (T, act_dim)
            if len(gt_act) < horizon:
                pad = np.repeat(gt_act[-1:], horizon - len(gt_act), axis=0)
                gt_act = np.concatenate([gt_act, pad], axis=0)

            # Normalize
            obs_normed = normalizer["obs"]["state"].normalize(obs_window[None].astype(np.float32))
            obs_tensor = torch.tensor(obs_normed, dtype=torch.float32, device=device)
            obs_dict = {"state": obs_tensor}

            act_0 = torch.zeros((1, horizon, act_dim), device=device)
            coarse, refined = sample_both_passes(config, agent.flow_map, agent.encoder, act_0, obs_dict)

            coarse_unnorm = normalizer["action"].unnormalize(coarse.cpu().numpy())[0]
            refined_unnorm = normalizer["action"].unnormalize(refined.cpu().numpy())[0]

            # Record the first predicted action (at act_start position)
            gt_actions_all.append(gt_act[act_start])
            pass1_actions_all.append(coarse_unnorm[act_start])
            pass2_actions_all.append(refined_unnorm[act_start])

        gt_arr = np.array(gt_actions_all)
        p1_arr = np.array(pass1_actions_all)
        p2_arr = np.array(pass2_actions_all)
        T = len(gt_arr)

        # Plot
        fig, axes = plt.subplots(act_dim, 1, figsize=(14, 2 * act_dim), sharex=True)
        if act_dim == 1:
            axes = [axes]

        for d in range(act_dim):
            axes[d].plot(range(T), gt_arr[:, d], label="GT", color="black", alpha=0.8, linewidth=1.2)
            axes[d].plot(range(T), p1_arr[:, d], label="pass1 (regression)", alpha=0.6, linewidth=1)
            axes[d].plot(range(T), p2_arr[:, d], label="pass2 (stage2)", alpha=0.6, linewidth=1)
            axes[d].set_ylabel(f"dim {d}")
            if d == 0:
                axes[d].legend(fontsize=8)

        axes[-1].set_xlabel("timestep")
        fig.suptitle(f"Train traj {traj_idx} (len={traj_len}): GT vs Pass1 vs Pass2")
        plt.tight_layout()
        plt.savefig(out_dir / f"traj_{traj_idx}.png", dpi=150)
        plt.close()
        print(f"Saved traj_{traj_idx}.png (len={traj_len}, windows={T})")

        # Per-dim MSE
        mse_p1 = np.mean((p1_arr - gt_arr) ** 2, axis=0)
        mse_p2 = np.mean((p2_arr - gt_arr) ** 2, axis=0)
        print(f"  MSE pass1: {mse_p1.mean():.6f}, pass2: {mse_p2.mean():.6f}")
        for d in range(act_dim):
            print(f"    dim {d}: pass1={mse_p1[d]:.6f}, pass2={mse_p2[d]:.6f}, ratio={mse_p2[d]/max(mse_p1[d], 1e-10):.3f}")


if __name__ == "__main__":
    main()
