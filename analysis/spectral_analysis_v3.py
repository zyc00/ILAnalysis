"""Spectral analysis v3: compare abs vs delta after MinMax normalization to [-1, 1].

Supports multiple tasks and env types (ph/mh).
"""

import h5py
import numpy as np
import matplotlib.pyplot as plt
from huggingface_hub import hf_hub_download

REPO_ID = "ChaoyiPan/mip-dataset"
OUTDIR = "analysis/results/spectral"
CTRL_FREQ = 20  # Hz

import os
os.makedirs(OUTDIR, exist_ok=True)


def get_dataset_path(filename):
    return hf_hub_download(repo_id=REPO_ID, filename=filename, repo_type="dataset")


def load_trajectories(hdf5_path):
    trajectories = []
    with h5py.File(hdf5_path, "r") as f:
        demos = f["data"]
        for key in sorted(demos.keys()):
            actions = demos[key]["actions"][:].astype(np.float32)
            trajectories.append(actions)
    return trajectories


def minmax_normalize(trajectories):
    all_actions = np.concatenate(trajectories, axis=0)
    a_min = all_actions.min(axis=0, keepdims=True)
    a_max = all_actions.max(axis=0, keepdims=True)
    normed = []
    for traj in trajectories:
        t_normed = (traj - a_min) / (a_max - a_min + 1e-8) * 2 - 1
        normed.append(t_normed)
    return normed, a_min.squeeze(), a_max.squeeze()


def compute_fft(trajectories):
    all_mag = []
    for traj in trajectories:
        T, D = traj.shape
        fft_vals = np.fft.rfft(traj, axis=0)
        magnitude = np.abs(fft_vals) / T
        all_mag.append(magnitude)
    min_len = min(m.shape[0] for m in all_mag)
    all_mag = np.array([m[:min_len] for m in all_mag])
    freqs = np.fft.rfftfreq(2 * (min_len - 1)) * CTRL_FREQ
    mean_mag = np.mean(all_mag, axis=0)
    std_mag = np.std(all_mag, axis=0)
    return freqs, mean_mag, std_mag, all_mag


def compute_per_traj_cumulative(all_mag):
    energy = (all_mag[:, 1:, :] ** 2).mean(axis=2)
    cum = np.cumsum(energy, axis=1)
    total = cum[:, -1:] + 1e-12
    cum_frac = cum / total
    return cum_frac.mean(axis=0), cum_frac.std(axis=0)


def analyze_task(task, env_type="ph"):
    print(f"\n{'='*60}")
    print(f"Spectral Analysis: {task} {env_type}")
    print(f"{'='*60}")

    abs_path = get_dataset_path(f"robomimic/{task}/{env_type}/low_dim_abs.hdf5")
    delta_path = get_dataset_path(f"robomimic/{task}/{env_type}/low_dim.hdf5")

    abs_trajs = load_trajectories(abs_path)
    delta_trajs = load_trajectories(delta_path)

    print(f"Abs: {len(abs_trajs)} trajs, dim={abs_trajs[0].shape[1]}")
    print(f"Delta: {len(delta_trajs)} trajs, dim={delta_trajs[0].shape[1]}")

    abs_normed, abs_min, abs_max = minmax_normalize(abs_trajs)
    delta_normed, delta_min, delta_max = minmax_normalize(delta_trajs)

    abs_freqs, abs_mean, abs_std, abs_all = compute_fft(abs_normed)
    delta_freqs, delta_mean, delta_std, delta_all = compute_fft(delta_normed)

    D = abs_mean.shape[1]
    is_dual = D == 14

    if is_dual:
        dim_labels = [f"r0_{s}" for s in ["x","y","z","rx","ry","rz","grip"]] + \
                     [f"r1_{s}" for s in ["x","y","z","rx","ry","rz","grip"]]
    else:
        dim_labels = ["x", "y", "z", "rx", "ry", "rz", "grip"]

    prefix = f"{task}_{env_type}"

    # --- Figure 1: Aggregated spectrum ---
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    abs_agg = abs_mean[1:].mean(axis=1)
    delta_agg = delta_mean[1:].mean(axis=1)

    ax.semilogy(abs_freqs[1:], abs_agg, label="Abs (EE absolute)", linewidth=2)
    ax.semilogy(delta_freqs[1:], delta_agg, label="Delta-Legacy (EE delta)", linewidth=2)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("FFT Magnitude (log)")
    ax.set_title(f"Action Spectrum after MinMax Norm — {task} {env_type}\n(both normalized to [-1,1], then FFT)")
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/{prefix}_normed_spectrum_comparison.png", dpi=150, bbox_inches="tight")
    print(f"Saved: {OUTDIR}/{prefix}_normed_spectrum_comparison.png")

    # --- Figure 2: Per-dimension ---
    n_dims = D
    ncols = 7
    nrows = 2 if is_dual else 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(24, 8) if is_dual else (18, 8))
    axes_flat = axes.flatten()

    for d in range(n_dims):
        ax = axes_flat[d]
        label = dim_labels[d] if d < len(dim_labels) else f"dim{d}"
        ax.semilogy(abs_freqs[1:], abs_mean[1:, d], label="Abs", linewidth=1.5)
        ax.semilogy(delta_freqs[1:], delta_mean[1:, d], label="Delta", linewidth=1.5)
        ax.fill_between(abs_freqs[1:],
                         abs_mean[1:, d] - abs_std[1:, d],
                         abs_mean[1:, d] + abs_std[1:, d], alpha=0.15)
        ax.fill_between(delta_freqs[1:],
                         delta_mean[1:, d] - delta_std[1:, d],
                         delta_mean[1:, d] + delta_std[1:, d], alpha=0.15)
        ax.set_title(label, fontsize=10)
        ax.grid(True, alpha=0.3)
        if d == 0:
            ax.legend(fontsize=7)
        if d >= ncols:
            ax.set_xlabel("Freq (Hz)")
        if d % ncols == 0:
            ax.set_ylabel("Magnitude")

    # Hide unused axes
    for d in range(n_dims, len(axes_flat)):
        axes_flat[d].axis("off")

    fig.suptitle(f"Normalized Spectrum per Action Dim — {task} {env_type}", fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/{prefix}_normed_spectrum_per_dim.png", dpi=150, bbox_inches="tight")
    print(f"Saved: {OUTDIR}/{prefix}_normed_spectrum_per_dim.png")

    # --- Figure 3: Cumulative energy with variance ---
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))

    abs_cum_mean, abs_cum_std = compute_per_traj_cumulative(abs_all)
    delta_cum_mean, delta_cum_std = compute_per_traj_cumulative(delta_all)

    ax.plot(abs_freqs[1:], abs_cum_mean, label="Abs", linewidth=2)
    ax.fill_between(abs_freqs[1:], abs_cum_mean - abs_cum_std, abs_cum_mean + abs_cum_std, alpha=0.2)
    ax.plot(delta_freqs[1:], delta_cum_mean, label="Delta-Legacy", linewidth=2)
    ax.fill_between(delta_freqs[1:], delta_cum_mean - delta_cum_std, delta_cum_mean + delta_cum_std, alpha=0.2)

    ax.axhline(0.95, color="red", linestyle="--", alpha=0.5, label="95% energy")

    abs_95 = abs_freqs[1:][np.searchsorted(abs_cum_mean, 0.95)]
    delta_95 = delta_freqs[1:][np.searchsorted(delta_cum_mean, 0.95)]
    ax.axvline(abs_95, color="C0", linestyle=":", alpha=0.7)
    ax.axvline(delta_95, color="C1", linestyle=":", alpha=0.7)
    ax.text(abs_95 + 0.15, 0.5, f"Abs 95%: {abs_95:.1f}Hz", color="C0", fontsize=11)
    ax.text(delta_95 + 0.15, 0.4, f"Delta 95%: {delta_95:.1f}Hz", color="C1", fontsize=11)

    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Cumulative Energy Fraction")
    ax.set_title(f"Cumulative Energy after MinMax Norm — {task} {env_type}\n(shaded = ±1 std across {len(abs_trajs)} trajectories)")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/{prefix}_normed_cumulative_energy.png", dpi=150, bbox_inches="tight")
    print(f"Saved: {OUTDIR}/{prefix}_normed_cumulative_energy.png")

    print(f"95% energy: Abs={abs_95:.1f}Hz, Delta={delta_95:.1f}Hz")


analyze_task("square", env_type="ph")
analyze_task("square", env_type="mh")
analyze_task("transport", env_type="ph")
analyze_task("transport", env_type="mh")

print("\nDone!")
