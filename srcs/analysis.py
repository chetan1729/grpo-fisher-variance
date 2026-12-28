from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

STEPS = np.arange(0, 401, 25)
CORRECTNESS_LEVELS = (30, 60, 90)
KL_COEFFICIENTS = (0.025, 0.1, 0.4)
CHECKPOINT_COUNT = 16
ROLLOUT_COUNT = 64


def read_rollouts(results_dir, level, beta):
    """Read correctness as [checkpoint, rollout, recorded step]."""
    curves = np.empty((CHECKPOINT_COUNT, ROLLOUT_COUNT, len(STEPS)))
    for seed in range(CHECKPOINT_COUNT):
        for rollout in range(ROLLOUT_COUNT):
            path = results_dir / f"x{level}_seed{seed:02d}_beta{beta:g}_rollout{rollout:02d}.csv"
            df = pd.read_csv(path)
            np.testing.assert_array_equal(df["step"].to_numpy(), STEPS, err_msg=str(path))
            curves[seed, rollout] = df["correctness"].to_numpy()
    return 100 * curves


def plot_correctness(results_dir, level):
    fig, axes = plt.subplots(
        2, 3, figsize=(13.1, 6.3), sharex=True, sharey="row",
        gridspec_kw={"height_ratios": [2.4, 1]},
    )
    fig.subplots_adjust(left=0.08, right=0.98, top=0.81, bottom=0.23,
                        hspace=0.15, wspace=0.15)
    fig.text(0.08, 0.93, f"{level}% starting correctness", fontsize=24, weight="bold")
    fig.text(0.08, 0.88, "Random-reward GRPO · 16 fitted checkpoints × 64 rollouts per KL setting",
             fontsize=11, color="#455362")
    colors = plt.get_cmap("tab20").colors[:CHECKPOINT_COUNT]

    for column, beta in enumerate(KL_COEFFICIENTS):
        curves = read_rollouts(results_dir, level, beta)
        rollout_ax, sd_ax = axes[:, column]
        for seed, color in enumerate(colors):
            rollout_ax.plot(STEPS, curves[seed].T, color=color, linewidth=0.6, alpha=0.19)
        rollout_ax.set_title(f"KL = {beta:g}", weight="bold")
        rollout_ax.tick_params(axis="x", length=0)

        pooled = curves.reshape(CHECKPOINT_COUNT * ROLLOUT_COUNT, len(STEPS))
        pooled_sd = pooled.std(axis=0, ddof=1)
        within_sd = np.sqrt(curves.var(axis=1, ddof=1).mean(axis=0))
        sd_ax.plot(STEPS, pooled_sd, color="#173446", linewidth=2.1, label="Pooled SD")
        sd_ax.plot(STEPS, within_sd, "--", color="#c05a14", linewidth=1.6,
                   label="Within-checkpoint SD")

    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e0e7ed")
        ax.set_axisbelow(True)

    axes[0, 0].set_ylabel("Correctness (%)")
    axes[1, 0].set(ylabel="Correctness SD (pp)", ylim=(0, None),
                   xlim=(0, 400), xticks=[0, 100, 200, 300, 400])
    fig.supxlabel("GRPO update", y=0.14, fontsize=10)
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.53, 0.082),
               ncol=2, frameon=False)
    seed_handles = [Line2D([], [], color=color, lw=2, label=f"{seed:02d}")
                    for seed, color in enumerate(colors)]
    fig.legend(handles=seed_handles, loc="lower center", bbox_to_anchor=(0.53, 0.023),
               ncol=16, frameon=False, fontsize=8, handlelength=1, columnspacing=0.85,
               handletextpad=0.35, title="Fitted checkpoint seed")

    output_dir = Path(__file__).resolve().parents[1] / "results" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"grpo_rollouts_x{level}.png"
    fig.savefig(output, dpi=190)
    plt.close(fig)
    print(f"Saved {output}")


def main():
    results_dir = Path(__file__).resolve().parents[1] / "artifacts/correctness_post_grpo_training"
    for level in CORRECTNESS_LEVELS:
        plot_correctness(results_dir, level)


if __name__ == "__main__":
    main()
