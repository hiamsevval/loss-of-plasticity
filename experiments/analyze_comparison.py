
"""Compare the six main Permuted MNIST runs."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEEDS = (42, 43, 44)
TASKS = 150


def load_runs(root):
    frames = []

    for method in ("bp", "cbp"):
        for seed in SEEDS:
            prefix = (
                f"{method}_tasks150_samples60000"
                "_width2000_layers3_lr0.003_batch1"
            )

            if method == "cbp":
                prefix += "_rho1e-06_eta0.99_maturity100"

            path = (
                root / f"{prefix}_seed{seed}_cuda"
                / "task_results.csv"
            )

            df = pd.read_csv(path)

            if (
                df.task.tolist() != list(range(1, TASKS + 1))
                or df.isna().any().any()
                or not np.isfinite(
                    df[["accuracy", "loss", "duration_seconds"]]
                ).all().all()
                or not (df.samples == 60000).all()
                or not (df.updates == 60000).all()
            ):
                raise ValueError(
                    f"Unexpected or incomplete results: {path}"
                )

            frames.append(df.assign(method=method, seed=seed))

    return pd.concat(frames, ignore_index=True)


def analyze(data, output):
    output.mkdir(parents=True, exist_ok=True)

    rows = []

    for (method, seed), d in data.groupby(["method", "seed"]):
        early = d[d.task.between(11, 20)].accuracy.mean()
        late = d[d.task.between(141, 150)].accuracy.mean()

        rows.append(dict(
            method=method,
            seed=seed,
            mean_accuracy=d.accuracy.mean(),
            first10_accuracy=d[d.task <= 10].accuracy.mean(),
            tasks11_20_accuracy=early,
            last10_accuracy=late,
            change_pp=late - early,
            mean_loss=d.loss.mean(),
            first10_loss=d[d.task <= 10].loss.mean(),
            last10_loss=d[d.task > 140].loss.mean(),
            task_duration_seconds=d.duration_seconds.sum(),
        ))

    summary = pd.DataFrame(rows)
    summary.to_csv(output / "seed_summary.csv", index=False)

    paired = summary.pivot(
        index="seed",
        columns="method",
        values=[
            "mean_accuracy",
            "last10_accuracy",
            "change_pp",
        ],
    )

    differences = (
        paired.xs("cbp", axis=1, level=1)
        - paired.xs("bp", axis=1, level=1)
    )

    differences.to_csv(output / "paired_differences.csv")

    per_task = (
        data.groupby(["method", "task"])[["accuracy", "loss"]]
        .agg(["mean", "std", "sem"])
    )

    per_task.to_csv(output / "per_task_statistics.csv")

    # Average within each seed before aggregating across seeds.
    blocks = (
        data.assign(block_end=((data.task - 1) // 10 + 1) * 10)
        .groupby(["method", "seed", "block_end"])[
            ["accuracy", "loss"]
        ]
        .mean()
        .reset_index()
    )

    stats = (
        blocks.groupby(["method", "block_end"])[
            ["accuracy", "loss"]
        ]
        .agg(["mean", "std", "sem"])
    )

    stats.to_csv(output / "block_statistics.csv")

    for metric, ylabel in [
        ("accuracy", "Online accuracy (%)"),
        ("loss", "Cross-entropy loss"),
    ]:
        fig, ax = plt.subplots(
            figsize=(8, 4.6),
            layout="constrained",
        )

        for method, label in [
            ("bp", "Standard BP"),
            ("cbp", "Continual BP"),
        ]:
            d = stats.loc[method, metric]

            x = d.index.to_numpy()
            y = d["mean"].to_numpy()
            sd = d["std"].to_numpy()

            line, = ax.plot(
                x,
                y,
                marker="o",
                markersize=3,
                label=label,
            )

            ax.fill_between(
                x,
                y - sd,
                y + sd,
                alpha=0.18,
                color=line.get_color(),
            )

        ax.set(
            xlabel="Task (end of 10-task block)",
            ylabel=ylabel,
            title="Online Permuted MNIST — 150 tasks, 3 seeds",
        )

        ax.legend(frameon=False)
        ax.grid(alpha=0.2)

        fig.savefig(
            output / f"bp_vs_cbp_{metric}.png",
            dpi=300,
        )

        plt.close(fig)

    print(summary.to_string(index=False))
    print(f"Analysis saved to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("figures/comparison"),
    )

    args = parser.parse_args()

    analyze(load_runs(args.results_dir), args.output_dir)


if __name__ == "__main__":
    main()
