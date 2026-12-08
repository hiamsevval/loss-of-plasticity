import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


METHODS = {
    "continued_bp": "Continued BP",
    "delayed_cbp": "Delayed CBP",
}

COLORS = {
    "continued_bp": "#3268a8",
    "delayed_cbp": "#23865b",
}

SEEDS = (42, 43, 44)

START = 151
END = 200


def load_runs(root):
    runs = []

    for seed in SEEDS:
        configs = []

        for method in METHODS:
            folder = root / f"{method}_from150_to200_seed{seed}_cuda"

            config = json.loads(
                (folder / "config.json").read_text()
            )

            configs.append(config)

            df = pd.read_csv(folder / "task_results.csv")

            # Verify that all expected tasks are present.
            if df["task"].tolist() != list(range(START, END + 1)):
                raise ValueError(
                    f"Incomplete or misordered tasks: {folder}"
                )

            # Verify the number of samples and updates.
            if not (df["samples"] == 60000).all():
                raise ValueError(f"Unexpected sample count: {folder}")

            if not (df["updates"] == 60000).all():
                raise ValueError(f"Unexpected update count: {folder}")

            if config["seed"] != seed or config["algorithm"] != method:
                raise ValueError(f"Wrong configuration: {folder}")

            if not df[["accuracy", "loss"]].notna().all().all():
                raise ValueError(f"Missing metrics: {folder}")

            df["seed"] = seed
            df["method"] = method

            runs.append(df)

        # Verify that the two methods have matching configurations.
        for key in (
            "source_checkpoint",
            "hidden_size",
            "num_hidden_layers",
            "learning_rate",
            "batch_size",
            "optimizer",
            "samples_per_task",
        ):
            if configs[0][key] != configs[1][key]:
                raise ValueError(
                    f"Unmatched configuration for seed {seed}: {key}"
                )

    return pd.concat(runs, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(
        description="Analyze delayed CBP recovery experiments."
    )

    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results/extension"),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/analysis/delayed_cbp"),
    )

    args = parser.parse_args()

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    data = load_runs(args.results_dir)

    data.to_csv(out / "all_runs.csv", index=False)

    # ---------------------------------------------------------
    # 1. Calculate statistics for each seed.
    # ---------------------------------------------------------

    seed_summary = data.groupby(["method", "seed"]).agg(
        mean_accuracy=("accuracy", "mean"),
        mean_loss=("loss", "mean"),
        duration_seconds=("duration_seconds", "sum"),
    ).reset_index()

    last10 = (
        data[data.task >= 191]
        .groupby(["method", "seed"])
        .accuracy.mean()
    )

    seed_summary["last10_accuracy"] = [
        last10.loc[method, seed]
        for method, seed in zip(
            seed_summary.method,
            seed_summary.seed,
        )
    ]

    seed_summary.to_csv(
        out / "seed_summary.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # 2. Calculate overall mean and standard deviation.
    # ---------------------------------------------------------

    overall = seed_summary.groupby("method")[
        ["mean_accuracy", "mean_loss", "last10_accuracy"]
    ].agg(["mean", "std"])

    overall.to_csv(out / "overall_summary.csv")

    # ---------------------------------------------------------
    # 3. Calculate per-task statistics across seeds.
    # ---------------------------------------------------------

    task = data.groupby(["method", "task"])[
        ["accuracy", "loss"]
    ].agg(["mean", "std"])

    task.columns = ["_".join(c) for c in task.columns]
    task = task.reset_index()

    task.to_csv(
        out / "per_task_statistics.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # 4. Calculate statistics in blocks of 10 tasks.
    # ---------------------------------------------------------

    data["block_start"] = (
        START + 10 * ((data.task - START) // 10)
    )

    block_seed = data.groupby(
        ["method", "seed", "block_start"]
    )[["accuracy", "loss"]].mean()

    blocks = block_seed.groupby(
        ["method", "block_start"]
    ).agg(["mean", "std"])

    blocks.columns = ["_".join(c) for c in blocks.columns]

    blocks.reset_index().to_csv(
        out / "block_statistics.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # 5. Calculate paired differences.
    # ---------------------------------------------------------

    paired = data.pivot(
        index=["seed", "task"],
        columns="method",
        values=["accuracy", "loss"],
    )

    delta = pd.DataFrame({
        "accuracy_difference_pp": (
            paired["accuracy"]["delayed_cbp"]
            - paired["accuracy"]["continued_bp"]
        ),
        "loss_difference": (
            paired["loss"]["delayed_cbp"]
            - paired["loss"]["continued_bp"]
        ),
    }).reset_index()

    delta.to_csv(
        out / "paired_differences.csv",
        index=False,
    )

    per_seed = delta.groupby("seed")[
        ["accuracy_difference_pp", "loss_difference"]
    ].mean()

    per_seed.to_csv(out / "paired_seed_summary.csv")

    # Print the main experimental results.

    print("\nOverall statistics:")
    print(overall.to_string())

    print("\nPaired differences by seed:")
    print(per_seed.to_string())

    print(
        "\nMean paired accuracy improvement (pp):",
        per_seed.accuracy_difference_pp.mean(),
    )

    print(
        "Sample SD across seeds:",
        per_seed.accuracy_difference_pp.std(),
    )

    print(
        "Positive task pairs:",
        (delta.accuracy_difference_pp > 0).sum(),
        "/",
        len(delta),
    )

    # ---------------------------------------------------------
    # 6. Generate accuracy and loss plots.
    # ---------------------------------------------------------

    for metric, label in [
        ("accuracy", "Online accuracy (%)"),
        ("loss", "Online cross-entropy loss"),
    ]:

        fig, ax = plt.subplots(figsize=(9, 4.8))

        for method, name in METHODS.items():

            t = task[task.method == method]

            x = t.task.to_numpy()
            mean = t[f"{metric}_mean"].to_numpy()
            sd = t[f"{metric}_std"].to_numpy()

            ax.plot(
                x,
                mean,
                label=name,
                color=COLORS[method],
                linewidth=1.8,
            )

            ax.fill_between(
                x,
                mean - sd,
                mean + sd,
                color=COLORS[method],
                alpha=0.16,
            )

        ax.set(
            xlabel="Task",
            ylabel=label,
            title="Delayed CBP activation after task 150",
        )

        ax.grid(alpha=0.2)
        ax.legend()

        fig.tight_layout()

        fig.savefig(
            out / f"delayed_cbp_{metric}.png",
            dpi=300,
        )

        plt.close(fig)

    # ---------------------------------------------------------
    # 7. Generate paired accuracy improvement plot.
    # ---------------------------------------------------------

    fig, ax = plt.subplots(figsize=(8, 4.5))

    for seed, group in delta.groupby("seed"):

        ax.plot(
            group.task,
            group.accuracy_difference_pp,
            alpha=0.35,
            label=f"Seed {seed}",
        )

    avg = delta.groupby("task").accuracy_difference_pp.mean()

    ax.plot(
        avg.index,
        avg.values,
        color="black",
        linewidth=2,
        label="Mean",
    )

    ax.axhline(
        0,
        color="gray",
        linestyle="--",
    )

    ax.set(
        xlabel="Task",
        ylabel="Accuracy difference (percentage points)",
        title="Paired improvement: delayed CBP minus continued BP",
    )

    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        out / "paired_accuracy_difference.png",
        dpi=300,
    )

    plt.close(fig)

    # ---------------------------------------------------------
    # 8. Record CBP neuron replacement counts.
    # ---------------------------------------------------------

    cbp = data[data.method == "delayed_cbp"]

    if "total_replacements" in cbp:

        replacement = cbp[
            ["seed", "task", "total_replacements"]
        ]

        replacement.to_csv(
            out / "replacement_counts.csv",
            index=False,
        )

        print("\nFinal cumulative replacement events:")

        print(
            replacement[
                replacement.task == END
            ].to_string(index=False)
        )

    print(f"\nResults saved to {out}")


if __name__ == "__main__":
    main()