import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.permuted_mnist import PermutedMNIST

from .analyze_diagnostics import (
    analyze_model,
    find_checkpoint,
    load_checkpoint,
    resolve_device,
)


SEEDS = (42, 43, 44)

START_TASK = 150
END_TASK = 200
PROBE_TASK = 201
NUM_PROBE_SAMPLES = 2000

METHODS = (
    "bp_before",
    "continued_bp",
    "delayed_cbp",
)

LABELS = {
    "bp_before": "BP\n(Task 150)",
    "continued_bp": "Continued BP\n(Task 200)",
    "delayed_cbp": "Delayed CBP\n(Task 200)",
}

COLORS = {
    "bp_before": "#808080",
    "continued_bp": "#3268a8",
    "delayed_cbp": "#23865b",
}

METRICS = [
    "weight_magnitude",
    "dead_percentage",
    "effective_rank",
    "normalized_rank",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Delayed CBP plasticity recovery diagnostics"
    )

    parser.add_argument(
        "--results-dir",
        default="results",
    )

    parser.add_argument(
        "--output-dir",
        default="results/analysis/delayed_diagnostics",
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )

    return parser.parse_args()


def find_extension_checkpoint(results_dir, method, seed):

    pattern = (
        f"{method}_from150_to200_seed{seed}_*/checkpoint.pt"
    )

    matches = sorted(
        (results_dir / "extension").glob(pattern)
    )

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one checkpoint for "
            f"{method}, seed {seed}. "
            f"Found {len(matches)}: {matches}"
        )

    return matches[0]


def load_extension_checkpoint(path, method, seed):

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint["completed_tasks"] != END_TASK:
        raise ValueError(
            f"Incomplete checkpoint: {path}"
        )

    config = checkpoint["config"]

    expected = {
        "num_tasks": END_TASK,
        "samples_per_task": 60000,
        "hidden_size": 2000,
        "num_hidden_layers": 3,
        "batch_size": 1,
        "learning_rate": 0.003,
        "seed": seed,
        "algorithm": method,
        "start_task": START_TASK,
        "end_task": END_TASK,
    }

    if method == "delayed_cbp":
        expected.update({
            "replacement_rate": 1e-6,
            "decay_rate": 0.99,
            "maturity_threshold": 100,
        })

    for key, value in expected.items():

        if config.get(key) != value:
            raise ValueError(
                f"{path}: unexpected {key}. "
                f"Expected {value}, "
                f"found {config.get(key)}"
            )

    return checkpoint


def create_probe_images(seed, device):

    dataset = PermutedMNIST(
        num_tasks=PROBE_TASK,
        samples_per_task=NUM_PROBE_SAMPLES,
        seed=seed,
        device=device,
    )

    # Zero-based task indexing:
    # Task ID 200 corresponds to task 201.
    images, _ = dataset.get_task(PROBE_TASK - 1)

    return images


def plot_diagnostics(results, output_dir):

    metrics = [
        (
            "weight_magnitude",
            "Mean absolute weight",
            "weight_magnitude.png",
        ),
        (
            "dead_percentage",
            "Dead neurons (%)",
            "dead_neurons.png",
        ),
        (
            "normalized_rank",
            "Normalized effective rank (%)",
            "effective_rank.png",
        ),
    ]

    positions = np.arange(len(METHODS))

    for metric, ylabel, filename in metrics:

        means = []
        stds = []

        for method in METHODS:

            values = results.loc[
                results["algorithm"] == method,
                metric,
            ]

            means.append(values.mean())
            stds.append(values.std(ddof=1))

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.bar(
            positions,
            means,
            yerr=stds,
            capsize=6,
            color=[COLORS[m] for m in METHODS],
            alpha=0.75,
            width=0.55,
        )

        # Connect the three corresponding checkpoints
        # belonging to each random seed.

        for seed in SEEDS:

            paired = (
                results[results["seed"] == seed]
                .set_index("algorithm")
                .loc[list(METHODS), metric]
                .to_numpy()
            )

            ax.plot(
                positions,
                paired,
                marker="o",
                color="black",
                alpha=0.65,
                linewidth=0.8,
                markersize=5,
            )

        ax.set_xticks(positions)

        ax.set_xticklabels([
            LABELS[m] for m in METHODS
        ])

        ax.set_ylabel(ylabel)

        ax.set_title(
            "Network properties before and after CBP activation"
        )

        ax.set_ylim(bottom=0)

        ax.grid(axis="y", alpha=0.2)

        fig.tight_layout()

        fig.savefig(
            output_dir / filename,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)


def main():

    args = parse_args()

    device = resolve_device(args.device)

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"Device: {device}")
    print("Delayed CBP plasticity diagnostics")
    print("No training will be performed.")

    # --------------------------------------------------
    # 1. Locate all nine checkpoints.
    # --------------------------------------------------

    checkpoints = {}

    for seed in SEEDS:

        checkpoints[("bp_before", seed)] = (
            find_checkpoint(results_dir, "bp", seed)
        )

        for method in ("continued_bp", "delayed_cbp"):

            checkpoints[(method, seed)] = (
                find_extension_checkpoint(
                    results_dir,
                    method,
                    seed,
                )
            )

    # --------------------------------------------------
    # 2. Evaluate all checkpoints.
    # --------------------------------------------------

    records = []

    for seed in SEEDS:

        print(
            f"\nCreating task {PROBE_TASK} for seed {seed}"
        )

        images = create_probe_images(seed, device)

        for method in METHODS:

            print(
                f"Analyzing {method}, seed {seed}..."
            )

            path = checkpoints[(method, seed)]

            if method == "bp_before":

                checkpoint = load_checkpoint(
                    path,
                    seed,
                    "bp",
                )

                completed_tasks = START_TASK

            else:

                checkpoint = load_extension_checkpoint(
                    path,
                    method,
                    seed,
                )

                completed_tasks = END_TASK

            metrics = analyze_model(
                checkpoint,
                images,
                device,
            )

            record = {
                "algorithm": method,
                "seed": seed,
                "completed_tasks": completed_tasks,
                "probe_task": PROBE_TASK,
                "probe_samples": NUM_PROBE_SAMPLES,
                **metrics,
            }

            records.append(record)

            print(
                f"  Weight magnitude: "
                f"{metrics['weight_magnitude']:.6f}"
            )

            print(
                f"  Dead neurons: "
                f"{metrics['dead_percentage']:.3f}%"
            )

            print(
                f"  Normalized effective rank: "
                f"{metrics['normalized_rank']:.3f}%"
            )

            del checkpoint

    # --------------------------------------------------
    # 3. Save individual diagnostic results.
    # --------------------------------------------------

    results = pd.DataFrame(records)

    results.to_csv(
        output_dir / "diagnostic_results.csv",
        index=False,
    )

    # --------------------------------------------------
    # 4. Calculate means and standard deviations.
    # --------------------------------------------------

    summary = (
        results.groupby("algorithm")[METRICS]
        .agg(["mean", "std"])
        .reindex(METHODS)
    )

    summary.columns = [
        f"{metric}_{statistic}"
        for metric, statistic in summary.columns
    ]

    summary.to_csv(
        output_dir / "diagnostic_summary.csv"
    )

    # --------------------------------------------------
    # 5. Calculate paired diagnostic differences.
    # --------------------------------------------------

    paired = results.pivot(
        index="seed",
        columns="algorithm",
        values=METRICS,
    )

    differences = []

    comparisons = [
        ("continued_bp", "bp_before"),
        ("delayed_cbp", "bp_before"),
        ("delayed_cbp", "continued_bp"),
    ]

    for seed in SEEDS:

        for after, reference in comparisons:

            record = {
                "seed": seed,
                "comparison": f"{after}_minus_{reference}",
            }

            for metric in METRICS:

                record[metric] = (
                    paired.loc[seed, (metric, after)]
                    - paired.loc[seed, (metric, reference)]
                )

            differences.append(record)

    differences = pd.DataFrame(differences)

    differences.to_csv(
        output_dir / "paired_diagnostic_differences.csv",
        index=False,
    )

    paired_summary = (
        differences.groupby("comparison")[METRICS]
        .agg(["mean", "std"])
    )

    paired_summary.columns = [
        f"{metric}_{statistic}"
        for metric, statistic in paired_summary.columns
    ]

    paired_summary.to_csv(
        output_dir / "paired_diagnostic_summary.csv"
    )

    # --------------------------------------------------
    # 6. Generate visualizations.
    # --------------------------------------------------

    plot_diagnostics(results, output_dir)

    print("\nDiagnostic summary:")
    print(summary.round(6).to_string())

    print("\nPaired differences:")
    print(paired_summary.round(6).to_string())

    print(f"\nResults saved to: {output_dir}")
    print("All delayed CBP diagnostics completed.")


if __name__ == "__main__":
    main()