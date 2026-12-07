
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.permuted_mnist import PermutedMNIST


SEEDS = (42, 43, 44)
NUM_TASKS = 150
HIDDEN_SIZE = 2000
NUM_HIDDEN_LAYERS = 3
NUM_PROBE_SAMPLES = 2000


def parse_args():
    parser = argparse.ArgumentParser(
        description="Checkpoint-based plasticity diagnostics"
    )

    parser.add_argument(
        "--results-dir",
        default="results",
    )

    parser.add_argument(
        "--output-dir",
        default="figures/diagnostics",
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )

    return parser.parse_args()


def resolve_device(requested):
    if requested == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    return torch.device(requested)


def find_checkpoint(results_dir, algorithm, seed):
    prefix = (
        f"{algorithm}_tasks150_samples60000"
        f"_width2000_layers3_lr0.003_batch1"
    )

    if algorithm == "cbp":
        prefix += "_rho1e-06_eta0.99_maturity100"

    pattern = f"{prefix}_seed{seed}_*/checkpoint.pt"

    matches = sorted(results_dir.glob(pattern))

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one checkpoint for "
            f"{algorithm}, seed {seed}. "
            f"Found {len(matches)}: {matches}"
        )

    return matches[0]


def load_checkpoint(path, seed, algorithm):
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint["completed_tasks"] != NUM_TASKS:
        raise ValueError(
            f"Incomplete checkpoint: {path}"
        )

    config = checkpoint["config"]

    expected = {
        "num_tasks": NUM_TASKS,
        "samples_per_task": 60000,
        "hidden_size": HIDDEN_SIZE,
        "num_hidden_layers": NUM_HIDDEN_LAYERS,
        "batch_size": 1,
        "learning_rate": 0.003,
        "seed": seed,
        "algorithm": (
            "backprop" if algorithm == "bp"
            else "continual_backprop"
        ),
    }

    if algorithm == "cbp":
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


def extract_linear_layers(state_dict, device):
    layers = []

    for name, weight in state_dict.items():
        if not name.endswith(".weight"):
            continue

        if weight.ndim != 2:
            continue

        bias_name = name[:-len("weight")] + "bias"

        bias = state_dict.get(bias_name)

        layers.append((
            weight.to(device),
            bias.to(device) if bias is not None else None,
        ))

    expected_shapes = [
        (2000, 784),
        (2000, 2000),
        (2000, 2000),
        (10, 2000),
    ]

    actual_shapes = [
        tuple(weight.shape)
        for weight, _ in layers
    ]

    if actual_shapes != expected_shapes:
        raise ValueError(
            f"Unexpected architecture: {actual_shapes}"
        )

    return layers


def mean_weight_magnitude(layers):
    absolute_sum = 0.0
    num_weights = 0

    for weight, _ in layers:
        absolute_sum += (
            weight.abs().sum(dtype=torch.float64).item()
        )

        num_weights += weight.numel()

    return absolute_sum / num_weights


def dead_neuron_percentage(activations):
    dead_mask = (activations == 0).all(dim=0)

    return (
        dead_mask.float().mean().item() * 100
    )


def effective_rank(activations):
    # CPU SVD avoids CUDA-specific solver issues.
    matrix = activations.detach().cpu().double()

    singular_values = torch.linalg.svdvals(matrix)

    total = singular_values.sum()

    if total.item() == 0:
        return 0.0

    probabilities = singular_values / total

    probabilities = probabilities[
        probabilities > 0
    ]

    entropy = -(
        probabilities * probabilities.log()
    ).sum()

    return entropy.exp().item()


def create_probe_images(seed, device):
    dataset = PermutedMNIST(
        num_tasks=NUM_TASKS + 1,
        samples_per_task=NUM_PROBE_SAMPLES,
        seed=seed,
        device=device,
    )

    # Task IDs start from zero.
    # ID 150 corresponds to task 151.
    images, _ = dataset.get_task(NUM_TASKS)

    return images


@torch.inference_mode()
def analyze_model(checkpoint, images, device):
    layers = extract_linear_layers(
        checkpoint["model_state_dict"],
        device,
    )

    result = {
        "weight_magnitude": mean_weight_magnitude(
            layers
        )
    }

    dead_percentages = []
    effective_ranks = []
    normalized_ranks = []

    activations = images

    # Exclude the output layer from activation diagnostics.
    for index, (weight, bias) in enumerate(
        layers[:-1], start=1
    ):
        activations = F.relu(
            F.linear(activations, weight, bias)
        )

        dead_percentage = dead_neuron_percentage(
            activations
        )

        rank = effective_rank(activations)

        max_rank = min(activations.shape)

        normalized_rank = (
            100.0 * rank / max_rank
        )

        result[
            f"dead_percentage_layer_{index}"
        ] = dead_percentage

        result[
            f"effective_rank_layer_{index}"
        ] = rank

        result[
            f"normalized_rank_layer_{index}"
        ] = normalized_rank

        result[
            f"weight_magnitude_layer_{index}"
        ] = weight.abs().mean().item()

        dead_percentages.append(dead_percentage)
        effective_ranks.append(rank)
        normalized_ranks.append(normalized_rank)

    result["dead_percentage"] = float(
        np.mean(dead_percentages)
    )

    result["effective_rank"] = float(
        np.mean(effective_ranks)
    )

    result["normalized_rank"] = float(
        np.mean(normalized_ranks)
    )

    return result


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

    methods = ["BP", "CBP"]
    colors = ["#C44E52", "#4C72B0"]

    for metric, ylabel, filename in metrics:
        means = []
        stds = []

        for method in methods:
            values = results.loc[
                results["algorithm"] == method,
                metric,
            ]

            means.append(values.mean())
            stds.append(values.std(ddof=1))

        fig, ax = plt.subplots(figsize=(6, 5))

        ax.bar(
            methods,
            means,
            yerr=stds,
            capsize=6,
            color=colors,
            alpha=0.75,
            width=0.55,
        )

        # Connect paired seeds and display individual runs.
        for seed in SEEDS:
            paired = (
                results[results["seed"] == seed]
                .set_index("algorithm")
                .loc[methods, metric]
                .to_numpy()
            )

            ax.plot(
                [0, 1],
                paired,
                marker="o",
                color="black",
                alpha=0.65,
                linewidth=0.8,
                markersize=5,
            )

        ax.set_ylabel(ylabel)
        ax.set_title("After 150 continual learning tasks")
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
    print("Checkpoint-based plasticity diagnostics")
    print("No training will be performed.")

    # Check that every required checkpoint exists
    # before beginning the analysis.
    checkpoints = {}

    for seed in SEEDS:
        for algorithm in ("bp", "cbp"):
            checkpoints[(algorithm, seed)] = (
                find_checkpoint(
                    results_dir,
                    algorithm,
                    seed,
                )
            )

    records = []

    for seed in SEEDS:
        print(f"\nCreating task 151 for seed {seed}")

        images = create_probe_images(seed, device)

        for algorithm in ("bp", "cbp"):
            print(
                f"Analyzing {algorithm.upper()}, "
                f"seed {seed}..."
            )

            path = checkpoints[(algorithm, seed)]

            checkpoint = load_checkpoint(
                path, seed, algorithm
            )

            metrics = analyze_model(
                checkpoint,
                images,
                device,
            )

            record = {
                "algorithm": algorithm.upper(),
                "seed": seed,
                "completed_tasks": NUM_TASKS,
                "probe_task": NUM_TASKS + 1,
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

    results = pd.DataFrame(records)

    results.to_csv(
        output_dir / "diagnostic_results.csv",
        index=False,
    )

    metric_columns = [
        "weight_magnitude",
        "dead_percentage",
        "effective_rank",
        "normalized_rank",
    ]

    summary = (
        results.groupby("algorithm")[metric_columns]
        .agg(["mean", "std"])
    )

    summary.columns = [
        f"{metric}_{statistic}"
        for metric, statistic in summary.columns
    ]

    summary.to_csv(
        output_dir / "diagnostic_summary.csv"
    )

    paired = results.pivot(
        index="seed",
        columns="algorithm",
        values=metric_columns,
    )

    differences = pd.DataFrame({
        metric: (
            paired[(metric, "CBP")]
            - paired[(metric, "BP")]
        )
        for metric in metric_columns
    })

    differences.to_csv(
        output_dir / "paired_diagnostic_differences.csv"
    )

    plot_diagnostics(results, output_dir)

    print("\nSummary:")
    print(summary.round(6).to_string())

    print(f"\nResults saved to: {output_dir}")
    print("All diagnostic analyses completed.")


if __name__ == "__main__":
    main()
