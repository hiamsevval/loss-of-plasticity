
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch

from src.model import MLP
from src.permuted_mnist import PermutedMNIST
from src.trainer import train_online


def parse_args():
    parser = argparse.ArgumentParser(
        description="Online Permuted MNIST Backpropagation"
    )

    parser.add_argument(
        "--num-tasks", type=int, default=10
    )

    parser.add_argument(
        "--samples-per-task", type=int, default=5000
    )

    parser.add_argument(
        "--hidden-size", type=int, default=256
    )

    parser.add_argument(
        "--num-hidden-layers", type=int, default=3
    )

    parser.add_argument(
        "--learning-rate", type=float, default=0.003
    )

    parser.add_argument(
        "--batch-size", type=int, default=1
    )

    parser.add_argument(
        "--seed", type=int, default=42
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    # Set the random seed for model initialization.
    torch.manual_seed(args.seed)

    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    # Create a unique experiment directory.
    run_name = (
        f"bp_tasks{args.num_tasks}"
        f"_samples{args.samples_per_task}"
        f"_width{args.hidden_size}"
        f"_layers{args.num_hidden_layers}"
        f"_lr{args.learning_rate}"
        f"_batch{args.batch_size}"
        f"_seed{args.seed}"
        f"_{device.type}"
    )

    output_dir = Path("results") / run_name

    output_dir.mkdir(parents=True, exist_ok=False)

    # Save the experiment configuration.
    config = vars(args).copy()

    config["resolved_device"] = str(device)
    config["algorithm"] = "backprop"
    config["optimizer"] = "SGD"
    config["torch_version"] = str(torch.__version__)

    if device.type == "cuda":
        config["gpu_name"] = torch.cuda.get_device_name(device)

    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=4)

    print("=" * 60)
    print("Standard Backpropagation")
    print("=" * 60)

    for key, value in config.items():
        print(f"{key}: {value}")

    # Initialize the dataset.
    dataset = PermutedMNIST(
        data_dir="data",
        num_tasks=args.num_tasks,
        samples_per_task=args.samples_per_task,
        seed=args.seed,
        device=device,
    )

    # Initialize the neural network.
    model = MLP(
        input_size=784,
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        num_classes=10,
    ).to(device)

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\nTrainable parameters:", total_parameters)

    # Initialize standard SGD.
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.learning_rate,
    )



    def save_progress(task_id, model, optimizer, results):

        # Save the accuracy and loss history.
        pd.DataFrame(results).to_csv(
            output_dir / "task_results.csv",
            index=False,
        )

        # Collect the current training state.
        checkpoint = {
            "completed_tasks": task_id + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "results": results,
            "config": config,
            "cpu_rng_state": torch.get_rng_state(),
            "cuda_rng_state": (
                torch.cuda.get_rng_state_all()
                if device.type == "cuda"
                else None
            ),
        }

        # Save to a temporary file first.
        temporary_path = output_dir / "checkpoint.tmp"

        torch.save(checkpoint, temporary_path)

        # Replace the previous checkpoint.
        temporary_path.replace(
            output_dir / "checkpoint.pt"
        )



    # Run the continual learning experiment.
    print("\nStarting training...\n")

    results, summary = train_online(
        model=model,
        dataset=dataset,
        optimizer=optimizer,
        batch_size=args.batch_size,
        task_callback=save_progress,
    )

    # Save task-level results.
    df = pd.DataFrame(results)

    df.to_csv(
        output_dir / "task_results.csv",
        index=False,
    )

    # Save the runtime summary.
    summary["trainable_parameters"] = total_parameters
    summary["mean_task_accuracy"] = float(
        df["accuracy"].mean()
    )

    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=4)

    # Plot online accuracy across tasks.
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        df["task"],
        df["accuracy"],
        label="Standard Backpropagation",
        marker="o" if args.num_tasks <= 20 else None,
    )

    ax.set_xlabel("Task")
    ax.set_ylabel("Online accuracy (%)")
    ax.set_title("Online Permuted MNIST")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir / "accuracy.png",
        dpi=200,
    )

    plt.close(fig)

    # Print final summary.
    print("\n" + "=" * 60)
    print("Experiment completed")
    print("=" * 60)

    print(
        f"Mean task accuracy: "
        f"{summary['mean_task_accuracy']:.2f}%"
    )

    print(
        f"Total training time: "
        f"{summary['total_duration_seconds']:.2f} seconds"
    )

    print(
        f"Average training speed: "
        f"{summary['average_updates_per_second']:.2f} updates/s"
    )

    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
