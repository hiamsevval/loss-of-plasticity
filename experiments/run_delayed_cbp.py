
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from src.model import MLP
from src.permuted_mnist import PermutedMNIST
from src.continual_backprop import ContinualBackprop
from src.trainer import train_online


class ContinuationDataset:
    """Expose only the tasks following the checkpoint."""

    def __init__(self, dataset, start_task, end_task):
        self.dataset = dataset
        self.start_task = start_task
        self.end_task = end_task

    def __len__(self):
        return self.end_task - self.start_task

    def iter_task(self, task_id, batch_size=1):
        yield from self.dataset.iter_task(
            self.start_task + task_id,
            batch_size=batch_size,
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Delayed CBP plasticity recovery experiment"
    )

    parser.add_argument(
        "--method",
        choices=["continued_bp", "delayed_cbp"],
        required=True,
    )

    parser.add_argument(
        "--seed",
        type=int,
        choices=[42, 43, 44],
        required=True,
    )

    parser.add_argument(
        "--additional-tasks",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if args.additional_tasks < 1:
        raise ValueError(
            "additional-tasks must be positive."
        )

    device = torch.device(args.device)

    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available.")

    # Locate the original BP checkpoint.
    source_dir = Path("results") / (
        "bp_tasks150_samples60000_width2000"
        "_layers3_lr0.003_batch1"
        f"_seed{args.seed}_cuda"
    )

    source_path = source_dir / "checkpoint.pt"

    checkpoint = torch.load(
        source_path,
        map_location="cpu",
        weights_only=True,
    )

    start_task = checkpoint["completed_tasks"]

    if start_task != 150:
        raise ValueError(
            "Expected a checkpoint after task 150."
        )

    source_config = checkpoint["config"]

    expected_config = {
        "algorithm": "backprop",
        "seed": args.seed,
        "hidden_size": 2000,
        "num_hidden_layers": 3,
        "learning_rate": 0.003,
        "batch_size": 1,
        "samples_per_task": 60000,
    }

    for key, value in expected_config.items():
        if source_config.get(key) != value:
            raise ValueError(
                f"Unexpected checkpoint configuration: {key}"
            )

    end_task = start_task + args.additional_tasks

    # Restore the original network.
    model = MLP(
        input_size=784,
        hidden_size=2000,
        num_hidden_layers=3,
        num_classes=10,
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.003,
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    # Restore saved random-number generator states.
    torch.set_rng_state(
        checkpoint["cpu_rng_state"]
    )

    if device.type == "cuda":
        if checkpoint["cuda_rng_state"] is not None:
            torch.cuda.set_rng_state_all(
                checkpoint["cuda_rng_state"]
            )

    # Activate CBP only in the intervention group.
    cbp = None

    if args.method == "delayed_cbp":
        cbp = ContinualBackprop(
            model=model,
            replacement_rate=1e-6,
            decay_rate=0.99,
            maturity_threshold=100,
            seed=args.seed,
        )

    # Preserve the original task numbering.
    full_dataset = PermutedMNIST(
        data_dir="data",
        num_tasks=end_task,
        samples_per_task=60000,
        seed=args.seed,
        device=device,
    )

    dataset = ContinuationDataset(
        full_dataset,
        start_task=start_task,
        end_task=end_task,
    )

    run_name = (
        f"{args.method}"
        f"_from{start_task}"
        f"_to{end_task}"
        f"_seed{args.seed}"
        f"_{device.type}"
    )

    output_dir = (
        Path("results") / "extension" / run_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    config = {
        **source_config,
        "algorithm": args.method,
        "source_checkpoint": str(source_path),
        "start_task": start_task,
        "end_task": end_task,
        "num_tasks": end_task,
        "additional_tasks": args.additional_tasks,
        "resolved_device": str(device),
        "torch_version": str(torch.__version__),
    }

    if cbp is not None:
        config.update({
            "replacement_rate": 1e-6,
            "decay_rate": 0.99,
            "maturity_threshold": 100,
        })

    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=4)

    def global_results(results):
        """Convert local task numbers to global numbers."""

        records = []

        for row in results:
            record = row.copy()

            record["task"] += start_task

            record["cumulative_samples"] += (
                start_task * 60000
            )

            record["cumulative_updates"] += (
                start_task * 60000
            )

            records.append(record)

        return records

    def save_progress(task_id, model, optimizer, results):

        records = global_results(results)

        pd.DataFrame(records).to_csv(
            output_dir / "task_results.csv",
            index=False,
        )

        state = {
            "completed_tasks": start_task + task_id + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "results": checkpoint["results"] + records,
            "config": config,
            "cpu_rng_state": torch.get_rng_state(),
            "cuda_rng_state": (
                torch.cuda.get_rng_state_all()
                if device.type == "cuda"
                else None
            ),
        }

        if cbp is not None:
            state["cbp_state_dict"] = cbp.state_dict()

        temporary_path = output_dir / "checkpoint.tmp"

        torch.save(state, temporary_path)

        temporary_path.replace(
            output_dir / "checkpoint.pt"
        )

        print(
            f"Global task completed: "
            f"{start_task + task_id + 1}/{end_task}"
        )

    print("=" * 60)
    print("Plasticity recovery experiment")
    print("Method:", args.method)
    print("Seed:", args.seed)
    print("Starting checkpoint:", source_path)
    print(f"Training tasks: {start_task + 1}-{end_task}")
    print("=" * 60)

    results, summary = train_online(
        model=model,
        dataset=dataset,
        optimizer=optimizer,
        batch_size=1,
        task_callback=save_progress,
        cbp=cbp,
    )

    df = pd.DataFrame(global_results(results))

    df.to_csv(
        output_dir / "task_results.csv",
        index=False,
    )

    summary["mean_task_accuracy"] = float(
        df["accuracy"].mean()
    )

    summary["start_task"] = start_task
    summary["end_task"] = end_task

    if cbp is not None:
        summary["total_replacements"] = sum(
            cbp.total_replacements
        )

        summary["total_replacements_per_layer"] = (
            cbp.total_replacements.copy()
        )

    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=4)

    print("\nExtension experiment completed.")
    print(
        "Mean online accuracy:",
        summary["mean_task_accuracy"],
    )
    print("Results saved to:", output_dir)


if __name__ == "__main__":
    main()
