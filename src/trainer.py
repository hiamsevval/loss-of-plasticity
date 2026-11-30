
import time

import torch
import torch.nn as nn


def synchronize_device(device):
    """Wait for pending GPU operations to finish."""

    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train_online(
    model,
    dataset,
    optimizer,
    batch_size=1,
    verbose=True,
    task_callback=None,
    cbp=None,
):
    """Train continuously and record online task accuracy."""

    criterion = nn.CrossEntropyLoss()

    device = next(model.parameters()).device

    model.train()

    results = []

    total_samples = 0
    total_updates = 0

    synchronize_device(device)
    experiment_start = time.perf_counter()

    for task_id in range(len(dataset)):

        if cbp is not None:
            replacements_before = (
                cbp.total_replacements.copy()
            )

        synchronize_device(device)
        task_start = time.perf_counter()

        # Keep metric accumulation on the GPU.
        correct = torch.zeros(
            (),
            dtype=torch.long,
            device=device,
        )

        total_loss = torch.zeros(
            (),
            device=device,
        )

        task_samples = 0
        task_updates = 0

        for images, labels in dataset.iter_task(
            task_id,
            batch_size=batch_size,
        ):
            images = images.to(device)
            labels = labels.to(device)

            # 1. Clear previous gradients.
            optimizer.zero_grad(set_to_none=True)

            # 2. Forward propagation.
            if cbp is None:
                logits = model(images)
            else:
                logits, activations = model(
                    images,
                    return_activations=True,
                )

            # 3. Measure accuracy before updating weights.
            predictions = logits.detach().argmax(dim=1)

            correct += (predictions == labels).sum()

            # 4. Calculate classification loss.
            loss = criterion(logits, labels)

            # 5. Backward propagation.
            loss.backward()

            # 6. Update network parameters.
            optimizer.step()

            # Additional continual backpropagation update.
            if cbp is not None:
                cbp.step(activations)
            
            # 7. Accumulate statistics.
            current_batch_size = labels.size(0)

            total_loss += (
                loss.detach() * current_batch_size
            )

            task_samples += current_batch_size
            task_updates += 1

        synchronize_device(device)

        task_duration = time.perf_counter() - task_start

        accuracy = 100.0 * correct.item() / task_samples

        average_loss = total_loss.item() / task_samples

        updates_per_second = task_updates / task_duration

        total_samples += task_samples
        total_updates += task_updates

        result = {
            "task": task_id + 1,
            "accuracy": accuracy,
            "loss": average_loss,
            "samples": task_samples,
            "updates": task_updates,
            "cumulative_samples": total_samples,
            "cumulative_updates": total_updates,
            "duration_seconds": task_duration,
            "updates_per_second": updates_per_second,
        }

        if cbp is not None:
            for layer_index, total in enumerate(
                cbp.total_replacements
            ):
                result[
                    f"replacements_layer_{layer_index + 1}"
                ] = (
                    total
                    - replacements_before[layer_index]
                )

            result["total_replacements"] = sum(
                cbp.total_replacements
            )

        results.append(result)

        if task_callback is not None:
            task_callback(
            task_id,
            model,
            optimizer,
            results,
    )

        if verbose:
            print(
                f"Task {task_id + 1:03d}/{len(dataset):03d} | "
                f"Accuracy: {accuracy:6.2f}% | "
                f"Loss: {average_loss:.4f} | "
                f"Time: {task_duration:.2f}s | "
                f"Speed: {updates_per_second:.1f} updates/s"
            )

    synchronize_device(device)

    total_duration = (
        time.perf_counter() - experiment_start
    )

    summary = {
        "total_samples": total_samples,
        "total_updates": total_updates,
        "total_duration_seconds": total_duration,
        "average_updates_per_second": (
            total_updates / total_duration
        ),
    }

    return results, summary
