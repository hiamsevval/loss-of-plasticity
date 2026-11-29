
import torch
import matplotlib.pyplot as plt

from src.permuted_mnist import PermutedMNIST


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = PermutedMNIST(
        num_tasks=10,
        samples_per_task=5000,
        seed=42,
        device=device,
    )

    print("Device:", device)
    print("Original images:", dataset.images.shape)
    print("Original labels:", dataset.labels.shape)
    print("Number of tasks:", len(dataset))

    # Test 1: Task dimensions.
    images, labels = dataset.get_task(0)

    assert images.shape == (5000, 784)
    assert labels.shape == (5000,)

    print("[PASS] Task dimensions")

    # Test 2: Pixel normalization.
    assert images.min().item() >= 0.0
    assert images.max().item() <= 1.0

    print("[PASS] Pixel normalization")

    # Test 3: Every pixel index occurs exactly once.
    permutation = dataset.get_permutation(0)

    expected = torch.arange(784, device=device)

    assert torch.equal(
        torch.sort(permutation).values,
        expected,
    )

    print("[PASS] Valid permutation")

    # Test 4: Different tasks use different permutations.
    permutation_1 = dataset.get_permutation(1)

    assert not torch.equal(permutation, permutation_1)

    print("[PASS] Different task permutations")

    # Test 5: Reproducibility.
    assert torch.equal(
        dataset.get_permutation(0),
        dataset.get_permutation(0),
    )

    assert torch.equal(
        dataset.get_sample_order(0),
        dataset.get_sample_order(0),
    )

    print("[PASS] Reproducibility")

    # Test 6: Pixel values and labels are preserved.
    indices = dataset.get_sample_order(0)

    original = dataset.images[indices[0]]
    permuted = images[0]

    assert torch.equal(
        torch.sort(original).values,
        torch.sort(permuted).values,
    )

    assert torch.equal(labels, dataset.labels[indices])

    print("[PASS] Pixel and label preservation")

    # Test 7: Online batch generation.
    batch_images, batch_labels = next(
        dataset.iter_task(0, batch_size=1)
    )

    assert batch_images.shape == (1, 784)
    assert batch_labels.shape == (1,)

    print("[PASS] Online batch generation")

    # Test 8: Verify the entire task is yielded.
    total_samples = sum(
        len(y) for _, y in dataset.iter_task(0)
    )

    assert total_samples == 5000

    print("[PASS] Complete task iteration")


    derived_seeds = set()

    for experiment_seed in (42, 43, 44):
        dataset.seed = experiment_seed

        for task_id in range(800):
            for stream in ("permutation", "sample_order"):
                derived_seed = dataset._derive_seed(
                    task_id, stream
                )

                assert derived_seed not in derived_seeds

                derived_seeds.add(derived_seed)

    dataset.seed = 42

    assert len(derived_seeds) == 4800

    print("[PASS] Independent experiment seed derivation")    

    print("\nAll tests passed!")

    # Visualize the same image under different permutations.
    image = dataset.images[0]
    label = dataset.labels[0].item()

    fig, axes = plt.subplots(1, 4, figsize=(12, 3))

    axes[0].imshow(
        image.reshape(28, 28).cpu(),
        cmap="gray",
    )
    axes[0].set_title(f"Original: {label}")
    axes[0].axis("off")

    for task_id in range(3):
        permutation = dataset.get_permutation(task_id)
        permuted = image[permutation]

        axes[task_id + 1].imshow(
            permuted.reshape(28, 28).cpu(),
            cmap="gray",
        )

        axes[task_id + 1].set_title(
            f"Task {task_id + 1}: {label}"
        )
        axes[task_id + 1].axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
