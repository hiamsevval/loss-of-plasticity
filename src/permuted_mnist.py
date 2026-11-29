
from pathlib import Path
import hashlib

import torch
from torchvision.datasets import MNIST


class PermutedMNIST:

    #default constructor
    def __init__(
        self,
        data_dir="data",
        num_tasks=800,
        samples_per_task=60000,
        seed=42,
        device="cpu",
    ):
        self.num_tasks = num_tasks
        self.samples_per_task = samples_per_task
        self.seed = seed
        self.device = torch.device(device)

        # Load the original MNIST training dataset.
        dataset = MNIST(
            root=str(Path(data_dir)),
            train=True,
            download=True,
        )

        # Flatten images and normalize pixels to [0, 1].
        self.images = (
            dataset.data
            .reshape(-1, 784)
            .float()
            .div_(255.0)
            .to(self.device)
        )

        self.labels = dataset.targets.long().to(self.device)

        self.num_samples = len(self.labels)
        self.input_size = 784
        self.num_classes = 10

        # Validate the experiment configuration.
        if self.num_tasks < 1:
            raise ValueError("num_tasks must be positive.")

        if not 1 <= self.samples_per_task <= self.num_samples:
            raise ValueError(
                f"samples_per_task must be between "
                f"1 and {self.num_samples}."
            )

    def _validate_task_id(self, task_id):
        if not 0 <= task_id < self.num_tasks:
            raise ValueError(
                f"task_id must be between "
                f"0 and {self.num_tasks - 1}."
            )


    #Generating a permutation
    def get_permutation(self, task_id):
        """Generate a deterministic pixel permutation."""
        self._validate_task_id(task_id)

        generator = torch.Generator()
        generator.manual_seed(self.seed + 2 * task_id)

        permutation = torch.randperm(
            self.input_size,
            generator=generator,
        )

        return permutation.to(self.device)

    def get_sample_order(self, task_id):
        """Generate a deterministic order of training samples."""
        self._validate_task_id(task_id)

        generator = torch.Generator()
        generator.manual_seed(self.seed + 2 * task_id + 1)

        indices = torch.randperm(
            self.num_samples,
            generator=generator,
        )

        return indices[:self.samples_per_task].to(self.device)

    def get_task(self, task_id):
        """Return the permuted images and labels for one task."""
        permutation = self.get_permutation(task_id)
        indices = self.get_sample_order(task_id)

        images = self.images[
            indices[:, None],
            permutation[None, :],
        ]

        labels = self.labels[indices]

        return images, labels

    #Online sample generation
    def iter_task(self, task_id, batch_size=1):
        """Yield consecutive batches from one task."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")

        images, labels = self.get_task(task_id)

        for start in range(0, len(labels), batch_size):
            end = start + batch_size

            yield images[start:end], labels[start:end]

    def __len__(self):
        return self.num_tasks

    def _derive_seed(self, task_id, stream):
        """Derive a reproducible seed for a task and RNG stream."""

        key = f"{self.seed}:{task_id}:{stream}".encode("utf-8")

        digest = hashlib.sha256(key).digest()

        return int.from_bytes(
            digest[:8],
            byteorder="little",
        ) % (2**63)
    
