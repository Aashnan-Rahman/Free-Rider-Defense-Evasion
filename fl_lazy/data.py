"""Dataset loading into GPU-resident tensors and standalone IID/Dirichlet partitioning."""

import numpy as np
import torch

NORMALIZATION = {
    "fashion-mnist": ((0.2860,), (0.3530,)),
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
}
SHAPES = {"fashion-mnist": (1, 28, 28), "cifar10": (3, 32, 32)}
CLASSES = 10


def load_raw(name, root):
    """Return uint8 NCHW train/test images and int64 labels on the CPU."""
    from torchvision import datasets

    dataset = {"fashion-mnist": datasets.FashionMNIST, "cifar10": datasets.CIFAR10}[name]
    tensors = []
    for train in (True, False):
        split = dataset(root, train=train, download=True)
        images = torch.as_tensor(np.asarray(split.data))
        images = images.unsqueeze(1) if images.ndim == 3 else images.permute(0, 3, 1, 2)
        tensors += [images.contiguous(), torch.as_tensor(np.asarray(split.targets), dtype=torch.long)]
    return tensors


def smoke_raw(name, clients, seed):
    """Deterministic generated data for smoke tests without a download."""
    rng = torch.Generator().manual_seed(seed)
    tensors = []
    for size in (max(100, 16 * clients), 40):
        tensors += [
            torch.randint(0, 256, (size, *SHAPES[name]), generator=rng, dtype=torch.uint8),
            torch.arange(size) % CLASSES,
        ]
    return tensors


def to_device(images, labels, name, device):
    """Normalize once and keep the whole split on the device."""
    mean, std = (torch.tensor(v, device=device).view(1, -1, 1, 1) for v in NORMALIZATION[name])
    images = (images.to(device).float() / 255 - mean) / std
    return images, labels.to(device)


def partition(labels, clients, split, alpha, seed):
    # Adapted from the generic partitioning routine in Mitigating-Free-Rider.
    rng = np.random.default_rng(seed)
    if split == "iid":
        return [part.tolist() for part in np.array_split(rng.permutation(len(labels)), clients)]

    for _ in range(1000):
        partitions = [[] for _ in range(clients)]
        for label in np.unique(labels):
            indices = rng.permutation(np.flatnonzero(labels == label))
            proportions = rng.dirichlet(np.full(clients, alpha))
            cuts = (proportions.cumsum()[:-1] * len(indices)).astype(int)
            for subset, part in zip(partitions, np.split(indices, cuts)):
                subset.extend(part.tolist())
        if all(partitions):
            return [rng.permutation(part).tolist() for part in partitions]
    raise ValueError("Could not produce nonempty client partitions with this dataset and skew.")
