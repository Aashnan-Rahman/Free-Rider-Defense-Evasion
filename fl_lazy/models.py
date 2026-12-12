"""CNNs, one default per dataset. No normalization layers (batch-norm statistics do not
average cleanly under non-IID FedAvg, and they would change what H1 can match)."""

from torch import nn

from .data import CLASSES, SHAPES


def small(channels):
    """About 10k parameters. Fashion-MNIST default (87% after 100 rounds)."""
    return nn.Sequential(
        nn.Conv2d(channels, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((4, 4)),
        nn.Flatten(), nn.Linear(32 * 4 * 4, CLASSES),
    )


def cnn_a(channels):
    """Four 3x3 conv layers (32-32-64-64) and a 128-unit dense layer, about 0.2M parameters."""
    return nn.Sequential(
        nn.Conv2d(channels, 32, 3, padding=1), nn.ReLU(),
        nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
        nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
        nn.Linear(64 * 4 * 4, 128), nn.ReLU(), nn.Linear(128, CLASSES),
    )


def cnn_b(channels):
    """Three 3x3 conv blocks (64-128-256), each followed by pooling, about 0.4M parameters.
    CIFAR-10 default: 75.2% after 100 rounds, non-IID alpha 0.5, lr 0.1."""
    return nn.Sequential(
        nn.Conv2d(channels, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(256 * 4 * 4, CLASSES),
    )


MODELS = {"small": small, "cnn-a": cnn_a, "cnn-b": cnn_b}
DEFAULT_MODEL = {"fashion-mnist": "small", "cifar10": "cnn-b"}


def model_for(dataset, name=None):
    return MODELS[name or DEFAULT_MODEL[dataset]](SHAPES[dataset][0])
