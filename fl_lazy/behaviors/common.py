"""Shared behavior interface, honest training and noise helpers."""

from dataclasses import dataclass, field

import numpy as np
import torch

from ..federation import epoch_batches, sgd_steps

HONEST = "honest"


@dataclass
class Submission:
    update: torch.Tensor
    actual: str  # behavior actually performed this round; HONEST when the client did the real work
    steps: int = 0


@dataclass
class Context:
    """Everything a client may use to build its round-t submission."""

    round: int
    client: int
    seed: int
    global_vector: torch.Tensor  # theta_t, the received global model
    history: list  # recent global updates g = theta_t - theta_{t-1}, oldest first
    model: torch.nn.Module
    layout: object
    images: torch.Tensor
    labels: torch.Tensor
    indices: torch.Tensor  # this client's sample indices, on the device
    batch_size: int
    learning_rate: float
    generator: torch.Generator  # device generator seeded by (seed, round, client)
    stages: object
    state: dict  # persists across rounds for this client
    cache: dict  # shared by all clients within one round
    honest_norm: object = None  # median norm of last round's honest updates; None in round 1
    rng: np.random.Generator = field(init=False)

    def __post_init__(self):
        self.rng = np.random.default_rng([self.seed, self.round, self.client])

    @property
    def device(self):
        return self.global_vector.device

    @property
    def last_update(self):
        return self.history[-1] if self.history else None

    def target_norm(self, magnitude):
        """Norm a constructed update should have, or None before any global update.

        "global": ||g_t||, the norm of the averaged global update. Averaging cancels the
        client-specific parts, so this is several times smaller than any single honest
        update (3-6x by round 40 in the diagnostic in DECISIONS.md).
        "honest": the median norm of the previous round's honest updates, an informed
        attacker that knows the typical honest update size.
        """
        if self.last_update is None:
            return None
        if magnitude == "global":
            return torch.linalg.vector_norm(self.last_update)
        if magnitude == "honest":
            return self.honest_norm
        raise ValueError(f"Unknown magnitude {magnitude!r}")

    def epoch_steps(self):
        """SGD steps in one honest local epoch for this client."""
        return -(-len(self.indices) // self.batch_size)

    def zeros(self):
        return torch.zeros_like(self.global_vector)

    def train(self, max_steps=None):
        """Honest local SGD on the client's own data for one epoch, or at most max_steps steps."""
        with self.stages("training"):
            batches = epoch_batches(self.indices, self.batch_size, self.generator)
            if max_steps is not None:
                batches = batches[:max_steps]
            return sgd_steps(
                self.model, self.global_vector, self.images, self.labels, batches, self.learning_rate
            )


class Behavior:
    id = HONEST

    def priority(self, client, round_id):
        """Lower values build first within a round (colluding leaders go before copiers)."""
        return 1

    def build(self, ctx):
        update, steps = ctx.train()
        return Submission(update, HONEST, steps)

    def describe(self):
        return {"id": self.id}


def unit_noise(size, distribution, generator, device):
    if distribution == "gaussian":
        return torch.randn(size, generator=generator, device=device)
    if distribution == "uniform":
        return torch.rand(size, generator=generator, device=device) * 2 - 1
    if distribution == "laplace":
        draw = lambda: torch.empty(size, device=device).exponential_(generator=generator)  # noqa: E731
        return draw() - draw()
    if distribution == "student-t":
        chi_square = torch.randn((3, size), generator=generator, device=device).square().sum(0)
        return torch.randn(size, generator=generator, device=device) / (chi_square / 3).sqrt()
    if distribution == "sign":
        return torch.randn(size, generator=generator, device=device).sign()
    raise ValueError(f"Unknown noise distribution {distribution!r}")


def match_norm(vector, target):
    norm = torch.linalg.vector_norm(vector)
    if norm == 0:
        return torch.zeros_like(vector)
    return vector * (target / norm)


def noisy_copy(vector, ratio, generator):
    """vector plus Gaussian noise whose norm is `ratio` times the vector's norm."""
    noise = unit_noise(vector.numel(), "gaussian", generator, vector.device)
    return vector + match_norm(noise, ratio * torch.linalg.vector_norm(vector))
