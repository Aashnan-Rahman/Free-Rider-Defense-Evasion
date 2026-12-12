"""Headline no-data behaviors: H1 synthetic-data training and H2 heterogeneity mimicry."""

import numpy as np
import torch
from torch import nn

from ..data import CLASSES
from ..federation import set_vector, sgd_steps
from .common import Behavior, Submission, match_norm


def total_variation(images):
    return (images[..., 1:, :] - images[..., :-1, :]).abs().mean() + (
        images[..., :, 1:] - images[..., :, :-1]
    ).abs().mean()


class SyntheticTraining(Behavior):
    """H1: invert theta_t into a small labeled batch, then take a few SGD steps on it.

    DeepInversion-style objective: cross-entropy toward the chosen labels plus a
    total-variation smoothness prior and a small L2 prior. The study CNNs have no
    normalization layers, so the batch-norm statistics term does not apply.
    sgd_steps None (default) takes as many steps as an honest local epoch, since the
    local epoch length is part of the public training protocol.

    Training on its own inverted batch gives a small update (the model already fits
    those images): about 10x below an honest update in the diagnostic in DECISIONS.md.
    magnitude "honest" (default) rescales the trained update to the typical honest norm,
    keeping its direction; "global" leaves it at its natural size.

    `bounds` (per-channel low, high) is the valid range of normalized pixels, which
    follows from the public preprocessing. The images are clipped to it after every
    synthesis step, as in DeepInversion. Unclipped CIFAR-10 images drift far outside
    it and a full epoch of SGD on them diverges (NaN updates; DECISIONS.md).
    """

    id = "H1"

    def __init__(self, shape, steps=100, batch=64, sgd_steps=None, lr=0.1, tv=0.05, l2=1e-3,
                 magnitude="honest", bounds=None):
        self.bounds = bounds
        self.shape, self.steps, self.batch, self.sgd_steps = shape, steps, batch, sgd_steps
        self.magnitude = magnitude
        self.lr, self.tv, self.l2 = lr, tv, l2

    def describe(self):
        return {
            "id": self.id, "synthesis_steps": self.steps, "synthetic_batch": self.batch,
            "sgd_steps": self.sgd_steps or "honest epoch", "synthesis_lr": self.lr, "tv_weight": self.tv,
            "l2_weight": self.l2, "pixel_clipping": self.bounds is not None, "magnitude": "natural" if self.magnitude == "global" else self.magnitude,
            "bn_statistics": "not applicable (no normalization layers)",
        }

    def synthesize(self, ctx, classes):
        with ctx.stages("synthesis"):
            device = ctx.device
            labels = torch.as_tensor(classes, device=device)[
                torch.arange(self.batch, device=device) % len(classes)
            ]
            low = high = None
            if self.bounds is not None:
                low, high = (torch.as_tensor(b, device=device, dtype=torch.float32).view(1, -1, 1, 1)
                             for b in self.bounds)
            images = torch.randn((self.batch, *self.shape), generator=ctx.generator, device=device)
            if low is not None:
                images = torch.maximum(torch.minimum(images, high), low)
            images.requires_grad_()
            model = ctx.model
            set_vector(model, ctx.global_vector)
            model.eval()
            parameters = list(model.parameters())
            for parameter in parameters:
                parameter.requires_grad_(False)
            try:
                optimizer = torch.optim.Adam([images], lr=self.lr)
                for _ in range(self.steps):
                    optimizer.zero_grad(set_to_none=True)
                    loss = nn.functional.cross_entropy(model(images), labels)
                    loss = loss + self.tv * total_variation(images) + self.l2 * images.square().mean()
                    loss.backward()
                    optimizer.step()
                    if low is not None:
                        with torch.no_grad():
                            images.copy_(torch.maximum(torch.minimum(images, high), low))
            finally:
                for parameter in parameters:
                    parameter.requires_grad_(True)
        return images.detach(), labels

    def train_on(self, ctx, images, labels):
        with ctx.stages("training"):
            size = min(ctx.batch_size, len(labels))
            batches = [
                torch.randint(0, len(labels), (size,), generator=ctx.generator, device=ctx.device)
                for _ in range(self.sgd_steps or ctx.epoch_steps())
            ]
            update, steps = sgd_steps(ctx.model, ctx.global_vector, images, labels, batches, ctx.learning_rate)
        if self.magnitude == "honest" and ctx.honest_norm is not None:
            with ctx.stages("construction"):
                update = match_norm(update, ctx.honest_norm)
        return update, steps

    def build(self, ctx):
        images, labels = self.synthesize(ctx, list(range(CLASSES)))
        update, steps = self.train_on(ctx, images, labels)
        return Submission(update, self.id, steps)


class HeterogeneityMimicry(Behavior):
    """H2: look like a client whose data holds only a few classes.

    recipe "analytic" (default): an output-layer-only update shaped like the softmax
    gradient of a skewed client. The rows of the chosen classes move toward their own
    normalized weight rows and their biases rise; the other rows and biases move the
    opposite way so each column sums to zero. The total norm follows `magnitude`.
    recipe "synthetic": H1 restricted to the chosen classes.
    The classes are drawn once per client and kept for the whole run.
    """

    id = "H2"

    def __init__(self, classes=3, recipe="analytic", synthetic=None, magnitude="honest"):
        self.classes, self.recipe, self.synthetic, self.magnitude = classes, recipe, synthetic, magnitude

    def describe(self):
        extra = self.synthetic.describe() if self.recipe == "synthetic" else {}
        sized = {"magnitude": self.magnitude} if self.recipe == "analytic" else {}
        return {**extra, "id": self.id, "classes_mimicked": self.classes, "recipe": self.recipe, **sized}

    def chosen(self, ctx):
        if "classes" not in ctx.state:
            rng = np.random.default_rng([ctx.seed, ctx.client, 2])
            ctx.state["classes"] = sorted(rng.choice(CLASSES, self.classes, replace=False).tolist())
        return ctx.state["classes"]

    def build(self, ctx):
        classes = self.chosen(ctx)
        if self.recipe == "synthetic":
            images, labels = self.synthetic.synthesize(ctx, classes)
            update, steps = self.synthetic.train_on(ctx, images, labels)
            return Submission(update, self.id, steps)
        with ctx.stages("construction"):
            update = ctx.zeros()
            target = ctx.target_norm(self.magnitude)
            if target is not None:
                layout = ctx.layout
                rows, width = layout.output_shape
                weight = ctx.global_vector[layout.output_weight].view(rows, width)
                chosen = torch.zeros(rows, dtype=torch.bool, device=ctx.device)
                chosen[classes] = True
                others = rows - len(classes)
                prototypes = weight[chosen] / torch.linalg.vector_norm(
                    weight[chosen], dim=1, keepdim=True
                ).clamp_min(1e-12)
                direction_weight = torch.zeros_like(weight)
                direction_bias = torch.zeros(rows, device=ctx.device)
                direction_weight[chosen] = prototypes
                direction_bias[chosen] = 1.0
                if others:
                    direction_weight[~chosen] = -prototypes.sum(0) / others
                    direction_bias[~chosen] = -len(classes) / others
                update[layout.output_weight] = direction_weight.flatten()
                update[layout.output_bias] = direction_bias
                update = match_norm(update, target)
        return Submission(update, self.id)
