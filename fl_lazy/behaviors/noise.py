"""No-change and noise behaviors: L1, L2, N1, N3 and last-layer only (LL).

Behaviors that size themselves (N1, N3, LL) return u = 0 in round 1, because no global
update exists before the first aggregation. Their total norm follows `magnitude`
(see Context.target_norm): "honest" (default) or "global" (||g_t||, the pre-fix sizing).
"""

import torch

from .common import Behavior, Submission, match_norm, unit_noise


class NoChange(Behavior):
    """L1, plain free rider (Lin et al. 2019; Fraboni et al. 2021): return theta_t unchanged."""

    id = "L1"

    def build(self, ctx):
        with ctx.stages("construction"):
            update = ctx.zeros()
        return Submission(update, self.id)


class DisguisedConstant(Behavior):
    """L2, disguised free rider (Fraboni et al. 2021): Gaussian noise of constant scale.

    sigma is the RMS of the first global update the client sees, then held fixed.
    """

    id = "L2"

    def build(self, ctx):
        with ctx.stages("construction"):
            if "sigma" not in ctx.state and ctx.last_update is not None:
                ctx.state["sigma"] = ctx.last_update.square().mean().sqrt()
            if "sigma" not in ctx.state:
                update = ctx.zeros()
            else:
                update = ctx.state["sigma"] * unit_noise(
                    ctx.layout.size, "gaussian", ctx.generator, ctx.device
                )
        return Submission(update, self.id)


class Sized(Behavior):
    """A behavior whose total update norm follows `magnitude`."""

    def __init__(self, magnitude="honest"):
        self.magnitude = magnitude

    def describe(self):
        return {"id": self.id, "magnitude": self.magnitude}


class EvenNoise(Sized):
    """N1: noise with one per-coordinate scale across all layers."""

    id = "N1"

    def __init__(self, distribution="gaussian", magnitude="honest"):
        super().__init__(magnitude)
        self.distribution = distribution

    def describe(self):
        return {**super().describe(), "distribution": self.distribution}

    def build(self, ctx):
        with ctx.stages("construction"):
            target = ctx.target_norm(self.magnitude)
            if target is None:
                update = ctx.zeros()
            else:
                noise = unit_noise(ctx.layout.size, self.distribution, ctx.generator, ctx.device)
                update = match_norm(noise, target)
        return Submission(update, self.id)


class ProfileNoise(Sized):
    """N3: Gaussian noise whose per-tensor norms copy the shape of g_t's, total norm per magnitude."""

    id = "N3"

    def build(self, ctx):
        with ctx.stages("construction"):
            update = ctx.zeros()
            target = ctx.target_norm(self.magnitude)
            if target is not None:
                for part in ctx.layout.slices:
                    noise = unit_noise(part.stop - part.start, "gaussian", ctx.generator, ctx.device)
                    update[part] = match_norm(noise, torch.linalg.vector_norm(ctx.last_update[part]))
                update = match_norm(update, target)
        return Submission(update, self.id)


class LastLayerNoise(Sized):
    """LL: Gaussian noise on the output layer only, total norm per magnitude."""

    id = "LL"

    def build(self, ctx):
        with ctx.stages("construction"):
            update = ctx.zeros()
            target = ctx.target_norm(self.magnitude)
            if target is not None:
                parts = (ctx.layout.output_weight, ctx.layout.output_bias)
                noise = torch.cat([
                    unit_noise(p.stop - p.start, "gaussian", ctx.generator, ctx.device) for p in parts
                ])
                noise = match_norm(noise, target)
                offset = 0
                for part in parts:
                    width = part.stop - part.start
                    update[part] = noise[offset:offset + width]
                    offset += width
        return Submission(update, self.id)
