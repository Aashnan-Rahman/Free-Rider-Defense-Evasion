"""Behaviors built from received global updates: L3, R1 and R2."""

import torch

from .common import Behavior, Submission, match_norm, noisy_copy


class ZhuScaledDelta(Behavior):
    """L3, Zhu et al. 2021 (NFFL workshop), equation (9): u = ||g_t|| / ||g_{t-1}|| * g_t.

    Ported from the in-house review2 attack. With one global update the client sends
    it unscaled; before any update it sends u = 0; a zero denominator gives u = 0.
    """

    id = "L3"

    def build(self, ctx):
        with ctx.stages("construction"):
            if not ctx.history:
                update = ctx.zeros()
            elif len(ctx.history) == 1:
                update = ctx.history[-1].clone()
            else:
                previous = torch.linalg.vector_norm(ctx.history[-2])
                current = ctx.history[-1]
                update = ctx.zeros() if previous == 0 else current * (
                    torch.linalg.vector_norm(current) / previous
                )
        return Submission(update, self.id)


def replay(ctx, noise, target):
    """g_t plus Gaussian noise of `noise` times its norm, then rescaled to `target`.

    target "global" keeps the noisy copy's own size (the pre-fix R1); None gives u = 0.
    """
    if target is None or ctx.last_update is None:
        return ctx.zeros()
    copy = noisy_copy(ctx.last_update, noise, ctx.generator)
    return copy if isinstance(target, str) else match_norm(copy, target)


class Replay(Behavior):
    """R1: g_t plus Gaussian noise of `noise` times ||g_t||, total norm per magnitude."""

    id = "R1"

    def __init__(self, noise=0.1, magnitude="honest"):
        self.noise, self.magnitude = noise, magnitude

    def describe(self):
        return {"id": self.id, "noise_ratio": self.noise, "magnitude": self.magnitude}

    def build(self, ctx):
        with ctx.stages("construction"):
            target = "global" if self.magnitude == "global" else ctx.target_norm(self.magnitude)
            update = replay(ctx, self.noise, target)
        return Submission(update, self.id)


class Momentum(Behavior):
    """R2: damped linear extrapolation of recent global updates, g_t + beta (g_t - g_{t-1})."""

    id = "R2"

    def __init__(self, beta=0.5):
        self.beta = beta

    def describe(self):
        return {"id": self.id, "beta": self.beta}

    def build(self, ctx):
        with ctx.stages("construction"):
            if not ctx.history:
                update = ctx.zeros()
            elif len(ctx.history) == 1:
                update = ctx.history[-1].clone()
            else:
                update = ctx.history[-1] + self.beta * (ctx.history[-1] - ctx.history[-2])
        return Submission(update, self.id)
