"""Behavior registry. Each designated free rider runs the run's behavior; everyone else is honest."""

from ..data import NORMALIZATION

from .common import HONEST, Behavior, Context, Submission
from .lazy import Colluders, Intermittent, WeakDevice
from .noise import DisguisedConstant, EvenNoise, LastLayerNoise, NoChange, ProfileNoise
from .replay import Momentum, Replay, ZhuScaledDelta
from .synthetic import HeterogeneityMimicry, SyntheticTraining

# 12 behaviors from details.md plus the last-layer-only case.
BEHAVIORS = ("L1", "L2", "L3", "R1", "R2", "N1", "N3", "LL", "H1", "H2", "H3", "S1", "S2")
NOISE_DISTRIBUTIONS = ("gaussian", "uniform", "laplace", "student-t", "sign")


def pixel_bounds(dataset):
    """Per-channel range of normalized pixels: (0 - mean) / std to (1 - mean) / std."""
    mean, std = NORMALIZATION[dataset]
    return [-m / s for m, s in zip(mean, std)], [(1 - m) / s for m, s in zip(mean, std)]


def make_behavior(args, designated, shape):
    synthetic = lambda: SyntheticTraining(  # noqa: E731
        shape, steps=args.h1_steps, batch=args.h1_batch, sgd_steps=args.h1_sgd_steps,
        lr=args.h1_lr, tv=args.h1_tv, l2=args.h1_l2, magnitude=args.magnitude,
        bounds=pixel_bounds(args.dataset),
    )
    makers = {
        "L1": NoChange,
        "L2": DisguisedConstant,
        "L3": ZhuScaledDelta,
        "R1": lambda: Replay(args.replay_noise, args.magnitude),
        "R2": lambda: Momentum(args.r2_beta),
        "N1": lambda: EvenNoise(args.n1_distribution, args.magnitude),
        "N3": lambda: ProfileNoise(args.magnitude),
        "LL": lambda: LastLayerNoise(args.magnitude),
        "H1": synthetic,
        "H2": lambda: HeterogeneityMimicry(args.h2_classes, args.h2_recipe, synthetic(), args.magnitude),
        "H3": lambda: Intermittent(args.h3_p, args.replay_noise, args.magnitude),
        "S1": lambda: WeakDevice(args.s1_steps),
        "S2": lambda: Colluders(designated, args.s2_group, args.replay_noise),
    }
    return makers[args.behavior]()


def assign(args, designated, shape):
    """Map every client to its behavior object."""
    honest = Behavior()
    attack = None if args.behavior == HONEST else make_behavior(args, designated, shape)
    return {
        cid: attack if attack is not None and cid in designated else honest
        for cid in range(args.clients)
    }, (attack.describe() if attack else {"id": HONEST})


__all__ = ["BEHAVIORS", "HONEST", "NOISE_DISTRIBUTIONS", "Context", "Submission", "assign"]
