"""Lazy behaviors that hold data: H3 intermittent, S1 weak device, S2 colluding copiers."""

import torch

from .common import HONEST, Behavior, Submission, noisy_copy
from .replay import replay


class Intermittent(Behavior):
    """H3: train honestly with probability p each round, otherwise send R1 replay.

    magnitude "honest" (default) is self-calibrated: the replay is scaled to the norm of
    the client's own most recent honest update, which it knows because it has data. A
    client that has not trained yet trains honestly that round. "global" keeps ||g_t||.
    """

    id = "H3"

    def __init__(self, p=0.25, noise=0.1, magnitude="honest"):
        self.p, self.noise, self.magnitude = p, noise, magnitude

    def describe(self):
        return {"id": self.id, "honest_probability": self.p, "replay_noise_ratio": self.noise,
                "magnitude": self.magnitude + (" (own last honest update)" if self.magnitude == "honest" else "")}

    def build(self, ctx):
        own = ctx.state.get("own_norm")
        uncalibrated = self.magnitude == "honest" and own is None and ctx.last_update is not None
        if ctx.rng.random() < self.p or uncalibrated:
            update, steps = ctx.train()
            ctx.state["own_norm"] = torch.linalg.vector_norm(update)
            return Submission(update, HONEST, steps)
        with ctx.stages("construction"):
            target = own if self.magnitude == "honest" else "global"
            update = replay(ctx, self.noise, target)
        return Submission(update, self.id)


class WeakDevice(Behavior):
    """S1: real training for only tau SGD steps instead of a full local epoch."""

    id = "S1"

    def __init__(self, steps=2):
        self.steps = steps

    def describe(self):
        return {"id": self.id, "local_steps": self.steps}

    def build(self, ctx):
        update, steps = ctx.train(max_steps=self.steps)
        return Submission(update, self.id, steps)


class Colluders(Behavior):
    """S2: colluders in groups of k. One rotating member trains honestly each round;
    the others send its update plus Gaussian noise of `noise` times its norm.

    Groups are consecutive runs of the sorted designated clients, so the last group
    can be smaller than k. A group of one always trains honestly.
    """

    id = "S2"

    def __init__(self, designated, group=4, noise=0.1):
        members = sorted(designated)
        self.group, self.noise = group, noise
        self.groups = [members[i:i + group] for i in range(0, len(members), group)]
        self.group_of = {cid: index for index, team in enumerate(self.groups) for cid in team}

    def describe(self):
        return {"id": self.id, "group_size": self.group, "copy_noise_ratio": self.noise,
                "groups": self.groups}

    def leader(self, client, round_id):
        team = self.groups[self.group_of[client]]
        return team[(round_id - 1) % len(team)]

    def priority(self, client, round_id):
        return 0 if self.leader(client, round_id) == client else 2

    def build(self, ctx):
        key = ("S2", self.group_of[ctx.client])
        if self.leader(ctx.client, ctx.round) == ctx.client:
            update, steps = ctx.train()
            ctx.cache[key] = update
            return Submission(update, HONEST, steps)
        with ctx.stages("construction"):
            update = noisy_copy(ctx.cache[key], self.noise, ctx.generator)
        return Submission(update, self.id)
