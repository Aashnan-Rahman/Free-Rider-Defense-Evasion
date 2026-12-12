"""Flat-vector helpers, local SGD on GPU-resident data, FedAvg and evaluation."""

from collections import defaultdict
from contextlib import contextmanager
from time import perf_counter

import torch
from torch import nn
from torch.nn.utils import parameters_to_vector


class Layout:
    """Where each parameter tensor, and the output layer, sits in the flat vector."""

    def __init__(self, model):
        self.slices, self.names = [], []
        start = 0
        for name, parameter in model.named_parameters():
            self.slices.append(slice(start, start + parameter.numel()))
            self.names.append(name)
            start += parameter.numel()
        self.size = start
        output = [m for m in model.modules() if isinstance(m, nn.Linear)][-1]
        by_id = {id(p): s for p, s in zip(model.parameters(), self.slices)}
        self.output_weight = by_id[id(output.weight)]
        self.output_bias = by_id[id(output.bias)]
        self.output_shape = tuple(output.weight.shape)


def get_vector(model):
    return parameters_to_vector(model.parameters()).detach().clone()


def set_vector(model, vector):
    """Copy values into the parameters. (vector_to_parameters would make the
    parameters views of `vector`, so training would overwrite it in place.)"""
    with torch.no_grad():
        offset = 0
        for parameter in model.parameters():
            parameter.copy_(vector[offset:offset + parameter.numel()].view_as(parameter))
            offset += parameter.numel()


class Clock:
    """Monotonic clock that waits for queued GPU work before reading the time."""

    def __init__(self, device):
        self.cuda = device.type == "cuda"
        self.device = device

    def __call__(self):
        if self.cuda:
            torch.cuda.synchronize(self.device)
        return perf_counter()


class Stages:
    """Accumulates synchronized elapsed time per named stage."""

    def __init__(self, clock):
        self.clock = clock
        self.seconds = defaultdict(float)

    @contextmanager
    def __call__(self, name):
        start = self.clock()
        try:
            yield
        finally:
            self.seconds[name] += self.clock() - start


def epoch_batches(indices, batch_size, generator):
    order = indices[torch.randperm(len(indices), generator=generator, device=indices.device)]
    return list(order.split(batch_size))


def sgd_steps(model, start, images, labels, batches, learning_rate):
    """Run one SGD step per index batch from `start`; return the update and step count."""
    set_vector(model, start)
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    for batch in batches:
        optimizer.zero_grad(set_to_none=True)
        nn.functional.cross_entropy(model(images[batch]), labels[batch]).backward()
        optimizer.step()
    return get_vector(model) - start, len(batches)


@torch.no_grad()
def evaluate(model, images, labels, batch_size=1000):
    model.eval()
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    loss = torch.zeros((), device=images.device)
    for start in range(0, len(labels), batch_size):
        logits = model(images[start:start + batch_size])
        target = labels[start:start + batch_size]
        loss += nn.functional.cross_entropy(logits, target, reduction="sum")
        correct += (logits.argmax(1) == target).sum()
    return correct.item() / len(labels), loss.item() / len(labels)


def fedavg(updates, sample_weights):
    total = sample_weights.sum()
    if total <= 0:
        return torch.zeros_like(updates[0])
    return (sample_weights / total) @ updates
