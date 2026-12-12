"""Update-only rules: norm and cosine outliers, Multi-Krum and trimmed-mean indicators."""

import torch
from torch import nn

from .base import Detector, mad_flags


class NormOutlier(Detector):
    """D2: two-sided distance of the update L2 norm from the median norm, MAD threshold."""

    name = "norm"

    def describe(self):
        return {**super().describe(), "score": "|norm - median norm|", "threshold": "median/MAD, k = 3.5"}

    def __call__(self, updates, round_id):
        norms = torch.linalg.vector_norm(updates, dim=1)
        return mad_flags((norms - torch.quantile(norms, 0.5)).abs())


class CosineOutlier(Detector):
    """D3: cosine distance to the coordinate-wise median update, MAD threshold.

    When the median update is all zeros the cosine is undefined; any nonzero update
    then scores 1 and a zero update scores 0.
    """

    name = "cosine"

    def describe(self):
        return {**super().describe(), "score": "1 - cos(update, coordinate-wise median)",
                "threshold": "median/MAD, k = 3.5"}

    def __call__(self, updates, round_id):
        center = updates.median(dim=0).values
        if not torch.count_nonzero(center):
            distances = (torch.linalg.vector_norm(updates, dim=1) > 0).to(updates.dtype)
        else:
            distances = (1 - nn.functional.cosine_similarity(updates, center.unsqueeze(0), dim=1)).clamp_min(0)
        return mad_flags(distances)


class MultiKrum(Detector):
    """D5, Blanchard et al. 2017. Score: Krum score (sum of squared distances to the
    n - f - 2 nearest other updates). The n - f lowest scores are selected; a client
    that is not selected counts as flagged."""

    name = "multi-krum"
    kind = "aggregation-indicator"

    def __init__(self, assumed):
        self.assumed = assumed

    def describe(self):
        return {**super().describe(), "assumed_free_riders": self.assumed,
                "flag": "not among the n - f selected updates"}

    def __call__(self, updates, round_id):
        n = len(updates)
        f = min(self.assumed, n - 1)
        neighbours = max(1, min(n - f - 2, n - 1))
        distances = torch.cdist(updates.double(), updates.double()).square()
        distances.fill_diagonal_(float("inf"))
        scores = distances.topk(neighbours, dim=1, largest=False).values.sum(1).float()
        selected = n - f
        order = scores.argsort(stable=True)
        flags = torch.ones(n, dtype=torch.bool, device=updates.device)
        flags[order[:selected]] = False
        return scores, flags, scores[order[selected - 1]]


class TrimmedMeanShare(Detector):
    """D6, Yin et al. 2018. Score: share of a client's coordinates removed by a
    coordinate-wise trimmed mean that drops k = floor(beta * n) values at each end.
    A group of tied values shares the trimmed positions it covers equally, so identical
    updates score alike and each coordinate still sums to 2k trimmed. Flag: median/MAD rule."""

    name = "trimmed-mean"
    kind = "aggregation-indicator"

    def __init__(self, beta):
        self.beta = beta

    def describe(self):
        return {**super().describe(), "trim_fraction_per_side": self.beta,
                "score": "share of coordinates trimmed (ties share trimmed positions)",
                "threshold": "median/MAD, k = 3.5"}

    def __call__(self, updates, round_id):
        n = len(updates)
        k = int(self.beta * n)
        if k == 0:
            scores = torch.zeros(n, device=updates.device)
            return mad_flags(scores)
        columns = updates.T.contiguous()
        ordered = columns.sort(dim=1).values
        # A value tied with others occupies sorted positions [below, through).
        below = torch.searchsorted(ordered, columns, right=False)
        through = torch.searchsorted(ordered, columns, right=True)
        low = (through.clamp(max=k) - below).clamp(min=0)  # overlap with positions [0, k)
        high = (through - below.clamp(min=n - k)).clamp(min=0)  # overlap with [n - k, n)
        share = (low + high).float() / (through - below).float()
        return mad_flags(share.mean(0))
