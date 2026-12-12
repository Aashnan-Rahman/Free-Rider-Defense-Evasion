"""Common detector contract.

A detector receives the round's stacked client updates (n x d, on the device) and the
round number. It returns (score, flag, threshold): a per-client suspicion score where
higher is more suspicious, a boolean flag per client, and the scalar threshold. It
never sees ground-truth labels.
"""

import torch

MAD_K = 3.5
MAD_SCALE = 1.4826


def mad_flags(scores, k=MAD_K):
    """Flag scores above median + k * 1.4826 * MAD (one-sided)."""
    median = torch.quantile(scores, 0.5)
    mad = torch.quantile((scores - median).abs(), 0.5)
    threshold = median + k * MAD_SCALE * mad
    return scores, scores > threshold, threshold


class Detector:
    name = "detector"
    kind = "detector"  # or "aggregation-indicator" for rules that are aggregators, not detectors

    def describe(self):
        return {"name": self.name, "kind": self.kind}

    def __call__(self, updates, round_id):
        raise NotImplementedError
