"""Detection metrics. A positive is a client that free-rode in that round."""

import numpy as np

# Evasion rule proposed in details.md section 4; fix before the main grid.
EVASION_MAX_AUROC = 0.6
EVASION_MARGIN = 0.05


def auroc(scores, positives):
    """Rank-based AUROC with mid-ranks for ties; None for missing classes or nonfinite scores."""
    scores = np.asarray(scores, dtype=float)
    positives = np.asarray(positives, dtype=bool)
    p, n = int(positives.sum()), int((~positives).sum())
    if not p or not n or not np.isfinite(scores).all():
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    sorted_scores = scores[order]
    start = 0
    while start < len(scores):
        stop = start
        while stop + 1 < len(scores) and sorted_scores[stop + 1] == sorted_scores[start]:
            stop += 1
        ranks[order[start:stop + 1]] = (start + stop) / 2 + 1
        start = stop + 1
    return float((ranks[positives].sum() - p * (p + 1) / 2) / (p * n))


def confusion(flags, positives):
    tp = sum(f and t for f, t in zip(flags, positives))
    fp = sum(f and not t for f, t in zip(flags, positives))
    fn = sum(t and not f for f, t in zip(flags, positives))
    return tp, fp, len(flags) - tp - fp - fn, fn


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def classify(mean_auroc, tpr, fpr, errors=0):
    """Separate score separation from what the detector's own rule actually did.

    flagged: TPR > FPR + margin, so the threshold really singles out free riders.
    separable: mean AUROC > the evasion bound, so the scores rank free riders higher.
    inverted: mean AUROC < 1 - the bound, so free riders look *more* normal than honest
    clients. The detector's one-sided rule cannot flag them, so this still counts as
    evading it, but the signal exists in the opposite direction.
    Outcome: "flagged" (caught), "separable-unflagged" (ranked but not flagged),
    "inverted", "evaded", or "undefined" (missing rates or detector errors).
    """
    if errors or mean_auroc is None or tpr is None or fpr is None:
        return {"separable": None, "inverted": None, "flagged": None, "evaded": None, "outcome": "undefined"}
    separable = mean_auroc > EVASION_MAX_AUROC
    inverted = mean_auroc < 1 - EVASION_MAX_AUROC
    flagged = tpr > fpr + EVASION_MARGIN
    outcome = ("flagged" if flagged else "separable-unflagged" if separable
               else "inverted" if inverted else "evaded")
    return {"separable": separable, "inverted": inverted, "flagged": flagged,
            "evaded": not (separable or flagged), "outcome": outcome}


class DetectorTally:
    """Accumulates one detector's results across rounds."""

    def __init__(self, info):
        self.info = info
        self.tp = self.fp = self.tn = self.fn = 0
        self.aurocs, self.errors, self.seconds = [], [], 0.0
        self.first_flag = {}
        self.scored_clients = set()
        self.scored_rounds = 0

    def add(self, round_id, clients, flags, positives, score_auroc, seconds):
        tp, fp, tn, fn = confusion(flags, positives)
        self.tp, self.fp, self.tn, self.fn = self.tp + tp, self.fp + fp, self.tn + tn, self.fn + fn
        if score_auroc is not None:
            self.aurocs.append(score_auroc)
        self.seconds += seconds
        self.scored_rounds += 1
        for client, flag, positive in zip(clients, flags, positives):
            if positive:
                self.scored_clients.add(client)
            if flag and positive:
                self.first_flag.setdefault(client, round_id)

    def summary(self, designated):
        tpr, fpr = rate(self.tp, self.tp + self.fn), rate(self.fp, self.fp + self.tn)
        mean_auroc = float(np.mean(self.aurocs)) if self.aurocs else None
        first = [self.first_flag.get(c) for c in sorted(designated)]
        flagged = [r for r in first if r is not None]
        return {
            **self.info, "true_positive": self.tp, "false_positive": self.fp,
            "true_negative": self.tn, "false_negative": self.fn,
            "tpr": tpr, "fpr": fpr, "mean_auroc": mean_auroc, "auroc_rounds": len(self.aurocs),
            **classify(mean_auroc, tpr, fpr, len(self.errors)), "first_flag_by_designated_client": dict(zip(sorted(designated), first)),
            "median_first_flag_round": float(np.median(flagged)) if flagged else None,
            "designated_never_flagged": len(self.scored_clients.intersection(designated)) - len(flagged),
            "scored_rounds": self.scored_rounds,
            "scoring_seconds": self.seconds, "errors": self.errors,
        }
