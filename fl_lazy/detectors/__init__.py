"""Detector registry and the detectors this update-only protocol cannot support."""

from .rules import CosineOutlier, MultiKrum, NormOutlier, TrimmedMeanShare
from .std_dagmm import StdDagmmDetector

DETECTORS = ("std-dagmm", "norm", "cosine", "multi-krum", "trimmed-mean")

UNSUPPORTED = {
    "wef-defense": "Needs client-reported weight-evolving frequency from local training; "
                   "the runs exchange model updates only.",
    "s2-wef": "Same client-reported weight-evolution input as WEF-Defense.",
    "frida": "Optional in the design; not implemented.",
}


def build_detectors(names, assumed_free_riders, trim_fraction, dagmm_steps, seed, dagmm_fit="persistent"):
    makers = {
        "std-dagmm": lambda: StdDagmmDetector(dagmm_steps, seed, dagmm_fit),
        "norm": NormOutlier,
        "cosine": CosineOutlier,
        "multi-krum": lambda: MultiKrum(assumed_free_riders),
        "trimmed-mean": lambda: TrimmedMeanShare(trim_fraction),
    }
    return [makers[name]() for name in names]


__all__ = ["DETECTORS", "UNSUPPORTED", "build_detectors"]
