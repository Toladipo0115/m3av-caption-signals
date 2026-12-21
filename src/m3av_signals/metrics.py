import math

import numpy as np
from scipy.stats import norm


def _div(a, b):
    return float(a) / float(b) if b else 0.0


def metric_bundle(tp, fp, fn, tn):
    precision = _div(tp, tp + fp)
    recall = _div(tp, tp + fn)
    specificity = _div(tn, tn + fp)
    accuracy = _div(tp + tn, tp + fp + fn + tn)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "precision": precision, "recall": recall, "specificity": specificity,
        "f1": f1, "accuracy": accuracy,
        "balanced_accuracy": (recall + specificity) / 2.0,
        "mcc": (tp * tn - fp * fn) / denom if denom > 0 else 0.0,
        "prevalence": _div(tp + fn, tp + fp + fn + tn),
    }


def wilson_interval(successes, n, alpha=0.05):
    if n == 0:
        return (float("nan"), float("nan"))
    z = norm.ppf(1 - alpha / 2)
    p = successes / n
    denominator = 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denominator
    return (max(0.0, center - half), min(1.0, center + half))


def percentile_ci(values, alpha=0.05):
    return (float(np.quantile(values, alpha / 2)), float(np.quantile(values, 1 - alpha / 2)))


def difference_ci(p1, n1, p2, n2, alpha=0.05):
    """Independent-sample approximate CI for p2 - p1 (TEST minus DEV)."""
    z = norm.ppf(1 - alpha / 2)
    diff = p2 - p1
    se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    return diff, diff - z * se, diff + z * se
