"""Reproduce the recording-level (clustered) bootstrap intervals in Section IV-B.

Post hoc sensitivity analysis added for the camera-ready version in response to
review: cases from the same recording may be correlated, so the case-level
bootstrap is repeated with recordings as the resampling unit.

Inputs (released data):
  data/test_terminology_cases.csv            600 TEST cases in frozen row order
  data/test_terminology_recording_groups.csv recording group for each row
                                             (pseudonymous codes, 83 recordings)
  data/test_substitution_population.csv      population size per source

The frozen Double Metaphone signal (threshold 0.25) is applied unchanged; nothing
is retuned. Within each source, recordings are resampled with replacement and all
of their cases are kept. Design weights are recomputed per replicate as N_s
divided by the resampled case count in source s. 10,000 replicates, seed
20260824, 95% percentile intervals. Each value is checked against the paper.

Usage:  python reproduce/reproduce_recording_bootstrap.py
"""

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from m3av_signals import FROZEN, phonetic_similarity  # noqa: E402

SOURCES = ["CHI", "IPP", "MLS", "NIH", "Ubi"]
EXPECTED = {
    "unweighted F1": (0.209, 0.374),
    "unweighted accuracy": (0.673, 0.764),
    "weighted F1": (0.273, 0.454),
}
failures = []


def read(name):
    with open(ROOT / "data" / name, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def check(label, value, expected, tol=5e-4):
    ok = abs(value - expected) <= tol
    if not ok:
        failures.append(label)
    print(f"{'OK  ' if ok else 'FAIL'} {label}: {value:.4f} (paper {expected:.3f})")


cases = read("test_terminology_cases.csv")
groups = read("test_terminology_recording_groups.csv")
pop = {r["source"]: int(r["population_cases"]) for r in read("test_substitution_population.csv")}
assert len(cases) == len(groups) == 600
assert all(c["source"] == g["source"] for c, g in zip(cases, groups))

y = np.array([int(c["near_miss"]) for c in cases])
p = np.array([int(phonetic_similarity(c["reference"], c["hypothesis"]) >= FROZEN["terminology_threshold"])
              for c in cases])
src = np.array([c["source"] for c in cases])
rec = np.array([g["recording_group"] for g in groups])

counts = (int(((y == 1) & (p == 1)).sum()), int(((y == 0) & (p == 1)).sum()),
          int(((y == 1) & (p == 0)).sum()), int(((y == 0) & (p == 0)).sum()))
print(f"TEST TP/FP/FN/TN = {counts}; recordings = {len(set(rec))}")
if counts != (34, 91, 77, 398) or len(set(rec)) != 83:
    failures.append("frozen counts")

index = {s: {r: np.where((src == s) & (rec == r))[0] for r in sorted(set(rec[src == s]))} for s in SOURCES}
rng = np.random.default_rng(FROZEN["bootstrap_seed"])
res = {k: [] for k in EXPECTED}
for _ in range(FROZEN["bootstrap_reps"]):
    idx, wts = [], []
    for s in SOURCES:
        keys = list(index[s])
        ii = np.concatenate([index[s][keys[k]] for k in rng.integers(0, len(keys), len(keys))])
        idx.append(ii)
        wts.append(np.full(len(ii), pop[s] / len(ii)))
    ii, w = np.concatenate(idx), np.concatenate(wts)
    yy, pp = y[ii], p[ii]
    tp, fp, fn = (yy == 1) & (pp == 1), (yy == 0) & (pp == 1), (yy == 1) & (pp == 0)
    res["unweighted F1"].append(f1(tp.sum(), fp.sum(), fn.sum()))
    res["unweighted accuracy"].append(float((yy == pp).mean()))
    res["weighted F1"].append(f1(w[tp].sum(), w[fp].sum(), w[fn].sum()))

for name, (lo_exp, hi_exp) in EXPECTED.items():
    lo, hi = np.quantile(res[name], [0.025, 0.975])
    check(f"{name} recording-level CI lower", lo, lo_exp)
    check(f"{name} recording-level CI upper", hi, hi_exp)

print("\nALL REPRODUCED" if not failures else f"\n{len(failures)} FAILED: {failures}")
sys.exit(1 if failures else 0)
