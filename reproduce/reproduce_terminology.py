"""Reproduce every terminology result in the paper from the released cases.

Runs the frozen Double Metaphone signal (threshold 0.25) on the 154 DEV cases
and the 600 TEST cases, then recomputes: confusion counts, per-source results,
population-weighted estimates, Wilson and stratified-bootstrap intervals, the
source-by-label chi-square test, and DEV-to-TEST differences. Each value is
checked against the number reported in the paper.

Usage:  python reproduce/reproduce_terminology.py
"""

import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from m3av_signals import FROZEN, phonetic_similarity, metric_bundle  # noqa: E402
from m3av_signals import wilson_interval, percentile_ci, difference_ci  # noqa: E402

SOURCES = ["CHI", "IPP", "MLS", "NIH", "Ubi"]
failures = []


def check(label, value, expected, tol=5e-5):
    ok = abs(value - expected) <= tol
    if not ok:
        failures.append(label)
    print(f"  {'OK  ' if ok else 'FAIL'} {label}: {value:.4f} (paper {expected})")


def check_exact(label, value, expected):
    ok = value == expected
    if not ok:
        failures.append(label)
    print(f"  {'OK  ' if ok else 'FAIL'} {label}: {value} (paper {expected})")


def load(name):
    with open(ROOT / "data" / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def confusion(y, p):
    y, p = np.asarray(y, int), np.asarray(p, int)
    return (int(((y == 1) & (p == 1)).sum()), int(((y == 0) & (p == 1)).sum()),
            int(((y == 1) & (p == 0)).sum()), int(((y == 0) & (p == 0)).sum()))


thr = FROZEN["terminology_threshold"]

# ---------------------------------------------------------------- DEV
dev = load("dev_terminology_cases.csv")
dy = [int(r["near_miss"]) for r in dev]
dp = [int(phonetic_similarity(r["reference"], r["hypothesis"]) >= thr) for r in dev]
dTP, dFP, dFN, dTN = confusion(dy, dp)
dm = metric_bundle(dTP, dFP, dFN, dTN)
print(f"DEV ({len(dev)} cases, all from CHI)")
check_exact("DEV TP/FP/FN/TN", (dTP, dFP, dFN, dTN), (18, 7, 21, 108))
check("DEV F1", dm["f1"], 0.5625)

# ---------------------------------------------------------------- TEST
test = load("test_terminology_cases.csv")      # frozen row order is required for the bootstrap
pop = {r["source"]: int(r["population_cases"]) for r in load("test_substitution_population.csv")}
src = np.array([r["source"] for r in test])
y = np.array([int(r["near_miss"]) for r in test])
score = np.array([phonetic_similarity(r["reference"], r["hypothesis"]) for r in test])
p = (score >= thr).astype(int)
w = np.array([pop[s] / FROZEN["sample_per_source"] for s in src])

TP, FP, FN, TN = confusion(y, p)
m = metric_bundle(TP, FP, FN, TN)
print(f"\nTEST unweighted ({len(test)} cases)")
check_exact("TEST TP/FP/FN/TN", (TP, FP, FN, TN), (34, 91, 77, 398))
check("precision", m["precision"], 0.2720)
check("recall", m["recall"], 0.3063)
check("F1", m["f1"], 0.2881)
check("accuracy", m["accuracy"], 0.7200)
check("specificity", m["specificity"], 0.8139)
check_exact("false negatives with score 0", int(((y == 1) & (p == 0) & (score == 0)).sum()), 77)

wtp = w[(y == 1) & (p == 1)].sum(); wfp = w[(y == 0) & (p == 1)].sum()
wfn = w[(y == 1) & (p == 0)].sum(); wtn = w[(y == 0) & (p == 0)].sum()
wm = metric_bundle(wtp, wfp, wfn, wtn)
print("\nTEST population-weighted")
check("weighted TP", wtp, 639.38, 0.01); check("weighted FP", wfp, 864.05, 0.01)
check("weighted FN", wfn, 1322.17, 0.01); check("weighted TN", wtn, 3776.40, 0.01)
check("precision", wm["precision"], 0.4253)
check("recall", wm["recall"], 0.3260)
check("F1", wm["f1"], 0.3691)
check("accuracy", wm["accuracy"], 0.6689)

print("\nTEST by source (Table III)")
paper_src = {"CHI": (6, 18, 23, 73), "IPP": (7, 17, 5, 91), "MLS": (1, 25, 7, 87),
             "NIH": (15, 14, 28, 63), "Ubi": (5, 17, 14, 84)}
f1s = []
for s in SOURCES:
    c = confusion(y[src == s], p[src == s])
    check_exact(f"{s} TP/FP/FN/TN", c, paper_src[s])
    f1s.append(metric_bundle(*c)["f1"])
check("unweighted mean of source F1", float(np.mean(f1s)), 0.2669)

print("\nWilson 95% intervals (Table II)")
for label, (k, n), (lo_e, hi_e) in [
        ("precision", (TP, TP + FP), (0.2017, 0.3559)),
        ("recall", (TP, TP + FN), (0.2282, 0.3973)),
        ("accuracy", (TP + TN, len(y)), (0.6828, 0.7544))]:
    lo, hi = wilson_interval(k, n)
    check(f"{label} lower", lo, lo_e); check(f"{label} upper", hi, hi_e)

print(f"\nStratified bootstrap ({FROZEN['bootstrap_reps']} replicates, seed {FROZEN['bootstrap_seed']})")
rng = np.random.default_rng(FROZEN["bootstrap_seed"])
idx = {s: np.where(src == s)[0] for s in SOURCES}
U, Wt = [], []
for _ in range(FROZEN["bootstrap_reps"]):
    ii = np.concatenate([idx[s][rng.integers(0, len(idx[s]), size=len(idx[s]))] for s in SOURCES])
    by, bp, bw = y[ii], p[ii], w[ii]
    U.append(metric_bundle(*confusion(by, bp))["f1"])
    wb = metric_bundle(bw[(by == 1) & (bp == 1)].sum(), bw[(by == 0) & (bp == 1)].sum(),
                       bw[(by == 1) & (bp == 0)].sum(), bw[(by == 0) & (bp == 0)].sum())
    Wt.append((wb["precision"], wb["recall"], wb["f1"], wb["accuracy"]))
Wt = np.array(Wt)
for label, vals, (lo_e, hi_e) in [
        ("unweighted F1", U, (0.2120, 0.3636)),
        ("weighted precision", Wt[:, 0], (0.2863, 0.5566)),
        ("weighted recall", Wt[:, 1], (0.2100, 0.4461)),
        ("weighted F1", Wt[:, 2], (0.2481, 0.4797)),
        ("weighted accuracy", Wt[:, 3], (0.6088, 0.7259))]:
    lo, hi = percentile_ci(vals)
    check(f"{label} lower", lo, lo_e); check(f"{label} upper", hi, hi_e)

print("\nSource heterogeneity (exploratory)")
table = np.array([[int(((src == s) & (y == g)).sum()) for g in (0, 1)] for s in SOURCES])
chi2, pval, dof, _ = chi2_contingency(table)
check("chi-square", chi2, 43.93, 0.005)
check_exact("df", int(dof), 4)
print(f"  p = {pval:.3g} (paper 6.64e-09)")
check("Cramer's V", math.sqrt(chi2 / table.sum()), 0.271, 0.0005)

print("\nDEV-to-TEST differences (TEST minus DEV)")
for label, (p1, n1), (p2, n2), (lo_e, hi_e) in [
        ("precision", (dm["precision"], dTP + dFP), (m["precision"], TP + FP), (-0.641, -0.255)),
        ("recall", (dm["recall"], dTP + dFN), (m["recall"], TP + FN), (-0.334, 0.023)),
        ("accuracy", (dm["accuracy"], len(dev)), (m["accuracy"], len(test)), (-0.169, -0.027))]:
    d, lo, hi = difference_ci(p1, n1, p2, n2)
    check(f"{label} CI lower", lo, lo_e, 5e-4); check(f"{label} CI upper", hi, hi_e, 5e-4)
check("F1 retention", m["f1"] / dm["f1"], 0.512, 5e-4)

print("\n" + ("ALL TERMINOLOGY RESULTS REPRODUCED" if not failures else f"{len(failures)} MISMATCHES: {failures}"))
sys.exit(1 if failures else 0)
