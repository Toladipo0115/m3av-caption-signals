"""Recompute the reported temporal summary values from the frozen TEST frame
counts (data/test_temporal_frame_counts_by_source.csv).

Rerunning Silero itself requires the M3AV audio; see pipeline/. This script
checks every number derived from the frozen counts: micro metrics, the
always-speech baseline, specificity, nonspeech F1, balanced accuracy, and the
per-source macro F1 range and mean.

Usage:  python reproduce/reproduce_temporal_summary.py
"""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from m3av_signals import metric_bundle  # noqa: E402

failures = []


def check(label, value, expected, tol=5e-4):
    ok = abs(value - expected) <= tol
    if not ok:
        failures.append(label)
    print(f"  {'OK  ' if ok else 'FAIL'} {label}: {value:.4f} (paper {expected})")


with open(ROOT / "data" / "test_temporal_frame_counts_by_source.csv", newline="") as f:
    rows = list(csv.DictReader(f))

TP = sum(int(r["TP_frames"]) for r in rows); FP = sum(int(r["FP_frames"]) for r in rows)
FN = sum(int(r["FN_frames"]) for r in rows); TN = sum(int(r["TN_frames"]) for r in rows)
N = TP + FP + FN + TN
m = metric_bundle(TP, FP, FN, TN)
print(f"TEST pooled frames: {N:,} across {sum(int(r['recordings']) for r in rows)} recordings")
check("micro precision", m["precision"], 0.947)
check("micro recall", m["recall"], 0.985)
check("micro F1", m["f1"], 0.9655, 5e-5)
check("micro accuracy", m["accuracy"], 0.940)
check("specificity", m["specificity"], 0.686)
check("balanced accuracy", m["balanced_accuracy"], 0.835)
ns = metric_bundle(TN, FN, FP, TP)          # nonspeech treated as the positive class
check("nonspeech F1", ns["f1"], 0.773)

share = (TP + FN) / N
always = metric_bundle(TP + FN, FP + TN, 0, 0)  # every frame labeled speech
print("\nAlways-speech baseline (post hoc, from frozen counts)")
check("speech share of pooled frames", share, 0.851)
check("always-speech F1", always["f1"], 0.919)
check("always-speech accuracy", always["accuracy"], 0.851)
check("Silero F1 gain over always-speech", m["f1"] - always["f1"], 0.046)
check("Silero accuracy gain over always-speech", m["accuracy"] - always["accuracy"], 0.089)

print("\nPer-source macro F1")
f1 = {r["source"]: float(r["macro_f1"]) for r in rows}
check("minimum", min(f1.values()), 0.963)
check("maximum", max(f1.values()), 0.976)
check("mean across sources", sum(f1.values()) / len(f1), 0.968)

print("\n" + ("ALL TEMPORAL SUMMARY VALUES REPRODUCED" if not failures else f"{len(failures)} MISMATCHES: {failures}"))
sys.exit(1 if failures else 0)
