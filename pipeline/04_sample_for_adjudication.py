"""Step 4: draw the source-stratified adjudication sample (120 cases per source).

Simple random sampling without replacement within each source, using the frozen
per-source seeds (20260821 + 101, 202, 303, 404, 505). Design weight = N_s / 120.
The released data/test_terminology_cases.csv holds the 600 sampled cases with the
authors' joint human labels, with recording and case identifiers removed.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from m3av_signals import FROZEN  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--population", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

pop = pd.read_csv(args.population)
n = FROZEN["sample_per_source"]
parts = []
for source, offset in FROZEN["source_seed_offsets"].items():
    stratum = pop[pop["source"] == source]
    pick = stratum.sample(n=n, replace=False, random_state=FROZEN["sampling_seed"] + offset).copy()
    pick["design_weight"] = len(stratum) / n
    parts.append(pick)
sample = pd.concat(parts, ignore_index=True)
sample.to_csv(args.out, index=False)
print(sample.groupby("source").agg(cases=("reference", "size"), design_weight=("design_weight", "first")))
