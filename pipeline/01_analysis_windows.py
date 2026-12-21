"""Step 1: build the cohort manifest with each recording's evaluation window.

Input:  a cohort CSV with columns recording_id, split, source (DEV and TEST lists)
        the M3AV annotation archive dataset_v1.0_noaudio.tar.gz
Output: manifest CSV adding analysis_start_sec, analysis_end_sec, analysis_duration_sec

The window runs from the first reference word start to the last reference word end.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from m3av_signals.m3av_io import iter_annotations, analysis_window  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cohort", required=True)
ap.add_argument("--archive", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

cohort = pd.read_csv(args.cohort, dtype={"recording_id": str})
windows = {rid: analysis_window(ann) for rid, ann in iter_annotations(args.archive, cohort["recording_id"])}
missing = set(cohort["recording_id"]) - set(windows)
if missing:
    sys.exit(f"Annotations missing for {len(missing)} recordings: {sorted(missing)[:10]}")

cohort["analysis_start_sec"] = cohort["recording_id"].map(lambda r: windows[r][0])
cohort["analysis_end_sec"] = cohort["recording_id"].map(lambda r: windows[r][1])
cohort["analysis_duration_sec"] = cohort["analysis_end_sec"] - cohort["analysis_start_sec"]
cohort.to_csv(args.out, index=False)
print(cohort.groupby(["split", "source"]).agg(recordings=("recording_id", "count"),
                                               mean_min=("analysis_duration_sec", lambda s: s.mean() / 60)))
