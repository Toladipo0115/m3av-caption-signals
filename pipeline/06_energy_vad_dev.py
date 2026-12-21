"""Step 6 (DEV only): energy-based VAD baseline, scored with the same 10-ms protocol.

Frame RMS over 30-ms frames with a 10-ms hop; speech where RMS exceeds the
recording's median RMS + 2.5 x MAD; segments separated by gaps of 0.30 s or less
are merged and segments shorter than 0.20 s are dropped.
Reported DEV means over 90 recordings: precision 0.991, recall 0.364, F1 0.513.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from m3av_signals import FROZEN, frame_confusion, metric_bundle  # noqa: E402
from m3av_signals.m3av_io import iter_annotations, word_intervals, load_wav_segment  # noqa: E402


def frame_rms(audio, sr, frame_ms, hop_ms):
    frame, hop = int(sr * frame_ms / 1000), int(sr * hop_ms / 1000)
    if len(audio) < frame:
        return np.array([]), np.array([])
    starts = np.arange(0, len(audio) - frame + 1, hop)
    rms = np.array([np.sqrt(np.mean(audio[s:s + frame].astype(np.float64) ** 2)) for s in starts])
    return starts / sr, rms


def energy_segments(audio, sr):
    fm = FROZEN["energy_frame_ms"]
    times, rms = frame_rms(audio, sr, fm, FROZEN["energy_hop_ms"])
    if len(rms) == 0:
        return []
    med = float(np.median(rms))
    mad = float(np.median(np.abs(rms - med)))
    active = rms > med + FROZEN["energy_threshold_multiplier"] * mad
    raw, start = [], None
    for i, a in enumerate(active):
        if a and start is None:
            start = float(times[i])
        elif not a and start is not None:
            raw.append((start, float(times[i] + fm / 1000))); start = None
    if start is not None:
        raw.append((start, float(times[-1] + fm / 1000)))
    merged = []
    for s, e in raw:
        if merged and s - merged[-1][1] <= FROZEN["energy_max_silence_gap_sec"]:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged if e - s >= FROZEN["energy_min_speech_sec"]]


ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--audio-dir", required=True)
ap.add_argument("--archive", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

man = pd.read_csv(args.manifest, dtype={"recording_id": str})
man = man[man["split"].str.upper() == "DEV"]
words = {rid: word_intervals(ann) for rid, ann in iter_annotations(args.archive, man["recording_id"])}

rows = []
for _, r in man.iterrows():
    rid, a0, a1 = r["recording_id"], float(r["analysis_start_sec"]), float(r["analysis_end_sec"])
    audio, sr = load_wav_segment(Path(args.audio_dir) / f"{rid}.wav", a0, a1)
    segs = [(s + a0, e + a0) for s, e in energy_segments(audio, sr)]
    tp, fp, fn, tn = frame_confusion(words[rid], segs, a0, a1, FROZEN["frame_sec"], FROZEN["word_pad_sec"])
    m = metric_bundle(tp, fp, fn, tn)
    rows.append({"recording_id": rid, "source": r["source"], "precision": m["precision"],
                 "recall": m["recall"], "f1": m["f1"], "accuracy": m["accuracy"]})

res = pd.DataFrame(rows)
res.to_csv(args.out, index=False)
print(res[["precision", "recall", "f1", "accuracy"]].mean().round(4).to_dict())
