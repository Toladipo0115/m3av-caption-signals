"""Step 5: run Silero VAD 6.2.1 on each recording's evaluation window and score it
against the reference word intervals at 10-ms resolution.

Frozen settings: threshold 0.5, min speech 250 ms, min silence 100 ms, speech pad
30 ms; reference word intervals widened by 50 ms per side; predicted segments not
widened. Writes per-recording frame counts and prints macro and micro summaries
(reported TEST: macro F1 0.9713, micro F1 0.9655).
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from silero_vad import load_silero_vad, get_speech_timestamps
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from m3av_signals import FROZEN, frame_confusion, metric_bundle  # noqa: E402
from m3av_signals.m3av_io import iter_annotations, word_intervals, load_wav_segment  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--audio-dir", required=True)
ap.add_argument("--archive", required=True)
ap.add_argument("--split", default="TEST")
ap.add_argument("--out", required=True)
args = ap.parse_args()

man = pd.read_csv(args.manifest, dtype={"recording_id": str})
man = man[man["split"].str.upper() == args.split.upper()]
words = {rid: word_intervals(ann) for rid, ann in iter_annotations(args.archive, man["recording_id"])}
model = load_silero_vad()

rows = []
for _, r in man.iterrows():
    rid, a0, a1 = r["recording_id"], float(r["analysis_start_sec"]), float(r["analysis_end_sec"])
    audio, sr = load_wav_segment(Path(args.audio_dir) / f"{rid}.wav", a0, a1)
    ts = get_speech_timestamps(
        torch.from_numpy(audio), model,
        threshold=FROZEN["silero_threshold"], sampling_rate=sr,
        min_speech_duration_ms=FROZEN["min_speech_ms"],
        min_silence_duration_ms=FROZEN["min_silence_ms"],
        speech_pad_ms=FROZEN["speech_pad_ms"], return_seconds=True)
    segments = [(float(t["start"]) + a0, float(t["end"]) + a0) for t in ts if float(t["end"]) > float(t["start"])]
    tp, fp, fn, tn = frame_confusion(words[rid], segments, a0, a1, FROZEN["frame_sec"], FROZEN["word_pad_sec"])
    m = metric_bundle(tp, fp, fn, tn)
    rows.append({"recording_id": rid, "source": r["source"], "TP_frames": tp, "FP_frames": fp,
                 "FN_frames": fn, "TN_frames": tn, "precision": m["precision"], "recall": m["recall"],
                 "f1": m["f1"], "accuracy": m["accuracy"]})
    print(rid, f"F1={m['f1']:.4f}")

res = pd.DataFrame(rows)
res.to_csv(args.out, index=False)
macro = res[["precision", "recall", "f1", "accuracy"]].mean()
micro = metric_bundle(*(res[c].sum() for c in ["TP_frames", "FP_frames", "FN_frames", "TN_frames"]))
print("macro", macro.round(4).to_dict())
print("micro", {k: round(micro[k], 4) for k in ["precision", "recall", "f1", "accuracy", "specificity"]})
