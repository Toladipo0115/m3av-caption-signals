"""Step 2: transcribe each recording with the frozen faster-whisper configuration.

Input:  manifest from step 1, a folder of <recording_id>.wav files (16 kHz mono)
Output: CSV with recording_id, source, asr_text

Frozen settings: small.en, CPU, int8, language en, beam size 5, vad_filter=False,
condition_on_previous_text=True. The whole WAV file is transcribed.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from faster_whisper import WhisperModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from m3av_signals import FROZEN  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--audio-dir", required=True)
ap.add_argument("--split", default="TEST", help="DEV or TEST")
ap.add_argument("--out", required=True)
args = ap.parse_args()

manifest = pd.read_csv(args.manifest, dtype={"recording_id": str})
manifest = manifest[manifest["split"].str.upper() == args.split.upper()]
model = WhisperModel(FROZEN["whisper_model"], device=FROZEN["device"], compute_type=FROZEN["compute_type"])

done = set()
out = Path(args.out)
if out.exists():
    done = set(pd.read_csv(out, dtype={"recording_id": str})["recording_id"])

for _, row in manifest.iterrows():
    rid = row["recording_id"]
    if rid in done:
        continue
    segments, _ = model.transcribe(
        str(Path(args.audio_dir) / f"{rid}.wav"),
        language=FROZEN["language"],
        beam_size=FROZEN["beam_size"],
        vad_filter=FROZEN["vad_filter"],
        condition_on_previous_text=FROZEN["condition_on_previous_text"],
    )
    text = " ".join(s.text.strip() for s in segments if s.text.strip()).strip()
    if not text:
        sys.exit(f"{rid}: empty transcript")
    pd.DataFrame([{"recording_id": rid, "source": row["source"], "asr_text": text}]).to_csv(
        out, mode="a", header=not out.exists(), index=False)
    print("transcribed", rid)
