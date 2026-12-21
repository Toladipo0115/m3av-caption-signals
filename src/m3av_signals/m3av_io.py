"""Readers for the official M3AV annotation archive (dataset_v1.0_noaudio.tar.gz)
and for 16 kHz mono 16-bit WAV audio."""

import json
import tarfile
import wave
from pathlib import PurePosixPath

import numpy as np

TIMESTAMP_SUFFIX = "/speech/final+timestamps.json"


def iter_annotations(archive_path, recording_ids):
    """Yield (recording_id, parsed final+timestamps.json) for the requested IDs."""
    wanted = set(recording_ids)
    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar:
            if not (member.isfile() and member.name.endswith(TIMESTAMP_SUFFIX)):
                continue
            parts = PurePosixPath(member.name).parts
            try:
                rid = parts[parts.index("dataset_v1.0_noaudio") + 1]
            except ValueError:
                continue
            if rid not in wanted:
                continue
            fobj = tar.extractfile(member)
            if fobj is not None:
                yield rid, json.load(fobj)


def word_intervals(annotation):
    """Reference speech intervals: start/end of every words_spoken entry."""
    out = []
    for seg in annotation:
        if not isinstance(seg, dict):
            continue
        for word in seg.get("words_spoken", []) or []:
            if not isinstance(word, dict):
                continue
            try:
                start, end = float(word["start"]), float(word["end"])
            except (KeyError, TypeError, ValueError):
                continue
            if end > start:
                out.append((start, end))
    return out


def analysis_window(annotation):
    """Evaluation window: first reference word start to last reference word end."""
    iv = word_intervals(annotation)
    return (min(s for s, _ in iv), max(e for _, e in iv)) if iv else (None, None)


def final_written_reference(annotation):
    """Reference text: nonempty final_written fields joined in segment order."""
    parts = []
    for seg in annotation:
        if isinstance(seg, dict):
            text = str(seg.get("final_written", "") or "").strip()
            if text:
                parts.append(text)
    return " ".join(parts)


def load_wav_segment(path, start_sec, end_sec):
    """Float32 samples in [-1, 1) for [start_sec, end_sec) of a 16 kHz mono 16-bit WAV."""
    with wave.open(str(path), "rb") as wf:
        sr, ch, width = wf.getframerate(), wf.getnchannels(), wf.getsampwidth()
        if (sr, ch, width) != (16000, 1, 2):
            raise ValueError(f"{path}: expected 16 kHz mono 16-bit, got {sr} Hz, {ch} ch, {8 * width}-bit")
        start, end = int(start_sec * sr), int(end_sec * sr)
        wf.setpos(start)
        raw = wf.readframes(max(0, end - start))
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0, sr
