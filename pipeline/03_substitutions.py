"""Step 3: align each transcript with the official reference and keep substitutions.

Input:  manifest (step 1), transcripts (step 2), M3AV annotation archive
Output: substitution population CSV (recording_id, source, reference, hypothesis)

Reference = official final_written text; both sides use the frozen normalization;
alignment uses jiwer.process_words; only chunks of type "substitute" are kept.
Reported TEST population: 6,602 cases (CHI 1,112; IPP 238; MLS 438; NIH 4,388; Ubi 426).
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from jiwer import process_words

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from m3av_signals import normalize_text  # noqa: E402
from m3av_signals.m3av_io import iter_annotations, final_written_reference  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--transcripts", required=True)
ap.add_argument("--archive", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

tx = pd.read_csv(args.transcripts, dtype={"recording_id": str})
refs = {rid: final_written_reference(ann) for rid, ann in iter_annotations(args.archive, tx["recording_id"])}

rows = []
for _, r in tx.iterrows():
    result = process_words(normalize_text(refs[r["recording_id"]]), normalize_text(r["asr_text"]))
    ref_words, hyp_words = result.references[0], result.hypotheses[0]
    for chunk in result.alignments[0]:
        if chunk.type != "substitute":
            continue
        rows.append({
            "recording_id": r["recording_id"],
            "source": r["source"],
            "reference": " ".join(ref_words[chunk.ref_start_idx:chunk.ref_end_idx]),
            "hypothesis": " ".join(hyp_words[chunk.hyp_start_idx:chunk.hyp_end_idx]),
        })

pop = pd.DataFrame(rows)
pop.to_csv(args.out, index=False)
print(pop.groupby("source").size(), "\ntotal", len(pop))
