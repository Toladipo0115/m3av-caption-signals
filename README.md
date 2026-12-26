# M3AV caption-quality signals: code and data

Code and evaluation data for the paper:

> T. Oladipo, A. Tankeh, F. Oladipo, and A. Idoko, "M3AV: Multi-Source Evaluation of Temporal and Terminology Signals for Lecture-Caption Accessibility Triage," accepted for presentation at the 15th Int. Conf. Intelligent Control and Information Processing (ICICIP 2027).

The study evaluates two caption-quality signals on 95 held-out recordings from the five source collections of the M3AV academic lecture dataset, using a frozen development-to-test protocol:

- **Temporal signal.** Silero VAD 6.2.1 speech activity compared with M3AV reference word intervals at 10-ms resolution.
- **Terminology signal.** Double Metaphone similarity between reference and ASR hypothesis phrases for substitutions found by aligning Whisper transcripts with the official M3AV references (near miss when similarity is 0.25 or higher).

## What reproduces from this repository alone

| Result in the paper | How to reproduce | Needs M3AV audio? |
|---|---|---|
| All terminology results: DEV gate, TEST confusion counts, per-source results (Table III), population-weighted estimates, Wilson and bootstrap intervals (Table II), chi-square test, DEV-to-TEST differences | `python reproduce/reproduce_terminology.py` | No |
| Temporal summary values derived from the frozen TEST frame counts: micro metrics, specificity, nonspeech F1, balanced accuracy, always-speech baseline, per-source range and mean | `python reproduce/reproduce_temporal_summary.py` | No |
| Recording-level bootstrap intervals (Section IV-B; post hoc, added for the camera-ready version) | `python reproduce/reproduce_recording_bootstrap.py` | No |
| Rerunning ASR, alignment, Silero VAD, and the energy baseline from audio | `pipeline/` scripts | Yes |

Each reproduction script recomputes the values and checks them against the numbers reported in the paper, printing `OK` or `FAIL` for every value. All three scripts pass on the released data.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python reproduce/reproduce_terminology.py
python reproduce/reproduce_temporal_summary.py
python reproduce/reproduce_recording_bootstrap.py
```

The terminology signal uses Metaphone 0.6. That package fails to build under recent versions of setuptools, so an unmodified copy is bundled in `third_party/metaphone/` under its original BSD-style license and is used automatically when the package is not installed.

## Repository contents

```
data/
  dev_terminology_cases.csv          154 DEV substitution cases (all from CHI) with joint human labels
  test_terminology_cases.csv         600 TEST cases, 120 per source, in frozen order, with human labels
  test_substitution_population.csv   TEST population size per source (6,602 in total)
  test_temporal_frame_counts_by_source.csv   frozen TEST frame counts and macro metrics per source
  test_temporal_overall.csv          frozen TEST macro and micro temporal metrics
  dev_vad_summary.csv                DEV energy-VAD and Silero means over 90 recordings
  cohort_summary.csv                 recordings and mean duration per split and source
  test_terminology_recording_groups.csv  pseudonymous recording group for each TEST case
figures/                     Fig. 1 to Fig. 3 exactly as printed in the paper (SVG vector, with PDF and PNG copies)
pipeline/                    audio-to-results scripts (steps 01 to 06)
reproduce/                   scripts that recheck the main reported results
src/m3av_signals/            frozen implementation (normalization, phonetic score, frame scoring, statistics)
third_party/metaphone/       bundled Metaphone 0.6 with its license
```

### Data notes

- Recording and case identifiers have been removed from the released case files. Each row gives the M3AV source collection, the reference phrase, the ASR hypothesis phrase, the human category, and the binary near-miss label.
- `test_terminology_recording_groups.csv` gives each of the 600 TEST rows a pseudonymous recording group (83 groups, coded within source) for the recording-level bootstrap. It shows which cases share a recording, not which M3AV recording that is.
- Row order in `test_terminology_cases.csv` is the frozen order used for the stratified bootstrap; keep it unchanged to reproduce the reported intervals exactly.
- Human categories: `terminology_nearmiss` (positive class), `ordinary_lexical_error`, `morphological_variant`, `alignment_artifact`. Labels were assigned jointly by two authors, so no inter-rater agreement is reported. Ten recurring word pairs (27 of the 600 TEST cases) received different near-miss labels in different cases; these frozen labels were not revised. Ten TEST labels carried a trailing period in the adjudication workbook; it was removed, which does not change any label.
- The reference and hypothesis phrases are short excerpts derived from M3AV annotations and are shared for research reproducibility under the terms of the M3AV dataset.

## Running the full pipeline

The full pipeline needs the M3AV annotation archive (`dataset_v1.0_noaudio.tar.gz`), the audio for each recording, and the list of DEV and TEST recordings as a cohort CSV with columns `recording_id, split, source`. The cohort list is not included in this repository.

Audio was obtained from each recording's public video with yt-dlp (format 140) and converted to 16 kHz mono 16-bit WAV:

```bash
yt-dlp -f 140 -x --audio-format wav --postprocessor-args "ffmpeg:-ar 16000 -ac 1" -o "<recording_id>.%(ext)s" <video_url>
```

Because online videos can change or be removed, re-downloaded audio may differ from the audio used in the study, and rerun temporal results may differ slightly from the frozen values.

```bash
pip install -r requirements-pipeline.txt
python pipeline/01_analysis_windows.py --cohort cohort.csv --archive dataset_v1.0_noaudio.tar.gz --out manifest.csv
python pipeline/02_transcribe.py --manifest manifest.csv --audio-dir wav/ --split TEST --out test_transcripts.csv
python pipeline/03_substitutions.py --manifest manifest.csv --transcripts test_transcripts.csv --archive dataset_v1.0_noaudio.tar.gz --out test_substitutions.csv
python pipeline/04_sample_for_adjudication.py --population test_substitutions.csv --out test_sample.csv
python pipeline/05_silero_vad.py --manifest manifest.csv --audio-dir wav/ --archive dataset_v1.0_noaudio.tar.gz --split TEST --out test_vad.csv
python pipeline/06_energy_vad_dev.py --manifest manifest.csv --audio-dir wav/ --archive dataset_v1.0_noaudio.tar.gz --out dev_energy_vad.csv
```

The pipeline scripts reimplement the original analysis notebook with the frozen settings listed in `src/m3av_signals/config.py`. The exact installed versions of faster-whisper, CTranslate2, and jiwer used in the study were not retained, so ASR output from a rerun may not match the frozen transcripts word for word; the reported terminology results are therefore reproduced from the released adjudicated cases rather than from a fresh ASR run. The pipeline steps were checked on synthetic inputs but have not been rerun end to end on the full M3AV audio for this release.

## Frozen protocol summary

- ASR: faster-whisper `small.en`, CPU, int8, English, beam size 5, `vad_filter=False`, `condition_on_previous_text=True`.
- Alignment: official M3AV `final_written` reference versus normalized hypothesis with `jiwer.process_words`; substitution chunks only.
- Temporal: Silero VAD 6.2.1, threshold 0.5, minimum speech 250 ms, minimum silence 100 ms, speech padding 30 ms; evaluation window from first to last reference word; reference word intervals widened by 50 ms per side; 10-ms frames.
- Energy baseline (DEV only): 30-ms frames, 10-ms hop, threshold median RMS + 2.5 x MAD, gaps of 0.30 s or less merged, segments shorter than 0.20 s removed.
- Terminology: Double Metaphone similarity, threshold 0.25, fixed on DEV and applied once to TEST with no retuning.
- Sampling: 120 cases per source, seed 20260821 (+101, +202, +303, +404, +505 per source); design weight N_s / 120.
- Statistics: Wilson 95% intervals; stratified bootstrap, 10,000 replicates, seed 20260824; exploratory chi-square test of source by label.

## Citation

If you use this code or data, please cite the paper above and the M3AV dataset:

> Z. Chen et al., "M3AV: A multimodal, multigenre, and multipurpose audio-visual academic lecture dataset," in Proc. 62nd Annu. Meeting Assoc. Comput. Linguistics, Bangkok, Thailand, 2024, pp. 9041-9060.
