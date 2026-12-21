"""Frozen protocol settings. These values were fixed before the one-time TEST
evaluation and must not be changed when reproducing the reported results."""

FROZEN = {
    # Cohorts
    "dev_recordings": 90,
    "test_recordings": 95,
    "test_sources": {"CHI": 50, "IPP": 10, "MLS": 4, "NIH": 16, "Ubi": 15},

    # Audio
    "sample_rate": 16000,           # mono, 16-bit PCM WAV

    # ASR (faster-whisper / CTranslate2)
    "whisper_model": "small.en",
    "device": "cpu",
    "compute_type": "int8",
    "language": "en",
    "beam_size": 5,
    "vad_filter": False,
    "condition_on_previous_text": True,

    # Temporal component (Silero VAD 6.2.1)
    "silero_threshold": 0.5,
    "min_speech_ms": 250,
    "min_silence_ms": 100,
    "speech_pad_ms": 30,
    "frame_sec": 0.01,              # 10-ms evaluation frames
    "word_pad_sec": 0.05,           # reference word intervals widened by 50 ms per side

    # Energy-VAD baseline (DEV only)
    "energy_frame_ms": 30,
    "energy_hop_ms": 10,
    "energy_threshold_multiplier": 2.5,   # threshold = median RMS + 2.5 * MAD
    "energy_max_silence_gap_sec": 0.30,
    "energy_min_speech_sec": 0.20,

    # Terminology component
    "terminology_threshold": 0.25,  # Double Metaphone similarity >= 0.25 -> near miss
    "positive_class": "terminology_nearmiss",

    # Sampling and statistics
    "sample_per_source": 120,
    "sampling_seed": 20260821,      # per-source seeds: +101, +202, +303, +404, +505
    "source_seed_offsets": {"CHI": 101, "IPP": 202, "MLS": 303, "NIH": 404, "Ubi": 505},
    "bootstrap_reps": 10000,
    "bootstrap_seed": 20260824,
    "test_policy": "one-time evaluation, no retuning",
}
