"""Frame-level temporal evaluation used for both Silero and the energy baseline."""

import numpy as np


def intervals_to_mask(intervals, analysis_start, analysis_end, frame_sec, padding=0.0):
    """Boolean frame mask over [analysis_start, analysis_end). Each interval is
    widened by `padding` seconds per side and clipped to the window."""
    n_frames = int(np.ceil((analysis_end - analysis_start) / frame_sec))
    mask = np.zeros(n_frames, dtype=bool)
    for start, end in intervals:
        start = max(analysis_start, start - padding)
        end = min(analysis_end, end + padding)
        if end <= start:
            continue
        i1 = int(np.floor((start - analysis_start) / frame_sec))
        i2 = int(np.ceil((end - analysis_start) / frame_sec))
        i1 = max(0, min(i1, n_frames))
        i2 = max(0, min(i2, n_frames))
        mask[i1:i2] = True
    return mask


def frame_confusion(reference_words, predicted_segments, analysis_start, analysis_end,
                    frame_sec=0.01, word_pad_sec=0.05):
    """TP/FP/FN/TN frame counts: reference word intervals (padded) versus
    predicted speech segments (unpadded), both in absolute seconds."""
    gt = intervals_to_mask(reference_words, analysis_start, analysis_end, frame_sec, word_pad_sec)
    pred = intervals_to_mask(predicted_segments, analysis_start, analysis_end, frame_sec, 0.0)
    n = min(len(gt), len(pred))
    gt, pred = gt[:n], pred[:n]
    return (int(np.sum(gt & pred)), int(np.sum(~gt & pred)),
            int(np.sum(gt & ~pred)), int(np.sum(~gt & ~pred)))
