"""Pure numpy/scipy preprocessing helpers shared by the GPU encoders.

No torch import here on purpose -- this module is exercised by the Step 2
pytest suite on the login node (no GPU, no PyTorch available/allowed). The
per-model encoder files (biot.py, labram.py, ...) import torch at module
level and are only ever run on a GPU node.

Every function here operates on ONE 30 s epoch at a time and uses only
that epoch's own samples -- consistent with the project's resolved
causality rule: each encoder gets one epoch at a time, and two-way
(non-causal, zero-phase) processing *within* that epoch is fine, because
the epoch ends at the decision point t and nothing after t is ever passed
in. There is no state carried between epochs anywhere in this module.
"""
from math import gcd

import numpy as np
from scipy.signal import butter, iirnotch, resample_poly, sosfiltfilt, tf2sos


def resample_epoch(epoch: np.ndarray, native_fs: int, target_fs: int) -> np.ndarray:
    """Resample one epoch's own samples from native_fs to target_fs.

    Uses polyphase resampling (scipy.signal.resample_poly), same approach
    Hypnos's own released preprocessing uses for the same purpose. Operates
    on a single epoch's array only -- no neighbouring-epoch samples are
    ever touched, so this is causal/epoch-local by construction regardless
    of which model calls it.
    """
    if native_fs == target_fs:
        return np.asarray(epoch, dtype=np.float32)
    g = gcd(int(target_fs), int(native_fs))
    up, down = int(target_fs) // g, int(native_fs) // g
    return resample_poly(np.asarray(epoch, dtype=np.float64), up, down).astype(np.float32)


def bandpass_notch_filter(epoch: np.ndarray, fs: float, low_hz: float, high_hz: float,
                           notch_hz: float = 50.0, order: int = 4) -> np.ndarray:
    """Zero-phase band-pass + notch filter, applied to one epoch's own samples.

    Zero-phase (sosfiltfilt) is fine here under the project's resolved rule:
    nothing outside this one epoch's own sample window is ever read, and the
    epoch already ends at the decision point t.
    """
    x = np.asarray(epoch, dtype=np.float64)
    nyq = fs / 2.0
    sos_bp = butter(order, [low_hz / nyq, high_hz / nyq], btype="band", output="sos")
    x = sosfiltfilt(sos_bp, x)
    if notch_hz is not None:
        b, a = iirnotch(notch_hz / nyq, Q=30.0)
        sos_notch = tf2sos(b, a)
        x = sosfiltfilt(sos_notch, x)
    return x.astype(np.float32)


def zscore_epoch(epoch: np.ndarray, clip_quantiles: tuple[float, float] | None = (0.01, 0.99)) -> np.ndarray:
    """Per-epoch z-score, optionally winsorized (quantile-clipped before
    computing mean/std, then applied to the unclipped signal) -- same
    "robust_normalize" convention Hypnos's own code uses. Computed fresh
    from this epoch's own samples only; no state carried from other epochs.

    Guards against a degenerate (near-)constant epoch: std is clamped to
    1.0 whenever it falls at or below 1e-8, so the result is never NaN/Inf
    (a constant signal z-scores to exactly 0, not 0/0)."""
    x = np.asarray(epoch, dtype=np.float64)
    if clip_quantiles is not None:
        lo, hi = np.quantile(x, clip_quantiles)
        clipped = np.clip(x, lo, hi)
        mean, std = clipped.mean(), clipped.std()
    else:
        mean, std = x.mean(), x.std()
    std = std if std > 1e-8 else 1.0
    return ((x - mean) / std).astype(np.float32)


def build_zero_padded_multichannel(epoch: np.ndarray, native_fs: int, target_fs: int,
                                    n_channels: int, filled_slot: int) -> np.ndarray:
    """Builds a [n_channels, target_samples] tensor for models like SleepLM
    that need a fixed multi-channel input when we only have one real
    channel: resamples this epoch's own samples to target_fs, plain
    z-scores it (no winsorizing -- SleepLM's README specifies a plain
    per-channel z-score), and places it at `filled_slot`. Every other
    channel is left as an exact, literal np.zeros row -- it is NEVER
    passed through zscore_epoch, so there is no 0/0 to guard against
    there; only the one real, non-degenerate channel is normalized."""
    resampled = resample_epoch(epoch, native_fs, target_fs)
    out = np.zeros((n_channels, len(resampled)), dtype=np.float32)
    out[filled_slot] = zscore_epoch(resampled, clip_quantiles=None)
    return out
