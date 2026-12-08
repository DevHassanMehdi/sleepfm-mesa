"""Hypnos single-channel encoder (eeg_c4 modality slot).

Decisions from Gate 1/Gate 2:
- Feed our MESA EEG3 (C4(+)-M1(-)) channel into Hypnos's "eeg_c4" modality
  (C4-A1 in Hypnos's own montage is the closest match).
- eeg_c4 is natively 128 Hz in the released model's config -- no resampling.
- One epoch per call (per-epoch independence). Use the library's own
  *non-causal* `preprocess_signal` (-> `robust_normalize`, a quantile-
  clipped per-call z-score with NO state carried across calls), not
  `causal_preprocess_signal` (whose rolling EMA z-score is designed for a
  single continuous stream and would need cross-epoch state we don't want
  to carry). This is fine under the project's causality rule: everything
  preprocess_signal does -- zero-phase filtering included -- reads only
  this one epoch's own samples, and the epoch already ends at t.
- Output: mean-pool the 1 Hz, 768-dim per-second vectors over the 30 s
  epoch into one 768-dim vector.

Requires torch + the Hypnos package on sys.path (GPU node only).
"""
import os
import sys

import numpy as np
import torch

HYPNOS_REPO = "/scratch/project_2019517/models/hypnos/hypnos_repo/src"
HYPNOS_CKPT = "/scratch/project_2019517/models/hypnos/hypnos.safetensors"
if HYPNOS_REPO not in sys.path:
    sys.path.insert(0, HYPNOS_REPO)

EPOCH_SEC = 30
MESA_HZ = 128
EMBED_DIM = 768
MODALITY_NAME = "eeg_c4"

_model = None
_tokenizers = None
_metadata = None
_device = None


def _load(device="cuda"):
    global _model, _tokenizers, _metadata, _device
    if _model is not None and _device == device:
        return _model, _tokenizers, _metadata
    from hypnos.embedding.loader import load_model
    model, tokenizers, metadata = load_model(HYPNOS_CKPT, device=device)
    _model, _tokenizers, _metadata, _device = model, tokenizers, metadata, device
    return _model, _tokenizers, _metadata


@torch.inference_mode()
def embed(epochs_uV_128Hz: np.ndarray, device: str = "cuda") -> np.ndarray:
    """epochs_uV_128Hz: [n_epochs, 3840] float array, one EEG channel, 128 Hz, microvolts.
    Returns [n_epochs, 768] float32. Each epoch processed independently."""
    from hypnos.data.preprocessing import preprocess_signal
    from hypnos.embedding.pipeline import tokenize
    from hypnos.embedding import embed as hypnos_embed

    model, tokenizers, metadata = _load(device)
    n = epochs_uV_128Hz.shape[0]
    out = np.zeros((n, EMBED_DIM), dtype=np.float32)

    for i in range(n):
        raw = epochs_uV_128Hz[i].astype(np.float64)
        processed, _, _ = preprocess_signal(raw, fs=MESA_HZ, modality="eeg", notch_freq=50.0)
        signals = {MODALITY_NAME: processed.astype(np.float32)}

        tokens, modality_mask, channel_ids = tokenize(
            tokenizers, metadata, signals, device=device, chunk_seconds=None, context_seconds=0,
        )
        emb_dict = hypnos_embed(model, tokens, modality_mask, channel_ids, metadata, device=device)
        per_second = emb_dict[MODALITY_NAME].astype(np.float32)  # [EPOCH_SEC, 768]
        out[i] = per_second.mean(axis=0)

    return out
