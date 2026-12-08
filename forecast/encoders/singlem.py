"""SingLEM single-channel encoder.

Decisions from Gate 1/Gate 2:
- Genuinely single-channel by design (the paper's own architecture runs
  the same encoder independently per electrode) -- the cleanest fit of
  the 6 models.
- Native rate 128 Hz, 1 s tokens (128 samples/token) -- no resampling
  needed for our 128 Hz MESA data. One 30 s epoch = 30 tokens.
- CORRECTION found while testing: the released encoder's global
  transformer has a position-embedding table sized `max_seq_len=16`
  tokens (SingLEM/model.py's TransformerEncoder), not 30 -- a single
  forward pass over 30 tokens raises an index-out-of-range error in that
  embedding lookup. Fixed the same way this project's own LaBraM wrapper
  already handles an identical 16-token limit: split the epoch into 2
  chunks of 15 tokens each (15 <= 16), run the encoder on each
  independently, and concatenate their (15, 16) outputs back into one
  (30, 16) feature before flattening to 480-dim. This preserves the full
  30 s and Gate 2's 480-dim target exactly. Attention is still two-way
  within each 15-token chunk (same as the un-split 30-token version would
  have been) -- fine under Gate 2's rule, since neither chunk ever
  contains anything beyond this one epoch's own last second.
- Preprocessing per the repo's own benchmark table (README.md): 50 Hz
  notch, 0.5-50 Hz band-pass, "microvolts scaled by 0.01" (i.e. divide by
  100 -- the same convention as LaBraM). Applied per epoch, confined to
  that epoch's own 30 s window (zero-phase filtering is fine here under
  the project's causality rule).
- CORRECTION: the README's "50 Hz notch" assumes EU mains. MESA is US
  data (60 Hz mains). 60 Hz already sits above the band-pass's own 50 Hz
  upper cutoff, so it's in the filter's stopband already (well attenuated
  by the band-pass's own rolloff) -- there's no in-band 60 Hz interference
  left for a notch to remove. So: no notch filter at all here, not a
  50->60 Hz swap -- a notch at 60 Hz would be redundant with what the
  band-pass's upper edge is already doing, and a notch at 50 Hz would be
  actively wrong (50 Hz isn't this data's mains frequency).
- Confirmed NOT causal in isolation (model.py: `is_causal=False` in both
  attention stages) -- but per Gate 2's resolved rule, that's fine because
  we call it once per independent 30 s epoch; nothing after the epoch's
  own last sample is ever in its input.
- Output: one 30-token, 16-dim feature per epoch -> concatenated into one
  480-dim vector per epoch (not pooled), per Gate 2.
- Uses the `downstream_excluded` checkpoint (the README's own stated
  default variant), with `mask_prob=0.0` (encoder-only, no masking).

Requires torch + the SingLEM repo on sys.path (GPU node only).
"""
import os
import sys

import numpy as np
import torch

SINGLEM_REPO = "/scratch/project_2019517/models/singlem/singlem_repo"
SINGLEM_CKPT = os.path.join(SINGLEM_REPO, "SingLEM/checkpoints/singlem_downstream_excluded.pt")
if SINGLEM_REPO not in sys.path:
    sys.path.insert(0, SINGLEM_REPO)

from .preprocessing import bandpass_notch_filter  # noqa: E402

MESA_HZ = 128
EPOCH_SEC = 30
TOKENS_PER_EPOCH = EPOCH_SEC  # 1 s tokens at 128 Hz
SAMPLES_PER_TOKEN = MESA_HZ
UNIT_SCALE = 0.01
N_CHUNKS = 2
TOKENS_PER_CHUNK = TOKENS_PER_EPOCH // N_CHUNKS  # 15, <= the released model's max_seq_len=16
EMBED_DIM = TOKENS_PER_EPOCH * 16  # 480

_model = None
_device = None


def _load(device="cuda"):
    global _model, _device
    if _model is not None and _device == device:
        return _model
    from SingLEM.model import Config, EEGEncoder

    payload = torch.load(SINGLEM_CKPT, map_location=device, weights_only=True)
    config = Config()
    for name, value in payload["model_config"].items():
        setattr(config, name, value)
    config.mask_prob = 0.0
    model = EEGEncoder(config).to(device)
    model.load_state_dict(payload["encoder_state_dict"])
    model.eval()
    _model, _device = model, device
    return _model


@torch.inference_mode()
def embed(epochs_uV_128Hz: np.ndarray, device: str = "cuda") -> np.ndarray:
    """epochs_uV_128Hz: [n_epochs, 3840] float array, one EEG channel, 128 Hz, microvolts.
    Returns [n_epochs, 480] float32. Each epoch processed independently."""
    model = _load(device)
    n = epochs_uV_128Hz.shape[0]
    tokens = np.zeros((n, TOKENS_PER_EPOCH, SAMPLES_PER_TOKEN), dtype=np.float32)
    for i in range(n):
        filtered = bandpass_notch_filter(epochs_uV_128Hz[i], fs=MESA_HZ, low_hz=0.5, high_hz=50.0, notch_hz=None)
        scaled = filtered * UNIT_SCALE
        tokens[i] = scaled.reshape(TOKENS_PER_EPOCH, SAMPLES_PER_TOKEN)

    x_t = torch.from_numpy(tokens).to(device)
    chunk_feats = []
    for c in range(N_CHUNKS):
        chunk = x_t[:, c * TOKENS_PER_CHUNK:(c + 1) * TOKENS_PER_CHUNK, :]  # [n, 15, 128]
        feats, _, _ = model(chunk)  # [n, 15, 16]
        chunk_feats.append(feats)
    features = torch.cat(chunk_feats, dim=1)  # [n, 30, 16]
    return features.reshape(n, EMBED_DIM).cpu().numpy().astype(np.float32)
