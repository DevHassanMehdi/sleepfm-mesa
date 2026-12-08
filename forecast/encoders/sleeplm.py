"""SleepLM single-channel (zero-padded) encoder.

Decisions from Gate 1/Gate 2:
- Read src/open_clip/biosignals_coca_model.py: the released architecture
  (pure_transformer, sleep_coca_base_dualtransformer.json) alternates
  channel-attention and temporal-attention in every transformer block --
  channels are NOT encoded independently, so a single-channel-only
  sub-encoder cannot be isolated.
- No channel-masking argument exists anywhere in BaseBiosignalsEncoder /
  BiosignalsEncoder / PureTransformerBiosignalsEncoder's forward(). So:
  put our MESA EEG3 (C4(+)-M1(-)) channel into slot 7, "EEG_C4_A1" (the
  closest match in SleepLM's fixed 10-channel order), and zero every
  other channel -- exactly the README's own documented fallback ("If a
  channel is missing, zero-pad it").
- Units/normalization (confirmed from the README + model card, both
  identical): each channel is independently z-scored; input is unitless
  after normalization, so absolute units (uV vs mV) don't matter. Only
  the filled channel (slot 7) is z-scored -- the 9 zeroed channels are
  left as exact, literal zero and NEVER passed through the z-score
  (z-scoring an all-zero channel would be degenerate, 0/0 -> NaN).
  build_zero_padded_multichannel() (preprocessing.py) is the torch-free
  helper that does this channel construction; see
  test_preprocessing.py::test_build_zero_padded_multichannel_* for the
  no-NaN / exact-zero guarantee, checked without needing torch or the
  real model.
- Input: 64 Hz, 1920 samples/epoch (confirmed in
  model_configs/sleep_coca_base_dualtransformer.json). Resample each
  epoch on its own, 128 -> 64 Hz, independently of every other epoch.
- Embedding size: 512 (`embed_dim` in the released config; this is
  BiosignalsCoCa.encode_image()'s output dimension).
- transformers is NOT required for this path: no `import transformers`
  anywhere in model.py/factory.py/biosignals_coca_model.py -- it's only
  used for the text/caption side, which we never call.

One epoch per call (per-epoch independence, see preprocessing.py).

Requires torch + the SleepLM repo on sys.path (GPU node only).
"""
import os
import sys

import numpy as np
import torch

SLEEPLM_REPO = "/scratch/project_2019517/models/sleeplm/sleeplm_repo/src"
SLEEPLM_CKPT = "/scratch/project_2019517/models/sleeplm/model_checkpoint.pt"
if SLEEPLM_REPO not in sys.path:
    sys.path.insert(0, SLEEPLM_REPO)

from .preprocessing import build_zero_padded_multichannel  # noqa: E402

MESA_HZ = 128
SLEEPLM_HZ = 64
EPOCH_SEC = 30
MESA_SAMPLES = MESA_HZ * EPOCH_SEC         # 3840
SLEEPLM_SAMPLES = SLEEPLM_HZ * EPOCH_SEC   # 1920
N_CHANNELS = 10
EEG_C4_A1_SLOT = 7
EMBED_DIM = 512

_model = None
_device = None


def _load(device="cuda"):
    global _model, _device
    if _model is not None and _device == device:
        return _model
    import open_clip
    from open_clip.factory import load_checkpoint

    model = open_clip.create_model("sleep_coca_base_dualtransformer")
    load_checkpoint(model, SLEEPLM_CKPT, device="cpu")
    model.eval().to(device)
    _model, _device = model, device
    return _model


@torch.inference_mode()
def embed(epochs_uV_128Hz: np.ndarray, device: str = "cuda") -> np.ndarray:
    """epochs_uV_128Hz: [n_epochs, 3840] float array, one EEG channel, 128 Hz, microvolts.
    Returns [n_epochs, 512] float32. Each epoch processed independently."""
    model = _load(device)
    n = epochs_uV_128Hz.shape[0]
    x = np.stack([
        build_zero_padded_multichannel(epochs_uV_128Hz[i], MESA_HZ, SLEEPLM_HZ, N_CHANNELS, EEG_C4_A1_SLOT)
        for i in range(n)
    ])  # [n, 10, 1920], per-epoch independent; the 9 unfilled channels are exact zero, never NaN

    x_t = torch.from_numpy(x).to(device)
    emb = model.encode_image(x_t, normalize=False)
    return emb.cpu().numpy().astype(np.float32)
