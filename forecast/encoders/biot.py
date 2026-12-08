"""BIOT single-channel encoder. Reuses this project's own existing,
already-production-proven model-loading code (scripts/finetune_biot.py,
scripts/biot_dataset.py) rather than re-implementing it.

embed(): one 30 s epoch at a time (per-epoch independence -- see
preprocessing.py's module docstring for the causality rule this follows).
Each epoch is resampled 128 -> 200 Hz and 95th-percentile normalized using
*only that epoch's own samples* (biot_dataset.py's own convention, used
unchanged in production).

Requires torch + the BIOT repo on sys.path (GPU node only -- never import
this module on the login node).
"""
import os
import sys

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPTS_DIR = os.path.join(REPO_ROOT, "scripts")
BIOT_REPO = "/scratch/project_2019517/BIOT"
for p in (SCRIPTS_DIR, REPO_ROOT, BIOT_REPO):
    if p not in sys.path:
        sys.path.insert(0, p)

MESA_HZ = 128
BIOT_HZ = 200
EPOCH_SEC = 30
MESA_SAMPLES = MESA_HZ * EPOCH_SEC   # 3840
BIOT_SAMPLES = BIOT_HZ * EPOCH_SEC   # 6000
EMBED_DIM = 256

_model = None
_device = None


def _normalize(x):
    # Identical to biot_dataset.py's own _normalize -- 95th-percentile
    # scaling, computed per epoch from that epoch's own samples only.
    q = np.quantile(np.abs(x), q=0.95, axis=-1, keepdims=True)
    return x / (q + 1e-8)


def _load_model(device="cuda"):
    global _model, _device
    if _model is not None and _device == device:
        return _model
    from finetune_biot import build_model  # scripts/finetune_biot.py
    model = build_model(n_classes=5)
    model.eval().to(device)
    _model = model
    _device = device
    return _model


@torch.inference_mode()
def embed(epochs_uV_128Hz: np.ndarray, device: str = "cuda") -> np.ndarray:
    """epochs_uV_128Hz: [n_epochs, 3840] float array, one EEG channel, 128 Hz, microvolts.
    Returns [n_epochs, 256] float32."""
    model = _load_model(device)
    from scipy.signal import resample

    n = epochs_uV_128Hz.shape[0]
    x = resample(epochs_uV_128Hz.astype(np.float64), BIOT_SAMPLES, axis=-1)  # per-epoch, independent rows
    x = _normalize(x)
    x = x[:, None, :].astype(np.float32)  # [n, 1 channel, 6000]
    x_t = torch.from_numpy(x).to(device)
    emb = model.biot(x_t)  # BIOTEncoder forward -> [n, 256]
    return emb.cpu().numpy().astype(np.float32)
