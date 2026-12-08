"""LaBraM single-channel encoder. Reuses this project's own existing,
already-production-proven model-loading code (scripts/finetune_labram.py).

embed(): one 30 s epoch at a time. Each epoch is resampled 128 -> 200 Hz
and divided by 100 (LaBraM's own fixed-constant convention -- no
statistics computed, so trivially per-epoch-independent). Channel
identity is forced to "C4" (standard_1020), matching this project's own
EEG3 mapping (EEG3 = C4(+) - M1(-), see scripts/labram_dataset.py).

Requires torch + the LaBraM repo on sys.path (GPU node only).
"""
import os
import sys

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPTS_DIR = os.path.join(REPO_ROOT, "scripts")
LABRAM_REPO = "/scratch/project_2019517/LaBraM"
for p in (SCRIPTS_DIR, REPO_ROOT, LABRAM_REPO):
    if p not in sys.path:
        sys.path.insert(0, p)

MESA_HZ = 128
LABRAM_HZ = 200
EPOCH_SEC = 30
MESA_SAMPLES = MESA_HZ * EPOCH_SEC      # 3840
LABRAM_SAMPLES = LABRAM_HZ * EPOCH_SEC  # 6000
N_CHUNKS = 2  # matches finetune_labram.py's forward_logits: 2x15-patch chunks
PATCH_SIZE = 200
EMBED_DIM = 200
CHANNEL_NAME = "C4"

_model = None
_device = None
_input_chans = None


def _load_model(device="cuda"):
    global _model, _device, _input_chans
    if _model is not None and _device == device:
        return _model, _input_chans
    from finetune_labram import build_model, STANDARD_1020  # scripts/finetune_labram.py
    # build_model's `modality` arg is unused in its body (checkpoint loading
    # doesn't depend on it) -- passed only for call-signature compatibility.
    model = build_model(modality="EEG1_ONLY")
    model.eval().to(device)
    input_chans = [STANDARD_1020.index(CHANNEL_NAME) + 1]
    _model, _device, _input_chans = model, device, input_chans
    return _model, _input_chans


@torch.inference_mode()
def embed(epochs_uV_128Hz: np.ndarray, device: str = "cuda") -> np.ndarray:
    """epochs_uV_128Hz: [n_epochs, 3840] float array, one EEG channel, 128 Hz, microvolts.
    Returns [n_epochs, 200] float32."""
    model, input_chans = _load_model(device)
    from scipy.signal import resample

    x = resample(epochs_uV_128Hz.astype(np.float64), LABRAM_SAMPLES, axis=-1)  # per-epoch, independent rows
    x = x / 100.0  # LaBraM's own fixed-constant convention (engine_for_finetuning.py)
    x = x[:, None, :].astype(np.float32)  # [n, 1 channel, 6000]
    x_t = torch.from_numpy(x).to(device)

    b, c, t = x_t.shape
    chunk_len = t // N_CHUNKS
    chunk_patches = chunk_len // PATCH_SIZE
    embeddings = []
    for i in range(N_CHUNKS):
        chunk = x_t[:, :, i * chunk_len:(i + 1) * chunk_len]
        chunk = chunk.reshape(b, c, chunk_patches, PATCH_SIZE)
        embeddings.append(model.forward_features(chunk, input_chans=input_chans))
    avg_embedding = torch.stack(embeddings, dim=0).mean(dim=0)
    return avg_embedding.cpu().numpy().astype(np.float32)
