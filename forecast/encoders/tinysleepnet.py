"""Our own PyTorch reconstruction of TinySleepNet's CNN feature extractor
(Supratak & Guo, "TinySleepNet: An Efficient Deep Learning Model for Sleep
Stage Scoring Based on Raw Single-Channel EEG", EMBC 2020). Written from
the paper's described architecture, NOT copied from the original
TensorFlow 1.13 code (akaraspt/tinysleepnet), which can't run on this
cluster's GPU stack anyway (see Gate 1 notes). selfEEG's MIT-licensed
PyTorch port was consulted only to sanity-check kernel sizes, not copied.

No pretrained weights exist for this model -- it trains from scratch. This
file provides only the CNN half of the original architecture (a per-epoch
feature extractor using only that epoch's own 3000 samples). The paper's
own RNN half is intentionally NOT included here: this project's shared
head (forecast/head.py) already supplies a causal GRU over the last K
per-epoch embeddings for every one of the 6 encoders, so adding a second,
per-model RNN here would duplicate that role.

Gate 2 correction: there is deliberately NO standalone `embed()` here
(unlike the other 5 encoders). TinySleepNet has no pretrained weights, so
a frozen-embedding extraction pass would just be random-init noise --
removed from gpu_extract_embeddings.slurm for exactly that reason.
Instead, `JointCNNHead` below combines this CNN with head.py's
CausalGRUHead into one model, and train_head.py's --train_encoder path
trains both together end-to-end, fed raw (resampled-per-epoch) windows
directly from the causal EEG files rather than pre-extracted embeddings.

Input: each epoch resampled 128 -> 100 Hz on its own (3000 samples),
matching the paper's native 100 Hz / 3000-sample epoch. Output: a 128-dim
feature vector per epoch (matching the paper's RNN hidden size, a
convenient and faithful choice for the embedding dimension).

Requires torch (GPU node only for training; the architecture itself has no
custom kernels and could run on CPU, but per the project's rules nothing
here is run until the GPU job).
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_FORECAST_DIR = os.path.dirname(_THIS_DIR)
if _FORECAST_DIR not in sys.path:
    sys.path.insert(0, _FORECAST_DIR)  # forecast/, for head.py only -- NOT forecast/encoders/
from .preprocessing import resample_epoch  # noqa: E402
from head import CausalGRUHead  # noqa: E402

MESA_HZ = 128
TSN_HZ = 100
EPOCH_SEC = 30
MESA_SAMPLES = MESA_HZ * EPOCH_SEC   # 3840
TSN_SAMPLES = TSN_HZ * EPOCH_SEC     # 3000
EMBED_DIM = 128


class TinySleepNetCNN(nn.Module):
    """Small-filter CNN branch (the one TinySleepNet keeps from
    DeepSleepNet's two-branch design), input (B, 1, 3000) -> (B, 128)."""

    def __init__(self, embed_dim: int = EMBED_DIM, dropout: float = 0.5):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(1, 128, kernel_size=50, stride=6, padding=24),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=8, stride=8),
            nn.Dropout(dropout),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(128, 128, kernel_size=8, stride=1, padding=4),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 128, kernel_size=8, stride=1, padding=4),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 128, kernel_size=8, stride=1, padding=4),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=4, stride=4),
            nn.Dropout(dropout),
        )
        self.flatten = nn.Flatten()
        self.proj = nn.LazyLinear(embed_dim)
        self.proj_act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.flatten(x)
        return self.proj_act(self.proj(x))


class JointCNNHead(nn.Module):
    """TinySleepNetCNN + head.py's CausalGRUHead, trained together end to
    end (see train_head.py's RawEpochWindowDataset/--train_encoder).

    forward(window_raw): window_raw is [batch, K, TSN_SAMPLES] -- the last
    K epochs (already resampled to 100 Hz, one row per epoch, oldest
    first), exactly like the other 5 encoders' K-windows except holding
    raw resampled samples instead of pre-extracted embeddings. The CNN is
    applied independently to every one of the K epochs (each only ever
    sees its own 3000 samples -- the per-epoch independence every other
    encoder also has), producing a per-epoch embedding sequence, which
    then goes through the exact same CausalGRUHead the other 5 models
    use."""

    def __init__(self, embed_dim: int = EMBED_DIM, hidden_size: int = 128, cnn_dropout: float = 0.5):
        super().__init__()
        self.cnn = TinySleepNetCNN(embed_dim=embed_dim, dropout=cnn_dropout)
        self.head = CausalGRUHead(embed_dim=embed_dim, hidden_size=hidden_size)

    def forward(self, window_raw: torch.Tensor) -> torch.Tensor:
        b, k, t = window_raw.shape
        flat = window_raw.reshape(b * k, 1, t)
        emb = self.cnn(flat).reshape(b, k, -1)
        return self.head(emb)


def resample_window(window_128hz: np.ndarray) -> np.ndarray:
    """window_128hz: [K, 3840] raw epochs (oldest first, zero-padded rows
    for a short history). Returns [K, 3000], each row resampled to 100 Hz
    independently of every other row (zero rows resample to zero rows --
    resample_poly of an all-zero signal is exactly zero, never NaN)."""
    return np.stack([resample_epoch(row, MESA_HZ, TSN_HZ) for row in window_128hz])
