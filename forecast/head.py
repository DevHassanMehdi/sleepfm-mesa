"""Shared prediction head: a small causal GRU over the last K per-epoch
embeddings, predicting onset/duration/remaining (minutes) for the 5
sleep-forecasting events (stable, deep, rem, light, wake).

Causality: the GRU only ever sees embeddings at indices <= t for a
decision point t (the "last K embeddings" window, left-padded with zeros
near the start of a recording). A unidirectional nn.GRU processing that
window left-to-right and reading off the LAST hidden state is causal by
construction -- the output at t cannot depend on any embedding from an
epoch after t, regardless of what happens later in the same recording.

This module only defines the network; forecast/train_head.py trains it.
Target construction / censoring rules are unchanged from forecast/
build_targets_v4.py -- this head predicts in minutes (epochs * 0.5),
matching forecast/baselines.py's convention.
"""
import torch
import torch.nn as nn

EVENT_NAMES = ["stable", "deep", "rem", "light", "wake"]
TARGET_NAMES = ["onset", "duration", "remaining"]
N_OUTPUTS = len(EVENT_NAMES) * len(TARGET_NAMES)  # 15

K_CHOICES = [2, 5, 10, 20, 40, 60]


class CausalGRUHead(nn.Module):
    """x: [batch, K, embed_dim] -- the last K embeddings up to and
    including the current epoch, oldest first. Returns [batch, 15]
    (one scalar per event x target, in minutes, order matching
    `output_names()`)."""

    def __init__(self, embed_dim: int, hidden_size: int = 128, num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.gru = nn.GRU(
            input_size=embed_dim, hidden_size=hidden_size, num_layers=num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
        )
        self.out = nn.Linear(hidden_size, N_OUTPUTS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h_n = self.gru(x)       # h_n: [num_layers, batch, hidden]
        last_hidden = h_n[-1]      # [batch, hidden] -- final layer's hidden state at the last input step
        return self.out(last_hidden)


def output_names():
    return [f"{event}_{target}" for event in EVENT_NAMES for target in TARGET_NAMES]


def output_index(event: str, target: str) -> int:
    return EVENT_NAMES.index(event) * len(TARGET_NAMES) + TARGET_NAMES.index(target)
