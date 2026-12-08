"""Tests that need torch (and, for the encoder tests, the actual
downloaded checkpoints + GPU). Collected on the login node but every test
is skipped there via `pytest.importorskip("torch")` -- per Step 2's
instruction, these actually run for the first time in the GPU setup job
(forecast/gpu_setup.slurm), not here.

Covers:
- head.py: the underlying nn.GRU is causal -- changing a later timestep
  never changes an earlier timestep's hidden state (the property
  CausalGRUHead and train_head.py's windowing rely on).
- the 5 frozen-weight encoders in forecast/encoders/: one epoch in a batch
  never changes another epoch's embedding (per-epoch independence,
  confirmed with the real downloaded checkpoints, not a mock). TinySleepNet
  has no standalone embed() (Gate 2) -- covered separately below.
- TinySleepNet's JointCNNHead (CNN + CausalGRUHead trained together):
  per-epoch independence through the CNN, and batch independence of the
  joint model, mirroring the other 5 encoders' guarantee.
"""
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# Deliberately NOT adding forecast/encoders/ to sys.path directly: a bare
# `import hypnos` (etc.) from here would collide with forecast/encoders/
# hypnos.py's own identically-named filename and shadow the real upstream
# "hypnos" package it tries to import internally. Importing as
# "encoders.<name>" (a submodule of the encoders package) avoids ever
# registering that bare top-level name -- see extract_embeddings.py,
# which already does it this way.

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def test_gru_hidden_state_at_t_unaffected_by_future_timesteps():
    from head import CausalGRUHead

    torch.manual_seed(0)
    model = CausalGRUHead(embed_dim=4, hidden_size=8).to(DEVICE).eval()
    seq_len, embed_dim = 12, 4

    x = torch.randn(1, seq_len, embed_dim, device=DEVICE)
    with torch.no_grad():
        out_full, _ = model.gru(x)  # [1, seq_len, hidden] -- per-timestep hidden states

    for t in [0, 3, 7, 11]:
        x_future_changed = x.clone()
        if t + 1 < seq_len:
            x_future_changed[:, t + 1:, :] = torch.randn_like(x_future_changed[:, t + 1:, :])
        with torch.no_grad():
            out_changed, _ = model.gru(x_future_changed)
        torch.testing.assert_close(out_full[:, : t + 1], out_changed[:, : t + 1])


def test_causal_gru_head_forward_has_no_nan_with_zero_padding():
    from head import CausalGRUHead, N_OUTPUTS

    model = CausalGRUHead(embed_dim=16, hidden_size=8).to(DEVICE).eval()
    window = torch.zeros(3, 5, 16, device=DEVICE)  # fully zero-padded (very short history)
    window[:, -1] = torch.randn(3, 16, device=DEVICE)  # only the current epoch is real
    with torch.no_grad():
        out = model(window)
    assert out.shape == (3, N_OUTPUTS)
    assert not torch.any(torch.isnan(out))


ENCODER_SPECS = [
    ("biot", "biot"),
    ("labram", "labram"),
    ("hypnos", "hypnos"),
    ("sleeplm", "sleeplm"),
    ("singlem", "singlem"),
    # tinysleepnet deliberately excluded -- no standalone embed() (Gate 2);
    # see the JointCNNHead tests below instead.
]


@pytest.mark.parametrize("name,module_name", ENCODER_SPECS)
def test_encoder_one_epoch_never_changes_another_epochs_embedding(name, module_name):
    encoder = __import__(f"encoders.{module_name}", fromlist=["embed"])
    rng = np.random.RandomState(0)
    epochs = rng.normal(scale=20.0, size=(4, 3840)).astype(np.float32)  # 4 epochs, ~uV scale

    emb_before = encoder.embed(epochs, device=DEVICE)

    epochs_modified = epochs.copy()
    epochs_modified[2] = rng.normal(scale=20.0, size=3840).astype(np.float32)  # change only epoch 2
    emb_after = encoder.embed(epochs_modified, device=DEVICE)

    for i in [0, 1, 3]:
        np.testing.assert_allclose(emb_before[i], emb_after[i], rtol=1e-4, atol=1e-4,
                                    err_msg=f"{name}: epoch {i}'s embedding changed when only epoch 2 was modified")
    assert not np.allclose(emb_before[2], emb_after[2]), (
        f"{name}: changing epoch 2's input didn't change its own embedding -- "
        f"test fixture is degenerate, not a real pass"
    )


# -- TinySleepNet's JointCNNHead (Gate 2 fix #2) --------------------------

def test_joint_cnn_head_per_epoch_independence_through_the_cnn():
    """Within one window, the CNN is applied per-epoch -- changing one row
    of the window must not change any other row's contribution. Checked
    directly on TinySleepNetCNN's own output (before the GRU mixes rows
    together on purpose)."""
    from encoders.tinysleepnet import TinySleepNetCNN, TSN_SAMPLES

    torch.manual_seed(0)
    cnn = TinySleepNetCNN().to(DEVICE).eval()
    x = torch.randn(4, 1, TSN_SAMPLES, device=DEVICE)  # 4 independent "epochs" in a batch
    with torch.no_grad():
        out_before = cnn(x)

    x_modified = x.clone()
    x_modified[2] = torch.randn(1, TSN_SAMPLES, device=DEVICE)
    with torch.no_grad():
        out_after = cnn(x_modified)

    for i in [0, 1, 3]:
        torch.testing.assert_close(out_before[i], out_after[i])
    assert not torch.allclose(out_before[2], out_after[2])


def test_joint_cnn_head_batch_independence_and_no_nan():
    """Same per-epoch-independence property as the other 5 encoders'
    embed(), but through the full CNN+GRU joint model: one window in a
    batch changing must not affect another window's prediction."""
    from encoders.tinysleepnet import JointCNNHead, TSN_SAMPLES

    torch.manual_seed(0)
    model = JointCNNHead(hidden_size=8).to(DEVICE).eval()
    K = 5
    rng_windows = torch.randn(3, K, TSN_SAMPLES, device=DEVICE)  # 3 independent windows

    with torch.no_grad():
        out_before = model(rng_windows)
    assert not torch.any(torch.isnan(out_before))

    windows_modified = rng_windows.clone()
    windows_modified[1] = torch.randn(K, TSN_SAMPLES, device=DEVICE)
    with torch.no_grad():
        out_after = model(windows_modified)

    for i in [0, 2]:
        torch.testing.assert_close(out_before[i], out_after[i])
    assert not torch.allclose(out_before[1], out_after[1])


def test_joint_cnn_head_zero_padded_short_history_has_no_nan():
    from encoders.tinysleepnet import JointCNNHead, TSN_SAMPLES

    model = JointCNNHead(hidden_size=8).to(DEVICE).eval()
    window = torch.zeros(2, 5, TSN_SAMPLES, device=DEVICE)  # very short real history
    window[:, -1] = torch.randn(2, TSN_SAMPLES, device=DEVICE)  # only the current epoch is real
    with torch.no_grad():
        out = model(window)
    assert not torch.any(torch.isnan(out))
