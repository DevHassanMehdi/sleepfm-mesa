import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from targets_loader import load_subject_data, build_window, EVENT_NAMES  # noqa: E402
from baselines import regression_metrics  # noqa: E402

SCRATCH_DIR = "/tmp/hamehd/3763439/claude-10037248/-users-hamehd-projects-sleepfm-mesa/b3a96c61-4ad0-4a06-a16b-524c2afa4508/scratchpad"


def _write_synthetic_subject(subject_id, targets_dir):
    """A 6-epoch subject with a hand-picked mix of in_event_now/censoring/
    unscored states, covering all 3 validity rules for one event ('wake')
    and leaving the other 4 events at an all-invalid baseline."""
    n = 6
    arrays = {"stage": np.array([0, 0, -1, 0, 0, 0], dtype=np.int8)}  # one Unscored epoch (t=2)

    for event in EVENT_NAMES:
        if event == "wake":
            # t=0: valid onset/duration candidate (in_event_now=0, not censored)
            # t=1: in_event_now=0 but onset_censored=1 -> onset/duration invalid
            # t=2: Unscored -> everything invalid regardless of other flags
            # t=3: in_event_now=1, remaining not censored -> remaining valid
            # t=4: in_event_now=1, remaining_censored=1 -> remaining invalid
            # t=5: in_event_now=0, duration_censored=1 (but onset not) -> onset valid, duration invalid
            arrays[f"{event}__in_event_now"] = np.array([0, 0, 0, 1, 1, 0], dtype=np.int8)
            arrays[f"{event}__onset_epochs"] = np.array([2.0, 3.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
            arrays[f"{event}__onset_censored"] = np.array([0, 1, 0, 0, 0, 0], dtype=np.int8)
            arrays[f"{event}__duration_epochs"] = np.array([4.0, np.nan, np.nan, np.nan, np.nan, 2.0], dtype=np.float64)
            arrays[f"{event}__duration_censored"] = np.array([0.0, np.nan, np.nan, np.nan, np.nan, 1.0])
            arrays[f"{event}__remaining_epochs"] = np.array([np.nan, np.nan, np.nan, 3.0, 1.0, np.nan], dtype=np.float64)
            arrays[f"{event}__remaining_censored"] = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        else:
            arrays[f"{event}__in_event_now"] = np.zeros(n, dtype=np.int8)
            arrays[f"{event}__onset_epochs"] = np.full(n, n, dtype=np.float64)
            arrays[f"{event}__onset_censored"] = np.ones(n, dtype=np.int8)
            arrays[f"{event}__duration_epochs"] = np.full(n, np.nan, dtype=np.float64)
            arrays[f"{event}__duration_censored"] = np.full(n, np.nan)
            arrays[f"{event}__remaining_epochs"] = np.full(n, np.nan, dtype=np.float64)
            arrays[f"{event}__remaining_censored"] = np.zeros(n)

    np.savez(os.path.join(targets_dir, f"{subject_id}.npz"), **arrays)


def test_mask_rules_on_synthetic_subject():
    subj = "synthtest-0001"
    _write_synthetic_subject(subj, SCRATCH_DIR)
    _, stage, targets, mask = load_subject_data(subj, embeddings_dir=None, targets_dir=SCRATCH_DIR)

    wake_idx = EVENT_NAMES.index("wake") * 3  # onset, duration, remaining

    # t=0: onset valid, duration valid, remaining invalid (not in event)
    assert mask[0, wake_idx + 0] and mask[0, wake_idx + 1] and not mask[0, wake_idx + 2]
    # t=1: onset_censored=1 -> onset AND duration invalid
    assert not mask[1, wake_idx + 0] and not mask[1, wake_idx + 1]
    # t=2: Unscored epoch -> everything invalid regardless of flags
    assert not mask[2, wake_idx:wake_idx + 3].any()
    # t=3: in_event_now=1, remaining not censored -> remaining valid; onset/duration invalid (in_event_now!=0)
    assert mask[3, wake_idx + 2] and not mask[3, wake_idx + 0] and not mask[3, wake_idx + 1]
    # t=4: in_event_now=1 but remaining_censored=1 -> remaining invalid
    assert not mask[4, wake_idx + 2]
    # t=5: onset valid, duration_censored=1 -> duration invalid, onset still valid
    assert mask[5, wake_idx + 0] and not mask[5, wake_idx + 1]

    # every other event is all-invalid everywhere in this fixture
    for event in EVENT_NAMES:
        if event == "wake":
            continue
        ei = EVENT_NAMES.index(event) * 3
        assert not mask[:, ei:ei + 3].any()


def test_build_window_never_reads_past_t():
    # 5 epochs, embed_dim=2; window at t should equal embeddings[0:t+1],
    # zero-padded on the left to length K, and must be invariant to
    # whatever sits at indices > t.
    emb = np.arange(10, dtype=np.float32).reshape(5, 2)
    K = 3

    for t in range(5):
        w = build_window(emb, t, K)
        # last min(K, t+1) rows of the window equal the real trailing history
        n_real = min(K, t + 1)
        np.testing.assert_array_equal(w[K - n_real:], emb[t + 1 - n_real: t + 1])
        # anything before that is zero-padding
        if n_real < K:
            assert np.all(w[: K - n_real] == 0)

        emb_future_changed = emb.copy()
        if t + 1 < 5:
            emb_future_changed[t + 1:] = -999.0
        w_after = build_window(emb_future_changed, t, K)
        np.testing.assert_array_equal(w, w_after)


def test_metrics_on_tiny_hand_made_example():
    # y_true (epochs) = [2, 4, 6], y_pred (epochs) = [2, 5, 4]
    # errors (minutes, *0.5) = [0, 0.5, -1.0] -> MAE=0.5, MSE=(0+0.25+1)/3
    y_true = np.array([2.0, 4.0, 6.0])
    y_pred = np.array([2.0, 5.0, 4.0])
    m = regression_metrics(y_true, y_pred)
    assert abs(m["mae"] - 0.5) < 1e-9
    assert abs(m["mse"] - (0.25 + 1.0) / 3) < 1e-9
    assert abs(m["rmse"] - m["mse"] ** 0.5) < 1e-9
