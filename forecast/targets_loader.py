"""Pure numpy loading/masking logic for train_head.py, split out so it can
be pytest-tested on the login node without importing torch (see
test_train_head.py -- "run only the tests that need no PyTorch now").
"""
import os

import numpy as np

# Duplicated from head.py rather than imported from it -- head.py has
# `import torch` at module level, and this module must stay torch-free so
# its logic can be pytest-tested on the login node (no torch installed).
EVENT_NAMES = ["stable", "deep", "rem", "light", "wake"]
TARGET_NAMES = ["onset", "duration", "remaining"]

TARGETS_DIR = "/scratch/project_2019517/forecast/targets/mesa/v4"
EPOCH_MIN = 30.0 / 60.0


def load_subject_data(subject_id, embeddings_dir=None, targets_dir=TARGETS_DIR):
    """Returns (embedding [n, dim] or None, stage [n], targets [n, 15] float32
    in minutes, mask [n, 15] bool) for one subject.

    Validity rule (per event, per target) -- L1 loss / scoring must only
    ever use samples where the matching mask entry is True:
      onset:     in_event_now == 0  AND onset_censored == 0     AND stage != -1 (Unscored)
      duration:  in_event_now == 0  AND onset_censored == 0  AND duration_censored == 0  AND stage != -1
      remaining: in_event_now == 1  AND remaining_censored == 0  AND stage != -1
    """
    t = np.load(os.path.join(targets_dir, f"{subject_id}.npz"))
    stage = t["stage"]
    n = len(stage)

    targets = np.zeros((n, len(EVENT_NAMES) * len(TARGET_NAMES)), dtype=np.float32)
    mask = np.zeros((n, len(EVENT_NAMES) * len(TARGET_NAMES)), dtype=np.bool_)
    unscored = stage == -1

    for ei, event in enumerate(EVENT_NAMES):
        in_now = t[f"{event}__in_event_now"]
        onset_c = t[f"{event}__onset_censored"]
        dur_c = t[f"{event}__duration_censored"]
        rem_c = t[f"{event}__remaining_censored"]
        onset = t[f"{event}__onset_epochs"]
        dur = t[f"{event}__duration_epochs"]
        rem = t[f"{event}__remaining_epochs"]

        onset_valid = (in_now == 0) & (onset_c == 0) & ~unscored
        dur_valid = (in_now == 0) & (onset_c == 0) & (dur_c == 0) & ~unscored & ~np.isnan(dur)
        rem_valid = (in_now == 1) & (rem_c == 0) & ~unscored & ~np.isnan(rem)

        oi = ei * 3
        targets[:, oi + 0] = np.nan_to_num(onset) * EPOCH_MIN
        targets[:, oi + 1] = np.nan_to_num(dur) * EPOCH_MIN
        targets[:, oi + 2] = np.nan_to_num(rem) * EPOCH_MIN
        mask[:, oi + 0] = onset_valid
        mask[:, oi + 1] = dur_valid
        mask[:, oi + 2] = rem_valid

    embedding = None
    if embeddings_dir is not None:
        emb_path = os.path.join(embeddings_dir, f"{subject_id}.npz")
        embedding = np.load(emb_path)["embedding"].astype(np.float32)
        assert len(embedding) == n, f"{subject_id}: embedding len {len(embedding)} != stage len {n}"

    return embedding, stage, targets, mask


def build_window(embeddings: np.ndarray, t: int, K: int) -> np.ndarray:
    """The last K embeddings up to and including epoch t, left-zero-padded
    near the start of a recording. Pure function of `embeddings[:t+1]` --
    never reads an index > t, by construction."""
    dim = embeddings.shape[1]
    start = t - K + 1
    window = np.zeros((K, dim), dtype=np.float32)
    if start < 0:
        window[-(t + 1):] = embeddings[: t + 1]
    else:
        window[:] = embeddings[start: t + 1]
    return window
