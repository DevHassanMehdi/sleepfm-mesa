import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from build_targets_v3 import build_stage_array_by_time  # noqa: E402
from build_targets import CANONICAL_CODE, MESA_STAGE_CODE_MAP  # noqa: E402

U, W, N1, N2 = (CANONICAL_CODE["Unscored"], CANONICAL_CODE["Wake"],
                CANONICAL_CODE["N1"], CANONICAL_CODE["N2"])

SCRATCH_DIR = "/tmp/hamehd/3763439/claude-10037248/-users-hamehd-projects-sleepfm-mesa/b3a96c61-4ad0-4a06-a16b-524c2afa4508/scratchpad"


def _write_label_csv(path, rows):
    """rows: list of (start, stop, stage_name, stage_number)."""
    with open(path, "w") as f:
        f.write("Start,Stop,StageName,StageNumber\n")
        for start, stop, name, number in rows:
            f.write(f"{start},{stop},{name},{number}\n")


def test_missing_row_mid_night_gives_unscored_and_correct_stages_after():
    # Continuous 0..210s would be 7 epochs (0,30,...,180). Row for epoch 3
    # (Start=90) is MISSING -- Start/Stop still jump from 90.0 (prev Stop)
    # straight to 120.0 (next Start), same as the real MESA gaps found.
    path = os.path.join(SCRATCH_DIR, "gap_test_labels.csv")
    rows = [
        (0.0, 30.0, "Wake", 0),
        (30.0, 60.0, "Wake", 0),
        (60.0, 90.0, "Stage 1 sleep", 1),
        # epoch 3 (Start=90) missing entirely
        (120.0, 150.0, "Stage 2 sleep", 2),
        (150.0, 180.0, "Stage 2 sleep", 2),
        (180.0, 210.0, "Wake", 0),
    ]
    _write_label_csv(path, rows)

    target_length = 7  # epochs 0..6, i.e. the causal EEG's own epoch count
    stages, n_out_of_range = build_stage_array_by_time(path, MESA_STAGE_CODE_MAP, target_length)

    assert n_out_of_range == 0
    assert list(stages) == [W, W, N1, U, N2, N2, W]
    # the gap epoch itself is Unscored
    assert stages[3] == U
    # every epoch after the gap is at its correct TIME-based index, not
    # shifted back by one the way row-order construction would place it
    assert stages[4] == N2
    assert stages[5] == N2
    assert stages[6] == W


def test_trailing_epoch_beyond_last_label_row_is_unscored():
    # Mirrors the 85-subject "tail" pattern: causal EEG has one more full
    # epoch than the label file covers.
    path = os.path.join(SCRATCH_DIR, "tail_test_labels.csv")
    rows = [
        (0.0, 30.0, "Wake", 0),
        (30.0, 60.0, "Stage 1 sleep", 1),
    ]
    _write_label_csv(path, rows)

    target_length = 3  # EEG has 3 epochs; labels only cover 2
    stages, n_out_of_range = build_stage_array_by_time(path, MESA_STAGE_CODE_MAP, target_length)

    assert n_out_of_range == 0
    assert list(stages) == [W, N1, U]
