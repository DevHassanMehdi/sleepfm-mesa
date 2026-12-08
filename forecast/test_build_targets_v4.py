import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from build_targets_v4 import build_targets_for_stages_v4  # noqa: E402
from build_targets import CANONICAL_CODE  # noqa: E402

W, N1, N2, N3, REM, U = (CANONICAL_CODE["Wake"], CANONICAL_CODE["N1"], CANONICAL_CODE["N2"],
                          CANONICAL_CODE["N3"], CANONICAL_CODE["REM"], CANONICAL_CODE["Unscored"])

STABLE = {"stable": {"stages": ["N2", "N3"], "min_bout_epochs": 6}}
DEEP = {"deep": {"stages": ["N3"], "min_bout_epochs": 2}}
REM_CFG = {"rem": {"stages": ["REM"], "min_bout_epochs": 2}}


def assert_nan(x):
    assert math.isnan(x)


# -- new rule 1: a bout ending right before Unscored is duration/remaining
#    censored, same as touching the recording's last epoch ----------------

def test_bout_ending_at_unscored_epoch_is_duration_and_remaining_censored():
    # bout [2,7] (len 6, qualifies), then Unscored at 8, then more Wake.
    # The recording does NOT end here (idx 9 exists) -- only the adjacency
    # to Unscored should trigger censoring, not "touches the last epoch".
    stages = [W, W] + [N2] * 6 + [U, W]  # n=10, bout [2,7], U at 8
    out = build_targets_for_stages_v4(stages, STABLE)["stable"]

    assert list(out["in_event_now"]) == [0, 0, 1, 1, 1, 1, 1, 1, 0, 0]
    assert out["duration_epochs"][0] == 6
    assert out["duration_censored"][0] == 1  # NEW: was 0 under v3's logic
    assert list(out["remaining_censored"][2:8]) == [1.0] * 6  # NEW: was all 0
    assert list(out["remaining_epochs"][2:8]) == [5, 4, 3, 2, 1, 0]  # values unchanged
    # onset is unaffected by rule 1 (only duration/remaining change)
    assert out["onset_epochs"][0] == 2
    assert out["onset_censored"][0] == 0


def test_bout_not_adjacent_to_unscored_is_not_duration_censored():
    # same bout, but followed by ordinary Wake (not Unscored) -- rule 1
    # must NOT fire; behavior matches v1/v2/v3 exactly.
    stages = [W, W] + [N2] * 6 + [W, W]  # n=10, bout [2,7], no U anywhere
    out = build_targets_for_stages_v4(stages, STABLE)["stable"]
    assert out["duration_censored"][0] == 0
    assert list(out["remaining_censored"][2:8]) == [0.0] * 6


# -- new rule 2: a bout starting right after Unscored gives onset_censored=1,
#    and duration_censored=1 for that bout --------------------------------

def test_bout_starting_after_unscored_epoch_gives_onset_censored():
    # Unscored at index 3, then bout [4,9] (len 6, qualifies).
    stages = [W, W, W, U] + [N2] * 6  # n=10
    out = build_targets_for_stages_v4(stages, STABLE)["stable"]

    assert list(out["in_event_now"]) == [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    # t=0,1,2 all reference the bout at [4,9] as "next" -- all onset-censored
    for t in [0, 1, 2]:
        assert out["onset_censored"][t] == 1, f"t={t}"
        assert out["onset_epochs"][t] == 4 - t  # value itself still reported
        assert out["duration_censored"][t] == 1  # NEW: rule 2 also censors duration
        assert out["duration_epochs"][t] == 6  # value itself still reported
    # the Unscored epoch itself (t=3) also references this bout as "next"
    assert out["onset_censored"][3] == 1
    assert out["onset_epochs"][3] == 1
    assert out["duration_censored"][3] == 1
    # the bout also touches the last epoch -> remaining_censored=1 (rule 1,
    # end==n-1), independent of rule 2
    assert list(out["remaining_censored"][4:10]) == [1.0] * 6


def test_bout_not_preceded_by_unscored_is_not_onset_censored():
    # same bout, but preceded by ordinary Wake (not Unscored), and NOT
    # touching the recording's end either -- isolates rule 2 from rule 1.
    # Rule 2 must NOT fire; behavior matches v1/v2/v3 exactly.
    stages = [W, W, W, W] + [N2] * 6 + [W, W]  # n=12, bout [4,9], end=9 != n-1=11
    out = build_targets_for_stages_v4(stages, STABLE)["stable"]
    for t in [0, 1, 2, 3]:
        assert out["onset_censored"][t] == 0
        assert out["duration_censored"][t] == 0


# -- existing v1/v2/v3 tests, reproduced against build_targets_for_stages_v4
#    to confirm backward compatibility when nothing is adjacent to Unscored

def test_stable_bout_of_6_qualifies():
    stages = [W, W] + [N2] * 6 + [W, W]
    out = build_targets_for_stages_v4(stages, STABLE)["stable"]
    assert list(out["in_event_now"]) == [0, 0, 1, 1, 1, 1, 1, 1, 0, 0]
    assert out["onset_epochs"][0] == 2
    assert out["onset_censored"][0] == 0
    assert out["duration_epochs"][0] == 6
    assert out["duration_censored"][0] == 0
    assert out["onset_epochs"][1] == 1
    assert out["onset_censored"][1] == 0


def test_stable_bout_of_5_does_not_qualify():
    stages = [W, W] + [N2] * 5 + [W, W, W]
    out = build_targets_for_stages_v4(stages, STABLE)["stable"]
    assert list(out["in_event_now"]) == [0] * 10
    assert list(out["onset_censored"]) == [1] * 10
    assert out["onset_epochs"][0] == 10 - 0
    assert_nan(out["duration_epochs"][0])
    assert_nan(out["duration_censored"][0])


def test_t_inside_a_bout_points_to_the_next_new_bout():
    stages = [W] + [N2] * 6 + [W, W, W] + [N3] * 6 + [W]
    out = build_targets_for_stages_v4(stages, STABLE)["stable"]
    assert list(out["in_event_now"][1:7]) == [1] * 6
    assert list(out["in_event_now"][10:16]) == [1] * 6
    assert out["onset_epochs"][3] == 10 - 3
    assert out["onset_censored"][3] == 0
    assert out["duration_epochs"][3] == 6
    assert out["duration_censored"][3] == 0


def test_bout_touching_last_epoch_is_duration_censored():
    stages = [W, W] + [N2] * 6
    out = build_targets_for_stages_v4(stages, STABLE)["stable"]
    assert out["onset_epochs"][0] == 2
    assert out["onset_censored"][0] == 0
    assert out["duration_epochs"][0] == 6
    assert out["duration_censored"][0] == 1


def test_one_epoch_rem_blip_is_ignored():
    stages = [W, W, REM, W, W]
    out = build_targets_for_stages_v4(stages, REM_CFG)["rem"]
    assert list(out["in_event_now"]) == [0, 0, 0, 0, 0]
    assert list(out["onset_censored"]) == [1] * 5


def test_remaining_epochs_counts_down_to_0_at_last_epoch():
    stages = [W, W] + [N2] * 6 + [W, W]
    out = build_targets_for_stages_v4(stages, STABLE)["stable"]
    assert list(out["remaining_epochs"][2:8]) == [5, 4, 3, 2, 1, 0]


def test_recording_starts_inside_a_bout():
    stages = [N3, N3, N3, N3, W, W, W]
    out = build_targets_for_stages_v4(stages, DEEP)["deep"]
    assert list(out["in_event_now"][0:4]) == [1, 1, 1, 1]
    assert out["onset_censored"][0] == 1
    assert out["onset_epochs"][0] == 7 - 0
    assert_nan(out["duration_epochs"][0])
