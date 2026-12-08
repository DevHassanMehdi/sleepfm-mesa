import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from build_targets import build_targets_for_stages, CANONICAL_CODE  # noqa: E402

W, N1, N2, N3, REM, U = (CANONICAL_CODE["Wake"], CANONICAL_CODE["N1"], CANONICAL_CODE["N2"],
                          CANONICAL_CODE["N3"], CANONICAL_CODE["REM"], CANONICAL_CODE["Unscored"])

STABLE = {"stable": {"stages": ["N2", "N3"], "min_bout_epochs": 6}}
DEEP = {"deep": {"stages": ["N3"], "min_bout_epochs": 2}}
REM_CFG = {"rem": {"stages": ["REM"], "min_bout_epochs": 2}}


def assert_nan(x):
    assert math.isnan(x)


# -- a stable bout of exactly 6 epochs qualifies, and of 5 epochs does not --

def test_stable_bout_of_6_qualifies():
    stages = [W, W] + [N2] * 6 + [W, W]  # n=10, bout at [2,7] len 6
    out = build_targets_for_stages(stages, STABLE)["stable"]
    assert list(out["in_event_now"]) == [0, 0, 1, 1, 1, 1, 1, 1, 0, 0]
    # before the bout: onset points at its start, not censored
    assert out["onset_epochs"][0] == 2
    assert out["onset_censored"][0] == 0
    assert out["duration_epochs"][0] == 6
    assert out["duration_censored"][0] == 0  # bout ends at 7, n-1=9, doesn't touch the end
    assert out["onset_epochs"][1] == 1
    assert out["onset_censored"][1] == 0


def test_stable_bout_of_5_does_not_qualify():
    stages = [W, W] + [N2] * 5 + [W, W, W]  # n=10, run of 5 < min_bout 6
    out = build_targets_for_stages(stages, STABLE)["stable"]
    assert list(out["in_event_now"]) == [0] * 10
    # no qualifying bout anywhere -> every epoch's onset is censored
    assert list(out["onset_censored"]) == [1] * 10
    assert out["onset_epochs"][0] == 10 - 0
    assert_nan(out["duration_epochs"][0])
    assert_nan(out["duration_censored"][0])


# -- N2 and N3 mixed inside one stable bout ----------------------------------

def test_stable_bout_mixes_n2_and_n3():
    stages = [W, W] + [N2, N2, N2, N3, N3, N3] + [W, W]  # n=10, bout [2,7] len 6, mixed
    out = build_targets_for_stages(stages, STABLE)["stable"]
    assert list(out["in_event_now"]) == [0, 0, 1, 1, 1, 1, 1, 1, 0, 0]
    assert out["onset_epochs"][0] == 2
    assert out["duration_epochs"][0] == 6


# -- t inside a bout: the next onset is the next NEW bout -------------------

def test_t_inside_a_bout_points_to_the_next_new_bout():
    # bout A = N2 run [1,6] len 6; bout B = N3 run [10,15] len 6
    stages = [W] + [N2] * 6 + [W, W, W] + [N3] * 6 + [W]  # n=17
    out = build_targets_for_stages(stages, STABLE)["stable"]
    assert list(out["in_event_now"][1:7]) == [1] * 6
    assert list(out["in_event_now"][10:16]) == [1] * 6
    # t=3 is inside bout A (start=1<=3<=end=6); next onset must be bout B (start=10),
    # not bout A itself
    assert out["onset_epochs"][3] == 10 - 3
    assert out["onset_censored"][3] == 0
    assert out["duration_epochs"][3] == 6
    assert out["duration_censored"][3] == 0  # bout B ends at 15, n-1=16


# -- an unscored epoch splits a bout into two parts --------------------------

def test_unscored_epoch_splits_a_bout_into_two_parts():
    # without the Unscored at index 4 this would be one run of 7; with it,
    # two separate runs of 3 each, both still qualifying for "deep" (min_bout=2)
    stages = [W, N3, N3, N3, U, N3, N3, N3, W]  # n=9
    out = build_targets_for_stages(stages, DEEP)["deep"]
    assert list(out["in_event_now"]) == [0, 1, 1, 1, 0, 1, 1, 1, 0]
    # the unscored epoch itself is never inside a bout
    assert out["in_event_now"][4] == 0
    # from before the split: onset/duration point at the FIRST part
    assert out["onset_epochs"][0] == 1
    assert out["duration_epochs"][0] == 3
    # from inside the first part (t=2): next onset is the SECOND part (start=5),
    # not the (shorter) continuation of the first part
    assert out["onset_epochs"][2] == 5 - 2
    assert out["duration_epochs"][2] == 3
    # from the unscored epoch itself (t=4): next onset is the second part
    assert out["onset_epochs"][4] == 5 - 4
    assert out["duration_epochs"][4] == 3


# -- no onset before the end (censored onset) --------------------------------

def test_no_onset_before_the_end_is_censored():
    stages = [W] + [N2] * 6 + [W, W, W]  # n=10, one bout [1,6], nothing after it
    out = build_targets_for_stages(stages, STABLE)["stable"]
    # once at or past the only bout's own start, there is no NEW bout left
    for t in range(1, 10):
        assert out["onset_censored"][t] == 1, f"t={t}"
        assert out["onset_epochs"][t] == 10 - t
        assert_nan(out["duration_epochs"][t])
        assert_nan(out["duration_censored"][t])
    # before the bout, it is not censored
    assert out["onset_censored"][0] == 0
    assert out["onset_epochs"][0] == 1


# -- a bout touching the last epoch (censored duration) ----------------------

def test_bout_touching_last_epoch_is_duration_censored():
    stages = [W, W] + [N2] * 6  # n=8, bout [2,7], end=7=n-1
    out = build_targets_for_stages(stages, STABLE)["stable"]
    assert out["onset_epochs"][0] == 2
    assert out["onset_censored"][0] == 0
    assert out["duration_epochs"][0] == 6
    assert out["duration_censored"][0] == 1


# -- a one-epoch REM blip is ignored with min_bout_epochs=2 ------------------

def test_one_epoch_rem_blip_is_ignored():
    stages = [W, W, REM, W, W]  # n=5, single REM epoch at index 2
    out = build_targets_for_stages(stages, REM_CFG)["rem"]
    assert list(out["in_event_now"]) == [0, 0, 0, 0, 0]
    assert list(out["onset_censored"]) == [1] * 5


# -- a recording that starts inside a bout -----------------------------------

def test_remaining_epochs_counts_down_to_0_at_last_epoch():
    stages = [W, W] + [N2] * 6 + [W, W]  # n=10, bout [2,7] len 6
    out = build_targets_for_stages(stages, STABLE)["stable"]
    assert list(out["remaining_epochs"][2:8]) == [5, 4, 3, 2, 1, 0]


def test_remaining_censored_for_a_bout_touching_the_last_epoch():
    stages = [W, W] + [N2] * 6  # n=8, bout [2,7], end=7=n-1
    out = build_targets_for_stages(stages, STABLE)["stable"]
    assert list(out["remaining_censored"][2:8]) == [1.0] * 6
    assert list(out["remaining_epochs"][2:8]) == [5, 4, 3, 2, 1, 0]


def test_remaining_epochs_is_nan_where_not_in_event_now():
    stages = [W, W] + [N2] * 6 + [W, W]  # n=10, bout [2,7]
    out = build_targets_for_stages(stages, STABLE)["stable"]
    for t in [0, 1, 8, 9]:
        assert out["in_event_now"][t] == 0
        assert_nan(out["remaining_epochs"][t])
        assert out["remaining_censored"][t] == 0


def test_recording_starts_inside_a_bout():
    stages = [N3, N3, N3, N3, W, W, W]  # n=7, bout [0,3] starting at epoch 0
    out = build_targets_for_stages(stages, DEEP)["deep"]
    assert list(out["in_event_now"][0:4]) == [1, 1, 1, 1]
    # t=0 is the bout's own start, so it is not a "next" bout relative to t=0;
    # there is no other qualifying bout -> censored
    assert out["onset_censored"][0] == 1
    assert out["onset_epochs"][0] == 7 - 0
    assert_nan(out["duration_epochs"][0])
