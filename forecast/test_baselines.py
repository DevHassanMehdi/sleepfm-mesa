import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from baselines import (  # noqa: E402
    compute_features, compute_sleep_period_mask, run_regression_eval,
)
from build_targets import build_targets_for_stages, CANONICAL_CODE  # noqa: E402

W, N1, N2, N3 = (CANONICAL_CODE["Wake"], CANONICAL_CODE["N1"],
                 CANONICAL_CODE["N2"], CANONICAL_CODE["N3"])

DEEP_CFG = {"deep": {"stages": ["N3"], "min_bout_epochs": 3}}

# All 5 events, same as targets_v2.yaml, so a fake subject has every key
# build_flat_table()/run_regression_eval() iterate over (EVENT_NAMES).
ALL_EVENTS_CFG = {
    "stable": {"stages": ["N2", "N3"], "min_bout_epochs": 6},
    "deep": {"stages": ["N3"], "min_bout_epochs": 3},
    "rem": {"stages": ["REM"], "min_bout_epochs": 2},
    "light": {"stages": ["N1"], "min_bout_epochs": 2},
    "wake": {"stages": ["Wake"], "min_bout_epochs": 2},
}


# -- changing stages after t never changes any feature at t -----------------

def test_features_at_t_are_unaffected_by_future_stage_changes():
    stage = np.array([W, W, N1, N1, N1, W, N2, N2, N3, N3, N3, W, W], dtype=np.int64)
    tis_before, tso_before = compute_features(stage)

    for t in range(len(stage)):
        modified = stage.copy()
        # scramble everything strictly after t
        rng = np.random.RandomState(t)
        modified[t + 1:] = rng.randint(0, 5, size=len(stage) - (t + 1))
        tis_after, tso_after = compute_features(modified)
        assert list(tis_after[: t + 1]) == list(tis_before[: t + 1]), f"time_in_stage changed at/before t={t}"
        assert list(tso_after[: t + 1]) == list(tso_before[: t + 1]), f"time_since_onset changed at/before t={t}"


# -- hand-worked small hypnogram ----------------------------------------------

def test_time_in_stage_and_time_since_onset_hand_worked():
    # W,W, N1,N1,N1, W, N2,N2  (n=8)
    stage = np.array([W, W, N1, N1, N1, W, N2, N2], dtype=np.int64)
    time_in_stage, time_since_onset = compute_features(stage)

    # time_in_stage: 0-indexed within each run
    assert list(time_in_stage) == [0, 1, 0, 1, 2, 0, 0, 1]

    # time_since_onset: first non-Wake is index 2; -1 before it
    assert list(time_since_onset) == [-1, -1, 0, 1, 2, 3, 4, 5]


def test_sleep_period_mask_hand_worked():
    # first non-Wake at index 2, last non-Wake at index 7 (N2 at idx 7 is last)
    stage = np.array([W, W, N1, N1, N1, W, N2, N2, W], dtype=np.int64)
    mask = compute_sleep_period_mask(stage)
    # last non-wake is idx 7 (N2), idx 8 is W and outside the sleep period
    assert list(mask) == [False, False, True, True, True, True, True, True, False]


def test_time_since_onset_minus_one_when_never_leaves_wake():
    stage = np.array([W, W, W, W], dtype=np.int64)
    _, time_since_onset = compute_features(stage)
    assert list(time_since_onset) == [-1, -1, -1, -1]
    mask = compute_sleep_period_mask(stage)
    assert list(mask) == [False, False, False, False]


# -- fit uses only TRAIN subjects, never TEST subjects -----------------------

def _fake_subject(stage):
    stage = np.array(stage, dtype=np.int64)
    time_in_stage, time_since_onset = compute_features(stage)
    sleep_period_mask = compute_sleep_period_mask(stage)
    targets = build_targets_for_stages(stage, ALL_EVENTS_CFG)
    return dict(stage=stage, time_in_stage=time_in_stage, time_since_onset=time_since_onset,
                sleep_period_mask=sleep_period_mask, events=targets)


def test_fit_uses_only_train_subjects():
    # train_subj: one deep bout qualifying under min_bout=3, onset reachable
    train_subj_stage = [W] * 10 + [N3, N3, N3, N3] + [W] * 5
    # test_subj: very different stage pattern/length, so if its rows ever
    # leaked into the train fit, the global mean would shift measurably.
    test_subj_stage = [W] * 200 + [N3, N3, N3] + [W] * 3

    subjects = {
        "train_subj": _fake_subject(train_subj_stage),
        "test_subj": _fake_subject(test_subj_stage),
    }
    fold_splits = {
        "fold_0": {"train": {"train_subj"}, "validation": set(), "test": {"test_subj"}},
    }

    results, _ = run_regression_eval(subjects, fold_splits)
    fold0 = results["deep"]["onset_epochs"]["global"]["mean"]["whole"][0]

    # Manually compute what the global-mean baseline SHOULD predict if
    # fit correctly on train_subj only (its own onset_epochs where
    # in_event_now=0 and onset_censored=0).
    ev = subjects["train_subj"]["events"]["deep"]
    train_valid = (ev["in_event_now"] == 0) & (ev["onset_censored"] == 0)
    expected_global_mean = float(np.mean(ev["onset_epochs"][train_valid]))

    # And what it would be if test_subj's rows had leaked into the fit too.
    ev_test = subjects["test_subj"]["events"]["deep"]
    test_valid = (ev_test["in_event_now"] == 0) & (ev_test["onset_censored"] == 0)
    contaminated_values = np.concatenate([
        ev["onset_epochs"][train_valid], ev_test["onset_epochs"][test_valid],
    ])
    contaminated_mean = float(np.mean(contaminated_values))

    assert expected_global_mean != contaminated_mean, "test fixture is degenerate"

    # The test-set MAE should match predicting with expected_global_mean,
    # not the contaminated one -- recover the prediction implicitly via MAE
    # against both candidates and confirm it's the uncontaminated one.
    y_true = ev_test["onset_epochs"][test_valid] * 0.5  # minutes
    mae_if_correct = float(np.mean(np.abs(y_true - expected_global_mean * 0.5)))
    mae_if_contaminated = float(np.mean(np.abs(y_true - contaminated_mean * 0.5)))
    assert abs(fold0["mae"] - mae_if_correct) < 1e-9
    assert abs(fold0["mae"] - mae_if_contaminated) > 1e-9
