import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "analysis"))

import numpy as np  # noqa: E402
import seed_patience_followup_analysis as fa  # noqa: E402


def test_trajectories_match_true_when_identical_on_overlap():
    a = {10: 0.5, 11: 0.6, 12: 0.7}
    b = {11: 0.6, 12: 0.7, 13: 0.8}
    ok, n_compared, n_mismatched, mismatches = fa.trajectories_match(a, b, range(10, 14))
    assert ok is True
    assert n_compared == 2  # only epochs 11, 12 are in both
    assert n_mismatched == 0
    assert mismatches == []


def test_trajectories_match_false_on_disagreement():
    a = {10: 0.5, 11: 0.6}
    b = {10: 0.5, 11: 0.65}
    ok, n_compared, n_mismatched, mismatches = fa.trajectories_match(a, b, [10, 11])
    assert ok is False
    assert n_compared == 2
    assert n_mismatched == 1
    assert mismatches == [(11, 0.6, 0.65)]


def test_expected_fold_gap_sd_two_equals_old_formula_when_sds_equal():
    sd = 0.01
    corrected = fa.expected_fold_gap_sd_two(sd, sd, n_folds=5)
    old_equivalent = sd * np.sqrt(2 / 5)
    assert np.isclose(corrected, old_equivalent)


def test_expected_fold_gap_sd_two_exceeds_naive_average_when_sds_differ():
    """QM-AM inequality: sqrt(a^2+b^2) >= (a+b)/sqrt(2), strictly greater
    when a != b -- so the corrected combination is never smaller than
    the (less correct) average-of-two-separately-scaled-SDs approach."""
    sd_a, sd_b = 0.003, 0.012
    corrected = fa.expected_fold_gap_sd_two(sd_a, sd_b, n_folds=5)
    naive_average = (sd_a * np.sqrt(2 / 5) + sd_b * np.sqrt(2 / 5)) / 2
    assert corrected > naive_average


def test_pooled_sd_is_root_mean_square():
    sds = [0.01, 0.02, 0.03]
    expected = np.sqrt(np.mean(np.array(sds) ** 2))
    assert np.isclose(fa.pooled_sd(sds), expected)


def test_pooled_sd_single_value_is_itself():
    assert np.isclose(fa.pooled_sd([0.05]), 0.05)


def test_seed_mean_ci_contains_the_mean():
    values = [0.68, 0.70, 0.69, 0.71, 0.695]
    mean, lo, hi = fa.seed_mean_ci(values)
    assert lo < mean < hi
    assert np.isclose(mean, np.mean(values))


def test_seed_mean_ci_degenerate_single_value():
    mean, lo, hi = fa.seed_mean_ci([0.5])
    assert mean == lo == hi == 0.5


def test_channel_rank_fractions_sums_to_one():
    values = {
        ("EEG1", 1): 0.70, ("EEG2", 1): 0.68, ("EEG3", 1): 0.65,
        ("EEG1", 2): 0.60, ("EEG2", 2): 0.72, ("EEG3", 2): 0.66,
    }
    fractions = fa.channel_rank_fractions(values, ["EEG1", "EEG2", "EEG3"], [1, 2])
    assert np.isclose(sum(fractions.values()), 1.0)
    assert fractions["EEG1"] == 0.5  # won seed 1
    assert fractions["EEG2"] == 0.5  # won seed 2
    assert fractions["EEG3"] == 0.0


def test_decision_rule_recommends_patience_50_at_exactly_half():
    ratio, verdict = fa.decision_rule(sd_patience_50=0.005, sd_patience_10=0.010)
    assert ratio == 0.5
    assert verdict == "recommend patience 50"


def test_decision_rule_recommends_patience_10_above_half():
    ratio, verdict = fa.decision_rule(sd_patience_50=0.006, sd_patience_10=0.010)
    assert verdict == "recommend patience 10"
