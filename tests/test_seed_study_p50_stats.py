import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "analysis"))

import numpy as np  # noqa: E402
import seed_study_p50_stats as st  # noqa: E402


def test_two_way_anova_zero_variance_when_all_values_equal():
    x = np.full((5, 3), 0.7)
    r = st.two_way_anova_variance_components(x, n_folds=5, n_seeds=3)
    assert np.isclose(r["sigma2_fold"], 0.0)
    assert np.isclose(r["sigma2_seed"], 0.0)
    assert np.isclose(r["sigma2_residual"], 0.0)


def test_two_way_anova_detects_pure_fold_effect():
    """Each fold has its own constant value, identical across seeds --
    all variance should land in the fold component, none in seed or
    residual."""
    fold_values = np.array([0.60, 0.65, 0.70, 0.75, 0.80])
    x = np.tile(fold_values[:, None], (1, 3))
    r = st.two_way_anova_variance_components(x, n_folds=5, n_seeds=3)
    assert r["sigma2_fold"] > 0
    assert np.isclose(r["sigma2_seed"], 0.0)
    assert np.isclose(r["sigma2_residual"], 0.0)


def test_two_way_anova_detects_pure_seed_effect():
    seed_values = np.array([0.65, 0.70, 0.75])
    x = np.tile(seed_values[None, :], (5, 1))
    r = st.two_way_anova_variance_components(x, n_folds=5, n_seeds=3)
    assert np.isclose(r["sigma2_fold"], 0.0)
    assert r["sigma2_seed"] > 0
    assert np.isclose(r["sigma2_residual"], 0.0)


def test_two_way_anova_variance_components_nonnegative():
    rng = np.random.default_rng(0)
    x = rng.normal(0.7, 0.02, size=(5, 3))
    r = st.two_way_anova_variance_components(x, n_folds=5, n_seeds=3)
    assert r["sigma2_fold"] >= 0
    assert r["sigma2_seed"] >= 0
    assert r["sigma2_residual"] >= 0


def test_align_subjects_reorders_to_common_order():
    ids_a = np.array(["c", "a", "b"])
    cm_a = np.array([30, 10, 20])  # arbitrary stand-ins for 5x5 matrices
    ids_b = np.array(["a", "b", "c"])
    cm_b = np.array([100, 200, 300])
    out_a, out_b = st.align_subjects(ids_a, cm_a, ids_b, cm_b)
    # both now ordered a, b, c
    assert list(out_a) == [10, 20, 30]
    assert list(out_b) == [100, 200, 300]


def test_align_subjects_raises_on_mismatched_sets():
    ids_a = np.array(["a", "b"])
    ids_b = np.array(["a", "c"])
    try:
        st.align_subjects(ids_a, np.array([1, 2]), ids_b, np.array([1, 2]))
        assert False, "expected an assertion error"
    except AssertionError:
        pass


def test_two_level_bootstrap_paired_zero_diff_for_identical_conditions():
    """If A and B are built from the exact same underlying confusion
    matrices, every bootstrap replicate's difference must be exactly 0,
    regardless of resampling -- it's the same data resampled the same
    way on both sides."""
    rng = np.random.default_rng(1)
    data = {}
    for f in [0, 1]:
        for s in [1, 2]:
            n = 20
            subj = np.array([f"s{f}_{i}" for i in range(n)])
            cm = rng.integers(0, 10, size=(n, 5, 5))
            data[(f, s)] = (subj, cm)
    f1_a, f1_b, diffs = st.two_level_bootstrap_paired(data, data, folds=[0, 1], seeds=[1, 2],
                                                        n_resamples=50, seed=0)
    assert np.allclose(diffs, 0.0)
    assert np.allclose(f1_a, f1_b)


def test_smallest_supporting_margin():
    assert st.smallest_supporting_margin(-0.004, 0.009) == 0.009
    assert st.smallest_supporting_margin(-0.02, 0.01) == 0.02


def test_channel_rank_fractions_2d_sums_to_one_each_way():
    values = {}
    for ch, base in [("EEG1", 0.70), ("EEG2", 0.68), ("EEG3", 0.72)]:
        for f in [0, 1]:
            for s in [1, 2]:
                values[(ch, f, s)] = base + 0.001 * f + 0.0001 * s
    by_seed, by_fold = st.channel_rank_fractions_2d(values, ["EEG1", "EEG2", "EEG3"], [0, 1], [1, 2])
    assert np.isclose(sum(by_seed.values()), 1.0)
    assert np.isclose(sum(by_fold.values()), 1.0)
    # EEG3 has the highest base value and should win every seed/fold
    assert by_seed["EEG3"] == 1.0
    assert by_fold["EEG3"] == 1.0
