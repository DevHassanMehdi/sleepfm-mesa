"""Noise decomposition (item 4) and the two-level bootstrap channel
comparison (item 5) for the patience-50 seed study (folds 1-4 new runs
+ fold-0 runs reused from the patience pilot). Read-only.
"""
import numpy as np

sys = __import__("sys")
import os  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import channel_stats as cs  # noqa: E402

macro_f1_from_cm = cs.macro_f1_from_cm
tost_verdict = cs.tost_verdict


def two_way_anova_variance_components(values_by_fold_seed, n_folds, n_seeds):
    """Classical balanced two-way random-effects ANOVA, method-of-moments
    variance components. `values_by_fold_seed`: 2D array (n_folds,
    n_seeds), exactly one observation per (fold, seed) cell -- so any
    fold-by-seed interaction is absorbed into the residual term (not
    separately estimable without replication). Returns a dict with the
    mean squares and the three variance components (fold, seed,
    residual), the latter two clipped at 0 since a negative
    method-of-moments estimate just means that source's true variance
    is indistinguishable from 0 at this sample size.
    """
    x = np.asarray(values_by_fold_seed, dtype=float)
    assert x.shape == (n_folds, n_seeds)
    grand_mean = x.mean()
    fold_means = x.mean(axis=1)
    seed_means = x.mean(axis=0)

    ss_fold = n_seeds * np.sum((fold_means - grand_mean) ** 2)
    ss_seed = n_folds * np.sum((seed_means - grand_mean) ** 2)
    ss_total = np.sum((x - grand_mean) ** 2)
    ss_residual = ss_total - ss_fold - ss_seed

    df_fold = n_folds - 1
    df_seed = n_seeds - 1
    df_residual = df_fold * df_seed

    ms_fold = ss_fold / df_fold
    ms_seed = ss_seed / df_seed
    ms_residual = ss_residual / df_residual if df_residual > 0 else float("nan")

    sigma2_residual = max(ms_residual, 0.0)
    sigma2_fold = max((ms_fold - ms_residual) / n_seeds, 0.0)
    sigma2_seed = max((ms_seed - ms_residual) / n_folds, 0.0)

    return dict(ms_fold=ms_fold, ms_seed=ms_seed, ms_residual=ms_residual,
                sigma2_fold=sigma2_fold, sigma2_seed=sigma2_seed, sigma2_residual=sigma2_residual,
                sd_fold=np.sqrt(sigma2_fold), sd_seed=np.sqrt(sigma2_seed),
                sd_residual=np.sqrt(sigma2_residual))


def align_subjects(subject_ids_a, cm_a, subject_ids_b, cm_b):
    """Sorts both (subject_ids, cm) pairs into the same subject_id order
    so index-aligned resampling can be applied identically to both.
    Raises if the subject SETS differ (they shouldn't -- both evaluate
    the same fold's fixed test set)."""
    assert set(subject_ids_a) == set(subject_ids_b), "subject sets differ between conditions"
    order_a = np.argsort(subject_ids_a)
    order_b = np.argsort(subject_ids_b)
    sorted_ids_a = np.asarray(subject_ids_a)[order_a]
    sorted_ids_b = np.asarray(subject_ids_b)[order_b]
    assert (sorted_ids_a == sorted_ids_b).all()
    return cm_a[order_a], cm_b[order_b]


def two_level_bootstrap_paired(data_a, data_b, folds, seeds, n_resamples=10000, seed=0):
    """Two-level paired bootstrap: for each of n_resamples replicates,
    resample `seeds` with replacement (3 draws from the given seed
    list); for EACH drawn seed, resample that seed's subjects WITHIN
    each fold (with replacement) and pool (sum) the resampled
    confusion matrices across folds; average the resulting per-seed
    pooled macro F1 across the 3 drawn seeds. The SAME seed draws and
    the SAME within-fold subject-resample indices are applied to both
    condition A and B in every replicate (paired bootstrap), so the
    difference A-B in each replicate reflects only genuine differences
    in model output, not independent resampling noise.

    data_a, data_b: dict[(fold, seed)] -> (subject_ids: array, cm: array
    of shape (n_subjects, 5, 5)), pre-aligned (same subject order) via
    align_subjects for every (fold, seed) key.

    Returns (f1_a, f1_b, diffs): three arrays of length n_resamples.
    """
    rng = np.random.default_rng(seed)
    f1_a = np.empty(n_resamples)
    f1_b = np.empty(n_resamples)
    for i in range(n_resamples):
        drawn_seeds = rng.choice(seeds, size=len(seeds), replace=True)
        per_seed_f1_a, per_seed_f1_b = [], []
        for sd in drawn_seeds:
            pooled_a = np.zeros((5, 5), dtype=np.int64)
            pooled_b = np.zeros((5, 5), dtype=np.int64)
            for f in folds:
                _, cm_a = data_a[(f, sd)]
                _, cm_b = data_b[(f, sd)]
                n = cm_a.shape[0]
                idx = rng.integers(0, n, size=n)
                pooled_a += cm_a[idx].sum(axis=0)
                pooled_b += cm_b[idx].sum(axis=0)
            per_seed_f1_a.append(macro_f1_from_cm(pooled_a))
            per_seed_f1_b.append(macro_f1_from_cm(pooled_b))
        f1_a[i] = np.mean(per_seed_f1_a)
        f1_b[i] = np.mean(per_seed_f1_b)
    return f1_a, f1_b, f1_a - f1_b


def smallest_supporting_margin(ci_lo, ci_hi):
    """The smallest TOST margin m such that [-m, m] contains [ci_lo,
    ci_hi] -- i.e. the smallest margin this interval would be declared
    "equivalent" at."""
    return max(abs(ci_lo), abs(ci_hi))


def channel_rank_fractions_2d(values_by_channel_fold_seed, channels, folds, seeds):
    """values_by_channel_fold_seed: dict[(channel, fold, seed)] -> macro_f1.
    Returns (fraction_by_seed, fraction_by_fold): dict[channel] -> the
    fraction of (seed) or (fold) slices in which that channel ranked
    first, averaged over the OTHER dimension. fraction_by_seed treats
    each seed as one trial (its macro F1 averaged over folds first);
    fraction_by_fold treats each fold as one trial (averaged over seeds
    first).
    """
    def rank_first_fraction(group_values):
        wins = {ch: 0 for ch in channels}
        for key, vals in group_values.items():
            best = max(vals, key=lambda ch: vals[ch])
            wins[best] += 1
        n = len(group_values)
        return {ch: wins[ch] / n for ch in channels}

    by_seed = {s: {ch: np.mean([values_by_channel_fold_seed[(ch, f, s)] for f in folds]) for ch in channels}
               for s in seeds}
    by_fold = {f: {ch: np.mean([values_by_channel_fold_seed[(ch, f, s)] for s in seeds]) for ch in channels}
               for f in folds}
    return rank_first_fraction(by_seed), rank_first_fraction(by_fold)
