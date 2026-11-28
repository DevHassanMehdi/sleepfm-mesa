"""Seed-noise follow-up, round 3: run-identity check (item 1), the
corrected expected-gap-SD formula (item 2), and the shared statistics
helpers for the full patience-arm report (item 5). Read-only -- writes
nothing under results/ or into any checkpoint folder.

Reuses scripts/analysis/seed_noise_pilot_analysis.py's log-parsing
helpers (split_log_into_seed_segments, parse_epoch_trajectory,
parse_stop_and_best_epoch) rather than duplicating them.
"""
import os
import sys

import numpy as np
from scipy import stats as scipy_stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seed_noise_pilot_analysis as pilot_sa  # noqa: E402

split_log_into_seed_segments = pilot_sa.split_log_into_seed_segments
parse_epoch_trajectory = pilot_sa.parse_epoch_trajectory
parse_stop_and_best_epoch = pilot_sa.parse_stop_and_best_epoch
chi2_sd_ci = pilot_sa.chi2_sd_ci
percentile_rank = pilot_sa.percentile_rank


def trajectories_match(traj_a, traj_b, epochs):
    """True iff two {epoch: val_f1} trajectories agree on every epoch in
    `epochs` that both actually contain. Returns (all_match, n_compared,
    n_mismatched, mismatches) -- mismatches is a list of
    (epoch, val_a, val_b) for any disagreement, always empty when
    all_match is True."""
    traj_a, traj_b = dict(traj_a), dict(traj_b)
    compared = [e for e in epochs if e in traj_a and e in traj_b]
    mismatches = [(e, traj_a[e], traj_b[e]) for e in compared if traj_a[e] != traj_b[e]]
    return len(mismatches) == 0, len(compared), len(mismatches), mismatches


def expected_fold_gap_sd_two(sd_a, sd_b, n_folds=5):
    """CORRECTED expected SD of the difference between two conditions'
    fold-mean macro F1 (each mean over n_folds independent folds), given
    EACH condition's own measured seed-to-seed SD (sd_a, sd_b are not
    assumed equal). Var(mean_a) = sd_a^2/n_folds (fold-to-fold variance
    assumed equal to the measured seed-to-seed variance, folds assumed
    independent); Var(mean_a - mean_b) = Var(mean_a) + Var(mean_b) for
    independent conditions, so SD = sqrt(sd_a^2 + sd_b^2) / sqrt(n_folds).

    This replaces an earlier (less correct) approach that computed
    sd_a*sqrt(2/n_folds) and sd_b*sqrt(2/n_folds) separately and averaged
    them -- that is only exactly equal to this formula when sd_a == sd_b,
    and otherwise UNDER-estimates (by the QM-AM inequality: for any a, b,
    sqrt(a^2+b^2) >= (a+b)/sqrt(2), with equality iff a == b), with the
    gap growing the more sd_a and sd_b differ.
    """
    return np.sqrt(sd_a ** 2 + sd_b ** 2) / np.sqrt(n_folds)


def pooled_sd(sds):
    """Root-mean-square of a list of per-condition SDs -- the "pooled SD"
    requested in item 5: sqrt(mean(sd_i^2))."""
    sds = np.asarray(sds, dtype=float)
    return float(np.sqrt(np.mean(sds ** 2)))


def seed_mean_ci(values, confidence=0.95):
    """Mean and a t-distribution CI for a small sample (n=5 seeds)."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n)
    t_crit = scipy_stats.t.ppf((1 + confidence) / 2, n - 1) if n > 1 else 0.0
    return mean, mean - t_crit * se, mean + t_crit * se


def channel_rank_fractions(values_by_channel_and_seed, channels, seeds):
    """values_by_channel_and_seed: dict[(channel, seed)] -> macro_f1.
    Returns dict[channel] -> fraction of seeds where that channel ranked
    first (highest macro F1) among `channels`, for the given `seeds`."""
    wins = {ch: 0 for ch in channels}
    for seed in seeds:
        vals = {ch: values_by_channel_and_seed[(ch, seed)] for ch in channels}
        best = max(vals, key=lambda ch: vals[ch])
        wins[best] += 1
    return {ch: wins[ch] / len(seeds) for ch in channels}


def decision_rule(sd_patience_50, sd_patience_10):
    """Item 5's decision rule, printed but not acted on: "at most half
    means recommend patience 50; otherwise recommend patience 10"."""
    ratio = sd_patience_50 / sd_patience_10 if sd_patience_10 > 0 else float("inf")
    if ratio <= 0.5:
        return ratio, "recommend patience 50"
    return ratio, "recommend patience 10"
