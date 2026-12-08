"""Simple (no-model) baselines for the MESA sleep-forecasting targets, v2.

Every feature at epoch t is computed causally, from stages[0..t] only:
  - current_stage: stage[t]
  - time_in_stage: epochs since the current run started, 0-indexed
    (0 at the run's own first epoch, 1 at the next epoch of the same
    stage, etc.)
  - time_since_onset: epochs since the first non-Wake epoch of the
    recording (0 at that epoch), or -1 ("not yet asleep") for every
    epoch at or before the recording never having left Wake yet.

Baselines are fit on each fold's TRAIN subjects (from fold5_v1) and
scored on its TEST subjects. No GPU, no models -- only groupby
mean/median lookups.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, os.path.dirname(__file__))

TARGETS_DIR = "/scratch/project_2019517/forecast/targets/mesa/v2"
FOLD_PATH = "/users/hamehd/projects/sleepfm-mesa/sleepfm/configs/dataset_split_fold5_v1.json"
OUT_DIR = "/scratch/project_2019517/forecast/baselines/mesa/v2"
OUT_PATH = os.path.join(OUT_DIR, "RESULTS.md")
TARGETS_VERSION_LABEL = "v2 (deep.min_bout_epochs=3)"

EPOCH_MIN = 30.0 / 60.0  # 0.5 min/epoch

EVENT_NAMES = ["stable", "deep", "rem", "light", "wake"]
TARGET_TYPES = ["onset_epochs", "duration_epochs", "remaining_epochs"]

TIME_IN_STAGE_EDGES = [2, 4, 8, 16, 32]  # -> bins "0-1","2-3","4-7","8-15","16-31","32+"
TIME_IN_STAGE_LABELS = ["0-1", "2-3", "4-7", "8-15", "16-31", "32+"]
ONSET_BIN_EPOCHS = 60  # 30 min

BASELINE_STRATEGIES = ["global", "by_stage", "by_stage_x_time_in_stage", "by_time_since_onset"]
STABLE_HORIZONS = [2, 3, 4]


# --------------------------------------------------------------------------
# Per-subject feature computation (causal)
# --------------------------------------------------------------------------

def compute_features(stage):
    n = len(stage)
    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = stage[1:] != stage[:-1]
    run_id = np.cumsum(change) - 1
    run_start_positions = np.nonzero(change)[0]
    run_start_for_t = run_start_positions[run_id]
    time_in_stage = np.arange(n) - run_start_for_t  # 0-indexed

    nonwake = stage != 0
    time_since_onset = np.full(n, -1, dtype=np.int64)
    if nonwake.any():
        onset_idx = int(np.argmax(nonwake))
        time_since_onset[onset_idx:] = np.arange(n - onset_idx)
    return time_in_stage, time_since_onset


def compute_sleep_period_mask(stage):
    n = len(stage)
    nonwake = stage != 0
    mask = np.zeros(n, dtype=bool)
    if nonwake.any():
        first = int(np.argmax(nonwake))
        last = n - 1 - int(np.argmax(nonwake[::-1]))
        mask[first:last + 1] = True
    return mask


def time_in_stage_bin(time_in_stage):
    return np.digitize(time_in_stage, TIME_IN_STAGE_EDGES)


def time_since_onset_bin(time_since_onset):
    # -1 ("not yet asleep") stays -1; else floor(epochs / 60)
    out = np.full(len(time_since_onset), -1, dtype=np.int64)
    asleep = time_since_onset >= 0
    out[asleep] = time_since_onset[asleep] // ONSET_BIN_EPOCHS
    return out


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def load_fold_splits():
    with open(FOLD_PATH) as f:
        d = json.load(f)
    out = {}
    for fold_key, splits in d.items():
        out[fold_key] = {
            split: {fname[: -len(".hdf5")] for fname in files}
            for split, files in splits.items()
        }
    return out


def build_fold_lookups(fold_splits, subj_to_idx):
    """Precomputes, per fold, boolean lookup arrays of length n_subjects
    (indexed by subject_idx) -- avoids repeated np.isin() over string
    subject ids inside the hot evaluation loop."""
    n = len(subj_to_idx)
    lookups = {}
    for fold_key, splits in fold_splits.items():
        train_bool = np.zeros(n, dtype=bool)
        test_bool = np.zeros(n, dtype=bool)
        for subj in splits["train"]:
            train_bool[subj_to_idx[subj]] = True
        for subj in splits["test"]:
            test_bool[subj_to_idx[subj]] = True
        lookups[fold_key] = dict(train=train_bool, test=test_bool)
    return lookups


def load_all_subjects():
    subjects = {}
    for f in sorted(glob.glob(f"{TARGETS_DIR}/*.npz")):
        subj = os.path.basename(f)[: -len(".npz")]
        d = np.load(f)
        stage = d["stage"]
        time_in_stage, time_since_onset = compute_features(stage)
        sleep_period_mask = compute_sleep_period_mask(stage)
        events = {}
        for e in EVENT_NAMES:
            events[e] = {
                "in_event_now": d[f"{e}__in_event_now"],
                "onset_epochs": d[f"{e}__onset_epochs"],
                "onset_censored": d[f"{e}__onset_censored"],
                "duration_epochs": d[f"{e}__duration_epochs"],
                "duration_censored": d[f"{e}__duration_censored"],
                "remaining_epochs": d[f"{e}__remaining_epochs"],
                "remaining_censored": d[f"{e}__remaining_censored"],
            }
        subjects[subj] = dict(
            stage=stage, time_in_stage=time_in_stage, time_since_onset=time_since_onset,
            sleep_period_mask=sleep_period_mask, events=events,
        )
    return subjects


# --------------------------------------------------------------------------
# Flat table assembly for one (event, target_type)
# --------------------------------------------------------------------------

def build_flat_table(subjects, event, target_type, subj_to_idx):
    """Returns a dict of equal-length 1D arrays pooled over ALL subjects:
    subject_idx (int, see subj_to_idx), value, valid, stage,
    time_in_stage_bin, time_since_onset_bin, sleep_period_mask. `valid`
    encodes the target's own censoring rule."""
    subj_idxs, values, valid, stages = [], [], [], []
    tis_bins, tso_bins, sleep_masks = [], [], []

    for subj, data in subjects.items():
        ev = data["events"][event]
        n = len(data["stage"])
        if target_type == "onset_epochs":
            v = ev["onset_epochs"]
            ok = (ev["in_event_now"] == 0) & (ev["onset_censored"] == 0)
        elif target_type == "duration_epochs":
            v = ev["duration_epochs"]
            ok = (ev["in_event_now"] == 0) & (ev["onset_censored"] == 0) & (ev["duration_censored"] == 0) & ~np.isnan(v)
        elif target_type == "remaining_epochs":
            v = ev["remaining_epochs"]
            ok = (ev["in_event_now"] == 1) & (ev["remaining_censored"] == 0) & ~np.isnan(v)
        else:
            raise ValueError(target_type)

        subj_idxs.append(np.full(n, subj_to_idx[subj], dtype=np.int32))
        values.append(v)
        valid.append(ok)
        stages.append(data["stage"])
        tis_bins.append(time_in_stage_bin(data["time_in_stage"]))
        tso_bins.append(time_since_onset_bin(data["time_since_onset"]))
        sleep_masks.append(data["sleep_period_mask"])

    return dict(
        subject_idx=np.concatenate(subj_idxs),
        value=np.concatenate(values),
        valid=np.concatenate(valid),
        stage=np.concatenate(stages),
        time_in_stage_bin=np.concatenate(tis_bins),
        time_since_onset_bin=np.concatenate(tso_bins),
        sleep_period_mask=np.concatenate(sleep_masks),
    )


# --------------------------------------------------------------------------
# Baseline fit/predict
# --------------------------------------------------------------------------

def strategy_keys(table, strategy):
    if strategy == "global":
        return np.zeros(len(table["value"]), dtype=np.int64)
    if strategy == "by_stage":
        return table["stage"]
    if strategy == "by_stage_x_time_in_stage":
        return table["stage"].astype(np.int64) * 10 + table["time_in_stage_bin"]
    if strategy == "by_time_since_onset":
        return table["time_since_onset_bin"]
    raise ValueError(strategy)


def fit_predict(train_keys, train_values, test_keys, stat):
    agg = "mean" if stat == "mean" else "median"
    global_stat = float(getattr(np, agg)(train_values))
    if len(np.unique(train_keys)) <= 1:
        return np.full(len(test_keys), global_stat), global_stat
    s = pd.Series(train_values)
    lookup = s.groupby(train_keys).agg(agg)
    preds = lookup.reindex(test_keys).to_numpy()
    preds = np.where(np.isnan(preds), global_stat, preds)
    return preds, global_stat


def fit_predict_proba(train_keys, train_labels, test_keys):
    """Train-set fraction of 'yes' (label==1) within each key's bin."""
    global_rate = float(np.mean(train_labels))
    s = pd.Series(train_labels.astype(np.float64))
    lookup = s.groupby(train_keys).mean()
    preds = lookup.reindex(test_keys).to_numpy()
    preds = np.where(np.isnan(preds), global_rate, preds)
    return preds


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def regression_metrics(y_true_epochs, y_pred_epochs):
    y_true = y_true_epochs * EPOCH_MIN
    y_pred = y_pred_epochs * EPOCH_MIN
    err = y_true - y_pred
    mse = float(np.mean(err ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return dict(mse=mse, rmse=rmse, mae=mae, r2=r2)


def mean_sd(values):
    arr = np.array(values, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr))


# --------------------------------------------------------------------------
# Main evaluation
# --------------------------------------------------------------------------

def run_regression_eval(subjects, fold_splits):
    """Returns:
      results[event][target_type][strategy][stat][window] = list of 5 fold-dicts
      excluded_counts[event][target_type] = (n_excluded, n_total)
    """
    subj_to_idx = {subj: i for i, subj in enumerate(subjects)}
    fold_lookups = build_fold_lookups(fold_splits, subj_to_idx)

    results = {}
    excluded_counts = {}

    for event in EVENT_NAMES:
        results[event] = {}
        excluded_counts[event] = {}
        for target_type in TARGET_TYPES:
            table = build_flat_table(subjects, event, target_type, subj_to_idx)
            n_total = len(table["value"])
            n_excluded = int(np.sum(~table["valid"]))
            excluded_counts[event][target_type] = (n_excluded, n_total)

            results[event][target_type] = {
                strat: {stat: {"whole": [], "sleep": []} for stat in ["mean", "median"]}
                for strat in BASELINE_STRATEGIES
            }

            for fold_key in sorted(fold_splits):
                is_train = fold_lookups[fold_key]["train"][table["subject_idx"]]
                is_test = fold_lookups[fold_key]["test"][table["subject_idx"]]

                train_mask = table["valid"] & is_train
                test_mask_whole = table["valid"] & is_test
                test_mask_sleep = test_mask_whole & table["sleep_period_mask"]

                train_values = table["value"][train_mask]

                for strategy in BASELINE_STRATEGIES:
                    keys = strategy_keys(table, strategy)
                    train_keys = keys[train_mask]

                    for stat in ["mean", "median"]:
                        for window, test_mask in [("whole", test_mask_whole), ("sleep", test_mask_sleep)]:
                            test_keys = keys[test_mask]
                            y_true = table["value"][test_mask]
                            y_pred, _ = fit_predict(train_keys, train_values, test_keys, stat)
                            metrics = regression_metrics(y_true, y_pred)
                            metrics["n"] = int(np.sum(test_mask))
                            results[event][target_type][strategy][stat][window].append(metrics)

    return results, excluded_counts


def run_stable_classification_eval(subjects, fold_splits):
    """AUROC/AUPRC for 'will stable sleep start within H epochs', H in
    STABLE_HORIZONS, over epochs with stable.in_event_now==0 (censored
    onsets count as label 0 = "no"). Baselines 2-4 only."""
    event = "stable"
    subj_to_idx = {subj: i for i, subj in enumerate(subjects)}
    fold_lookups = build_fold_lookups(fold_splits, subj_to_idx)
    table = build_flat_table_for_classification(subjects, event, subj_to_idx)

    out = {h: {strat: [] for strat in ["by_stage", "by_stage_x_time_in_stage", "by_time_since_onset"]}
           for h in STABLE_HORIZONS}

    for fold_key in sorted(fold_splits):
        is_train = fold_lookups[fold_key]["train"][table["subject_idx"]]
        is_test = fold_lookups[fold_key]["test"][table["subject_idx"]]

        for horizon in STABLE_HORIZONS:
            # label=1 if onset_epochs <= horizon AND not censored; censored -> 0
            label = (table["onset_censored"] == 0) & (table["onset_epochs"] <= horizon)
            label = label.astype(np.int64)

            train_mask = table["in_event_now_is_0"] & is_train
            test_mask = table["in_event_now_is_0"] & is_test

            for strategy in ["by_stage", "by_stage_x_time_in_stage", "by_time_since_onset"]:
                keys = strategy_keys(table, strategy)
                train_keys = keys[train_mask]
                train_labels = label[train_mask]
                test_keys = keys[test_mask]
                test_labels = label[test_mask]

                proba = fit_predict_proba(train_keys, train_labels, test_keys)

                if len(np.unique(test_labels)) < 2:
                    auroc, auprc = float("nan"), float("nan")
                else:
                    auroc = float(roc_auc_score(test_labels, proba))
                    auprc = float(average_precision_score(test_labels, proba))
                out[horizon][strategy].append(dict(auroc=auroc, auprc=auprc, n=int(np.sum(test_mask))))

    return out


def build_flat_table_for_classification(subjects, event, subj_to_idx):
    subj_idxs, onset_epochs, onset_censored, in_event_now = [], [], [], []
    stages, tis_bins, tso_bins = [], [], []
    for subj, data in subjects.items():
        ev = data["events"][event]
        n = len(data["stage"])
        subj_idxs.append(np.full(n, subj_to_idx[subj], dtype=np.int32))
        onset_epochs.append(ev["onset_epochs"])
        onset_censored.append(ev["onset_censored"])
        in_event_now.append(ev["in_event_now"])
        stages.append(data["stage"])
        tis_bins.append(time_in_stage_bin(data["time_in_stage"]))
        tso_bins.append(time_since_onset_bin(data["time_since_onset"]))
    return dict(
        subject_idx=np.concatenate(subj_idxs),
        onset_epochs=np.concatenate(onset_epochs),
        onset_censored=np.concatenate(onset_censored),
        in_event_now_is_0=(np.concatenate(in_event_now) == 0),
        stage=np.concatenate(stages),
        time_in_stage_bin=np.concatenate(tis_bins),
        time_since_onset_bin=np.concatenate(tso_bins),
    )


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

STRATEGY_LABEL = {
    "global": "global",
    "by_stage": "by stage",
    "by_stage_x_time_in_stage": "by stage x time-in-stage bin",
    "by_time_since_onset": "by time-since-onset bin",
}
TARGET_LABEL = {
    "onset_epochs": "onset_epochs",
    "duration_epochs": "duration_epochs",
    "remaining_epochs": "remaining_epochs",
}


def fmt_mean_sd(values, fmt="{:.2f}"):
    m, sd = mean_sd(values)
    return f"{fmt.format(m)} +/- {fmt.format(sd)}"


def write_report(results, excluded_counts, stable_clf, n_subjects, out_dir, out_path,
                  version_label=TARGETS_VERSION_LABEL, extra_note=None):
    lines = []
    lines.append(f"# Forecasting baselines -- MESA (no models)\n")
    lines.append(f"{n_subjects} subjects, targets {version_label}, fold5_v1.\n")
    if extra_note:
        lines.append(extra_note + "\n")
    lines.append("Metrics are in minutes. Each cell is mean +/- SD over the 5 folds "
                  "(fit on fold TRAIN subjects, scored on fold TEST subjects).\n")

    lines.append("## Censoring exclusions\n")
    lines.append("| Event | Target | Excluded epochs | Total epochs | Excluded frac |")
    lines.append("|---|---|---|---|---|")
    for event in EVENT_NAMES:
        for target_type in TARGET_TYPES:
            n_ex, n_tot = excluded_counts[event][target_type]
            lines.append(f"| {event} | {TARGET_LABEL[target_type]} | {n_ex} | {n_tot} | {n_ex / n_tot:.3f} |")
    lines.append("")

    for event in EVENT_NAMES:
        for target_type in TARGET_TYPES:
            lines.append(f"## {event} -- {TARGET_LABEL[target_type]}\n")
            lines.append("| Baseline | Stat | MAE whole | MAE sleep | RMSE whole | RMSE sleep | R2 whole | R2 sleep |")
            lines.append("|---|---|---|---|---|---|---|---|")
            for strategy in BASELINE_STRATEGIES:
                for stat in ["mean", "median"]:
                    cell = results[event][target_type][strategy][stat]
                    mae_w = fmt_mean_sd([m["mae"] for m in cell["whole"]])
                    mae_s = fmt_mean_sd([m["mae"] for m in cell["sleep"]])
                    rmse_w = fmt_mean_sd([m["rmse"] for m in cell["whole"]])
                    rmse_s = fmt_mean_sd([m["rmse"] for m in cell["sleep"]])
                    r2_w = fmt_mean_sd([m["r2"] for m in cell["whole"]], fmt="{:.3f}")
                    r2_s = fmt_mean_sd([m["r2"] for m in cell["sleep"]], fmt="{:.3f}")
                    lines.append(f"| {STRATEGY_LABEL[strategy]} | {stat} | {mae_w} | {mae_s} | "
                                 f"{rmse_w} | {rmse_s} | {r2_w} | {r2_s} |")
            lines.append("")

    lines.append("## Stable sleep, yes/no onset-within-horizon (baselines 2-4 only)\n")
    lines.append("Label: onset_epochs <= horizon over epochs with in_event_now=0; "
                  "censored onsets count as 'no'. Score = train-set fraction of 'yes' in the bin.\n")
    lines.append("| Horizon (epochs / s) | Baseline | AUROC | AUPRC |")
    lines.append("|---|---|---|---|")
    for horizon in STABLE_HORIZONS:
        for strategy in ["by_stage", "by_stage_x_time_in_stage", "by_time_since_onset"]:
            cell = stable_clf[horizon][strategy]
            auroc = fmt_mean_sd([c["auroc"] for c in cell], fmt="{:.3f}")
            auprc = fmt_mean_sd([c["auprc"] for c in cell], fmt="{:.3f}")
            lines.append(f"| {horizon} / {horizon * 30} | {STRATEGY_LABEL[strategy]} | {auroc} | {auprc} |")

    os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {out_path}")


def main():
    global TARGETS_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets_dir", default=TARGETS_DIR)
    parser.add_argument("--out_dir", default=OUT_DIR)
    parser.add_argument("--version_label", default=TARGETS_VERSION_LABEL)
    parser.add_argument("--note", default=None,
                         help="Extra one-line note to print at the top of RESULTS.md.")
    args = parser.parse_args()

    TARGETS_DIR = args.targets_dir
    out_path = os.path.join(args.out_dir, "RESULTS.md")

    fold_splits = load_fold_splits()
    subjects = load_all_subjects()
    print(f"Loaded {len(subjects)} subjects from {TARGETS_DIR}")

    results, excluded_counts = run_regression_eval(subjects, fold_splits)
    stable_clf = run_stable_classification_eval(subjects, fold_splits)
    write_report(results, excluded_counts, stable_clf, len(subjects),
                 args.out_dir, out_path, args.version_label, args.note)


if __name__ == "__main__":
    main()
