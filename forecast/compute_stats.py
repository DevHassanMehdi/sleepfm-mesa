"""Computes results/STATS.md-style statistics over the full MESA target
run (/scratch/project_2019517/forecast/targets/mesa/v1/), plus a
sensitivity report over min_bout_epochs. Read-only against the target
.npz files; writes only STATS.md. No GPU.
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from build_targets import build_targets_for_stages, load_config, MESA_STAGE_CODE_MAP, read_label_csv  # noqa: E402

TARGETS_DIR = "/scratch/project_2019517/forecast/targets/mesa/v1"
FOLD_PATH = "/users/hamehd/projects/sleepfm-mesa/sleepfm/configs/dataset_split_fold5_v1.json"
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "targets_v1.yaml")
LABELS_DIR = "/scratch/project_2019517/sleepfm-data/mesa/labels"
EPOCH_SECONDS = 30
OUT_PATH = os.path.join(TARGETS_DIR, "STATS.md")

EVENT_NAMES = ["stable", "deep", "rem", "light", "wake"]


def epochs_to_min(x):
    return np.asarray(x, dtype=np.float64) * EPOCH_SECONDS / 60.0


def pct(x, q):
    return float(np.percentile(x, q)) if len(x) else float("nan")


def iqr_str(x):
    if len(x) == 0:
        return "n/a"
    q1, q3 = np.percentile(x, [25, 75])
    return f"{q1:.1f}-{q3:.1f}"


def load_fold_membership():
    d = json.load(open(FOLD_PATH))
    subj_to_fold = {}
    for fold_key, splits in d.items():
        for fname in splits["test"]:
            subj = fname[: -len(".hdf5")]
            subj_to_fold[subj] = fold_key
    return subj_to_fold


def collect_event_data(npz_files):
    """Returns per-event pooled arrays across all given subjects, plus
    per-subject bout counts."""
    data = {e: dict(onset_all=[], onset_not_in_event=[], duration=[],
                     onset_censored=[], in_event_now=[], remaining=[],
                     remaining_censored=[], bouts_per_subject=[])
            for e in EVENT_NAMES}

    for f in npz_files:
        d = np.load(f)
        for e in EVENT_NAMES:
            onset = d[f"{e}__onset_epochs"]
            onset_cens = d[f"{e}__onset_censored"]
            dur = d[f"{e}__duration_epochs"]
            in_now = d[f"{e}__in_event_now"]
            rem = d[f"{e}__remaining_epochs"]
            rem_cens = d[f"{e}__remaining_censored"]

            data[e]["onset_all"].append(onset[onset_cens == 0])
            data[e]["onset_not_in_event"].append(onset[(onset_cens == 0) & (in_now == 0)])
            valid_dur = ~np.isnan(dur)
            data[e]["duration"].append(dur[valid_dur & (d[f"{e}__duration_censored"] == 0)])
            data[e]["onset_censored"].append(onset_cens)
            data[e]["in_event_now"].append(in_now)
            data[e]["remaining"].append(rem[in_now == 1])
            data[e]["remaining_censored"].append(rem_cens[in_now == 1])

            # bout count: transitions 0->1 in in_event_now
            starts = np.sum((in_now[1:] == 1) & (in_now[:-1] == 0)) + (1 if len(in_now) and in_now[0] == 1 else 0)
            data[e]["bouts_per_subject"].append(int(starts))

    return data


def summarize(data, subject_count, label):
    lines = []
    lines.append(f"### {label} ({subject_count} subjects)\n")
    lines.append("| Event | Censored onset frac | Onset median (min) | Onset IQR (min) | "
                  "Onset 90th (min) | Onset 99th (min) | Onset max (min) | "
                  "Dur median (min) | Dur IQR (min) | Dur 90th (min) | Dur max (min) | "
                  "Bouts/subj median | Bouts/subj range | In-event-now frac |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")

    for e in EVENT_NAMES:
        onset_censored_all = np.concatenate(data[e]["onset_censored"])
        cens_frac = float(np.mean(onset_censored_all))

        onset_not_in_event = np.concatenate(data[e]["onset_not_in_event"]) if data[e]["onset_not_in_event"] else np.array([])
        onset_min = epochs_to_min(onset_not_in_event)

        dur = np.concatenate(data[e]["duration"]) if data[e]["duration"] else np.array([])
        dur_min = epochs_to_min(dur)

        in_event_now_all = np.concatenate(data[e]["in_event_now"])
        in_event_frac = float(np.mean(in_event_now_all))

        bouts = np.array(data[e]["bouts_per_subject"])

        lines.append(
            f"| {e} | {cens_frac:.3f} | {pct(onset_min,50):.1f} | {iqr_str(onset_min)} | "
            f"{pct(onset_min,90):.1f} | {pct(onset_min,99):.1f} | {(onset_min.max() if len(onset_min) else float('nan')):.1f} | "
            f"{pct(dur_min,50):.1f} | {iqr_str(dur_min)} | {pct(dur_min,90):.1f} | "
            f"{(dur_min.max() if len(dur_min) else float('nan')):.1f} | "
            f"{np.median(bouts):.1f} | {bouts.min()}-{bouts.max()} | {in_event_frac:.3f} |"
        )
    return "\n".join(lines)


def summarize_onset_all_epochs(data, label):
    lines = []
    lines.append(f"### {label}: onset time over ALL epochs (including epochs already in_event_now=1)\n")
    lines.append("| Event | Censored onset frac | Onset median (min) | Onset IQR (min) | Onset 90th (min) | Onset 99th (min) | Onset max (min) |")
    lines.append("|---|---|---|---|---|---|---|")
    for e in EVENT_NAMES:
        onset_censored_all = np.concatenate(data[e]["onset_censored"])
        cens_frac = float(np.mean(onset_censored_all))
        onset_all = np.concatenate(data[e]["onset_all"]) if data[e]["onset_all"] else np.array([])
        onset_min = epochs_to_min(onset_all)
        lines.append(
            f"| {e} | {cens_frac:.3f} | {pct(onset_min,50):.1f} | {iqr_str(onset_min)} | "
            f"{pct(onset_min,90):.1f} | {pct(onset_min,99):.1f} | {(onset_min.max() if len(onset_min) else float('nan')):.1f} |"
        )
    return "\n".join(lines)


def summarize_remaining(data, label):
    lines = []
    lines.append(f"### {label}: remaining_epochs, over epochs with in_event_now=1\n")
    lines.append("| Event | Remaining median (min) | Remaining IQR (min) | Remaining 90th (min) | Censored frac |")
    lines.append("|---|---|---|---|---|")
    for e in EVENT_NAMES:
        rem = np.concatenate(data[e]["remaining"]) if data[e]["remaining"] else np.array([])
        rem_cens = np.concatenate(data[e]["remaining_censored"]) if data[e]["remaining_censored"] else np.array([])
        rem_min = epochs_to_min(rem)
        cens_frac = float(np.mean(rem_cens)) if len(rem_cens) else float("nan")
        lines.append(
            f"| {e} | {pct(rem_min,50):.1f} | {iqr_str(rem_min)} | {pct(rem_min,90):.1f} | {cens_frac:.3f} |"
        )
    return "\n".join(lines)


def sensitivity_report():
    config = load_config(CONFIG_PATH)
    label_files = sorted(glob.glob(f"{LABELS_DIR}/*.csv"))

    sweep = {
        "deep": [1, 2, 4], "rem": [1, 2, 4], "light": [1, 2, 4], "wake": [1, 2, 4],
        "stable": [4, 6, 8],
    }
    base_events = config["events"]

    # bouts-per-subject counts, per event, per min_bout value
    counts = {e: {m: [] for m in sweep[e]} for e in sweep}

    for lp in label_files:
        stages = read_label_csv(lp, MESA_STAGE_CODE_MAP)
        for e, min_bout_values in sweep.items():
            for m in min_bout_values:
                cfg = {e: {"stages": base_events[e]["stages"], "min_bout_epochs": m}}
                out = build_targets_for_stages(stages, cfg)[e]
                in_now = out["in_event_now"]
                starts = int(np.sum((in_now[1:] == 1) & (in_now[:-1] == 0))) + (1 if len(in_now) and in_now[0] == 1 else 0)
                counts[e][m].append(starts)

    lines = []
    lines.append("### Sensitivity: qualifying bouts per subject, by min_bout_epochs\n")
    lines.append("| Event | min_bout_epochs | Bouts/subject median | Bouts/subject range | Total bouts (2056 subjects) |")
    lines.append("|---|---|---|---|---|")
    for e in sweep:
        for m in sweep[e]:
            c = np.array(counts[e][m])
            lines.append(f"| {e} | {m} | {np.median(c):.1f} | {c.min()}-{c.max()} | {c.sum()} |")
    return "\n".join(lines)


def main():
    npz_files = sorted(glob.glob(f"{TARGETS_DIR}/*.npz"))
    print(f"Found {len(npz_files)} target files")

    subj_to_fold = load_fold_membership()

    all_data = collect_event_data(npz_files)

    by_fold_files = {}
    for f in npz_files:
        subj = os.path.basename(f)[: -len(".npz")]
        fold = subj_to_fold.get(subj)
        by_fold_files.setdefault(fold, []).append(f)

    report = []
    report.append("# Forecasting targets v1 -- MESA statistics\n")
    report.append(f"2056 subjects, all 5 fold5_v1 test sets accounted for "
                   f"({', '.join(f'{k}: {len(v)}' for k, v in sorted(by_fold_files.items()))}).\n")
    report.append("Onset/duration median/IQR/percentiles are computed over **non-censored** "
                   "values only (censored onset_epochs/duration_epochs are right-censored lower "
                   "bounds, not observed onset/duration values -- including them would bias the "
                   "distribution). The censored fraction itself is reported separately and is "
                   "computed over ALL epochs.\n")

    report.append(summarize(all_data, len(npz_files), "All subjects -- onset over epochs with in_event_now=0 only"))
    report.append("")
    report.append(summarize_onset_all_epochs(all_data, "All subjects"))
    report.append("")
    report.append(summarize_remaining(all_data, "All subjects"))
    report.append("")

    report.append("## Per fold (fold5_v1 test sets)\n")
    for fold_key in sorted(by_fold_files, key=lambda k: (k is None, k)):
        files = by_fold_files[fold_key]
        fold_data = collect_event_data(files)
        label = fold_key if fold_key else "UNASSIGNED"
        report.append(summarize(fold_data, len(files), f"{label} -- onset over epochs with in_event_now=0 only"))
        report.append("")

    report.append("## Sensitivity (report only, no extra target files written)\n")
    report.append(sensitivity_report())

    with open(OUT_PATH, "w") as f:
        f.write("\n".join(report) + "\n")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
