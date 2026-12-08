"""Build sleep-event forecasting targets from hypnograms only (no signals,
no models, no GPU). See forecast/targets_v1.yaml for the config format and
the Gate 1 stage-code-mapping decision this module implements.

Canonical per-epoch stage codes stored in every output .npz's "stage" array
and used internally by build_targets_for_stages():
    -1 = Unscored   0 = Wake   1 = N1   2 = N2   3 = N3   4 = REM

Decision point t is the end of epoch t (0-indexed, t in [0, N-1] for an
N-epoch recording). History is epochs <= t; in_event_now, onset_epochs,
duration_epochs etc. are computed looking forward from t and must never be
used as a model input themselves (in_event_now is for analysis only).
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np
import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CANONICAL_CODE = {"Unscored": -1, "Wake": 0, "N1": 1, "N2": 2, "N3": 3, "REM": 4}

# Raw StageNumber -> canonical stage name, per the Gate 1 decision
# (StageNumber is authoritative; MESA's code 3 covers both "Stage 3 sleep"
# and "Stage 4 sleep", R&K Stage 3/4 both merged into AASM N3).
MESA_STAGE_CODE_MAP = {0: "Wake", 1: "N1", 2: "N2", 3: "N3", 4: "REM"}
MOODY_STAGE_CODE_MAP = {-1: "Unscored", 0: "Wake", 1: "N1", 2: "N2", 3: "N3", 4: "REM"}


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def read_label_csv(path, stage_code_map):
    """Reads a Start,Stop,StageName,StageNumber label CSV (one row per
    30s epoch, in order) and returns a 1D int array of canonical stage
    codes, using the raw StageNumber column (authoritative, see module
    docstring) mapped through stage_code_map -> CANONICAL_CODE."""
    codes = []
    with open(path) as f:
        r = csv.DictReader(f)
        for row in r:
            raw = int(row["StageNumber"])
            if raw not in stage_code_map:
                raise ValueError(f"{path}: unmapped StageNumber {raw}")
            codes.append(CANONICAL_CODE[stage_code_map[raw]])
    return np.array(codes, dtype=np.int8)


def build_targets_for_stages(stages, events_config):
    """Pure function: stages is a 1D int array of canonical stage codes
    (see module docstring); events_config is the "events" dict from
    targets_v1.yaml (event_name -> {stages: [names], min_bout_epochs: int}).

    Returns {event_name: {"in_event_now": int8[N], "onset_epochs": float64[N],
    "onset_censored": int8[N], "duration_epochs": float64[N],
    "duration_censored": float64[N], "remaining_epochs": float64[N],
    "remaining_censored": float64[N]}}.

    When onset_censored[t] == 1 (no qualifying bout starts after t before
    the recording ends), duration_epochs[t] and duration_censored[t] are
    NaN -- "runs to the last epoch" doesn't apply to a bout that doesn't
    exist.

    remaining_epochs[t]/remaining_censored[t] describe the CURRENT bout (the
    one containing t, i.e. only defined where in_event_now[t]==1), unlike
    onset/duration which always describe the NEXT bout even when t is
    already inside one. remaining_epochs[t] = bout_end - t (0 at the bout's
    last epoch); NaN where in_event_now[t]==0. remaining_censored[t] = 1 if
    that bout runs to the recording's last epoch, else 0 (0, not NaN, when
    in_event_now[t]==0 too -- there's no ambiguity to flag when there's no
    current bout at all).
    """
    stages = np.asarray(stages)
    n = len(stages)
    out = {}

    for event_name, spec in events_config.items():
        event_codes = {CANONICAL_CODE[s] for s in spec["stages"]}
        min_bout = int(spec["min_bout_epochs"])

        member = np.isin(stages, list(event_codes))

        # Maximal runs of consecutive True in `member`.
        bouts = []  # list of (start, end_inclusive, length), sorted by start
        t = 0
        while t < n:
            if member[t]:
                start = t
                while t < n and member[t]:
                    t += 1
                end = t - 1
                length = end - start + 1
                if length >= min_bout:
                    bouts.append((start, end, length))
            else:
                t += 1

        starts = [b[0] for b in bouts]

        in_event_now = np.zeros(n, dtype=np.int8)
        for start, end, _ in bouts:
            in_event_now[start:end + 1] = 1

        # remaining_epochs/remaining_censored describe the CURRENT bout (the
        # one containing t, when in_event_now[t]==1) -- unlike onset/duration,
        # which always describe the NEXT bout, even when t is already inside one.
        remaining_epochs = np.full(n, np.nan, dtype=np.float64)
        remaining_censored = np.zeros(n, dtype=np.float64)
        for start, end, _ in bouts:
            for tt in range(start, end + 1):
                remaining_epochs[tt] = end - tt
            if end == n - 1:
                remaining_censored[start:end + 1] = 1.0

        onset_epochs = np.zeros(n, dtype=np.float64)
        onset_censored = np.zeros(n, dtype=np.int8)
        duration_epochs = np.zeros(n, dtype=np.float64)
        duration_censored = np.zeros(n, dtype=np.float64)

        # bisect over `starts` for each t: first bout with start > t.
        import bisect
        for tt in range(n):
            idx = bisect.bisect_right(starts, tt)
            if idx < len(bouts):
                s, e, length = bouts[idx]
                onset_epochs[tt] = s - tt
                onset_censored[tt] = 0
                duration_epochs[tt] = length
                duration_censored[tt] = 1.0 if e == n - 1 else 0.0
            else:
                onset_epochs[tt] = n - tt
                onset_censored[tt] = 1
                duration_epochs[tt] = np.nan
                duration_censored[tt] = np.nan

        out[event_name] = dict(
            in_event_now=in_event_now,
            onset_epochs=onset_epochs,
            onset_censored=onset_censored,
            duration_epochs=duration_epochs,
            duration_censored=duration_censored,
            remaining_epochs=remaining_epochs,
            remaining_censored=remaining_censored,
        )

    return out


def get_git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return None


def process_subject(label_path, stage_code_map, events_config, out_dir):
    subject_id = os.path.basename(label_path)[: -len(".csv")]
    stages = read_label_csv(label_path, stage_code_map)
    targets = build_targets_for_stages(stages, events_config)

    out_path = os.path.join(out_dir, f"{subject_id}.npz")
    arrays = {"stage": stages}
    for event_name, fields in targets.items():
        for field_name, arr in fields.items():
            arrays[f"{event_name}__{field_name}"] = arr
    np.savez_compressed(out_path, **arrays)
    return subject_id, len(stages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["mesa", "moody"], required=True)
    parser.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "targets_v1.yaml"))
    parser.add_argument("--labels_dir", default=None,
                         help="Default: the dataset's standard labels dir.")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--limit", type=int, default=None,
                         help="Process only the first N subjects (sorted by filename), for spot checks.")
    args = parser.parse_args()

    labels_dir = args.labels_dir or {
        "mesa": "/scratch/project_2019517/sleepfm-data/mesa/labels",
        "moody": "/scratch/project_2019517/moody2026_pilot/labels_included",
    }[args.dataset]
    stage_code_map = {"mesa": MESA_STAGE_CODE_MAP, "moody": MOODY_STAGE_CODE_MAP}[args.dataset]

    config = load_config(args.config)
    events_config = config["events"]

    os.makedirs(args.out_dir, exist_ok=True)

    label_files = sorted(glob.glob(os.path.join(labels_dir, "*.csv")))
    if args.limit is not None:
        label_files = label_files[: args.limit]

    t0 = time.time()
    processed = []
    for lp in label_files:
        subject_id, n_epochs = process_subject(lp, stage_code_map, events_config, args.out_dir)
        processed.append((subject_id, n_epochs))
    dt = time.time() - t0

    manifest = dict(
        config=config,
        config_path=os.path.relpath(args.config, REPO_ROOT),
        dataset=args.dataset,
        labels_dir=labels_dir,
        stage_code_map=stage_code_map,
        git_commit=get_git_commit(),
        subject_count=len(processed),
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
        elapsed_seconds=dt,
        gate1_decision=(
            "StageNumber authoritative over StageName. MESA code 3 covers "
            "both 'Stage 3 sleep' (149577 rows) and 'Stage 4 sleep' (210 "
            "rows) -> both map to N3 (R&K Stage 3/4 merged into AASM N3)."
        ),
    )
    with open(os.path.join(args.out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, default=str)

    print(f"Processed {len(processed)} subjects in {dt:.1f}s -> {args.out_dir}")


if __name__ == "__main__":
    main()
