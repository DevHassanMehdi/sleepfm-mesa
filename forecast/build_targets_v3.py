"""Targets v3: same event config as v2 (forecast/targets_v3.yaml is an
exact copy), but the stage array is built BY TIME against the causal EEG
file's own epoch count, instead of by ROW ORDER against the label file's
row count (v1/v2's build_targets.read_label_csv()).

Why: the Step-4 full-run verification found 3 MESA label files
(mesa-sleep-2292, mesa-sleep-3013, mesa-sleep-4816) with one or two rows
missing mid-recording -- Start/Stop still advance continuously through the
gap (e.g. ...Stop=16770.0 then next row Start=16800.0, a 30s window with
no row at all), but the row itself is absent. Building the stage array by
ROW ORDER (v1/v2) means every row after such a gap is silently shifted by
one epoch against the EEG signal -- wrong from that point to the end of
the recording -- and a bout can wrongly join across the gap.

v3 instead assigns each label row to epoch index round(Start/30) and fills
any epoch with no row -- the gap itself, for those 3 subjects, AND the
causal EEG's extra trailing epoch(s) beyond the last labeled row, for the
other 85 subjects found in Step 4 -- with Unscored (-1). Unscored already
ends/excludes bouts in build_targets_for_stages() (unchanged, reused as-is
from build_targets.py), so no changes were needed there.

v1/v2 and their code are completely untouched; this is a new, separate
stage-array builder.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

import h5py
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(__file__))
from build_targets import (  # noqa: E402
    CANONICAL_CODE, MESA_STAGE_CODE_MAP, MOODY_STAGE_CODE_MAP,
    build_targets_for_stages, load_config, get_git_commit, REPO_ROOT,
)

EEG_CAUSAL_DIR = "/scratch/project_2019517/forecast/eeg_causal/mesa/v1"
EPOCH_SECONDS = 30
EEG_FS = 128
TARGET_SAMPLES_PER_EPOCH = EEG_FS * EPOCH_SECONDS  # 3840

NOTE_88_SUBJECTS = (
    "v3 fix for the 88-subject label/EEG misalignment found in the Step 4 "
    "causal-EEG full run: 85 subjects' EDF recordings run ~30s past their "
    "last labeled epoch (extra trailing epoch(s) in the causal EEG with no "
    "label row); 3 subjects (mesa-sleep-2292, mesa-sleep-3013, "
    "mesa-sleep-4816) have 1-2 label rows missing mid-recording (Start/Stop "
    "advance through the gap but the row is absent). v1/v2 built the stage "
    "array by ROW ORDER, which for the 3 gap subjects shifts every "
    "post-gap row by one epoch against the EEG and lets bouts wrongly join "
    "across the gap. v3 builds the stage array BY TIME (epoch = "
    "round(Start/30)) against the causal EEG file's own epoch count "
    "(samples // 3840) instead, filling any epoch with no label row -- "
    "the gap itself, or a trailing extra epoch -- with Unscored (-1), "
    "which already ends/excludes bouts. v1 and v2 themselves are untouched."
)


def build_stage_array_by_time(label_path, stage_code_map, target_length):
    """Returns (stages, n_out_of_range) where stages is a 1D int8 array of
    length target_length, CANONICAL_CODE["Unscored"] (-1) by default, with
    each label row placed at epoch round(Start/30)."""
    df = pd.read_csv(label_path)
    stages = np.full(target_length, CANONICAL_CODE["Unscored"], dtype=np.int8)
    epoch_idx = np.round(df["Start"].to_numpy() / EPOCH_SECONDS).astype(np.int64)
    raw_codes = df["StageNumber"].to_numpy()

    n_out_of_range = 0
    for i, code in zip(epoch_idx, raw_codes):
        if 0 <= i < target_length:
            code = int(code)
            if code not in stage_code_map:
                raise ValueError(f"{label_path}: unmapped StageNumber {code}")
            stages[i] = CANONICAL_CODE[stage_code_map[code]]
        else:
            n_out_of_range += 1
    return stages, n_out_of_range


def get_eeg_epoch_count(subject_id, eeg_dir):
    path = os.path.join(eeg_dir, f"{subject_id}.hdf5")
    with h5py.File(path, "r") as hdf:
        n_samples = hdf["EEG1"].shape[0]
    return n_samples // TARGET_SAMPLES_PER_EPOCH


def process_subject(label_path, stage_code_map, events_config, out_dir, eeg_dir):
    subject_id = os.path.basename(label_path)[: -len(".csv")]
    target_length = get_eeg_epoch_count(subject_id, eeg_dir)
    stages, n_out_of_range = build_stage_array_by_time(label_path, stage_code_map, target_length)
    targets = build_targets_for_stages(stages, events_config)

    out_path = os.path.join(out_dir, f"{subject_id}.npz")
    arrays = {"stage": stages}
    for event_name, fields in targets.items():
        for field_name, arr in fields.items():
            arrays[f"{event_name}__{field_name}"] = arr
    np.savez_compressed(out_path, **arrays)
    return subject_id, target_length, n_out_of_range


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["mesa"], default="mesa")
    parser.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "targets_v3.yaml"))
    parser.add_argument("--labels_dir", default="/scratch/project_2019517/sleepfm-data/mesa/labels")
    parser.add_argument("--eeg_dir", default=EEG_CAUSAL_DIR)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    stage_code_map = MESA_STAGE_CODE_MAP
    config = load_config(args.config)
    events_config = config["events"]

    os.makedirs(args.out_dir, exist_ok=True)

    label_files = sorted(glob.glob(os.path.join(args.labels_dir, "*.csv")))
    if args.limit is not None:
        label_files = label_files[: args.limit]

    t0 = time.time()
    processed = []
    out_of_range_subjects = []
    for lp in label_files:
        subject_id, n_epochs, n_oor = process_subject(lp, stage_code_map, events_config, args.out_dir, args.eeg_dir)
        processed.append((subject_id, n_epochs))
        if n_oor:
            out_of_range_subjects.append((subject_id, n_oor))
    dt = time.time() - t0

    manifest = dict(
        config=config,
        config_path=os.path.relpath(args.config, REPO_ROOT),
        dataset=args.dataset,
        labels_dir=args.labels_dir,
        eeg_dir=args.eeg_dir,
        stage_code_map=stage_code_map,
        git_commit=get_git_commit(),
        subject_count=len(processed),
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
        elapsed_seconds=dt,
        stage_array_construction="by time (epoch = round(Start/30)) against the causal EEG file's epoch count, Unscored(-1) fill -- see build_targets_v3.py docstring",
        note_88_subjects=NOTE_88_SUBJECTS,
        out_of_range_label_rows=out_of_range_subjects,
        gate1_decision=(
            "StageNumber authoritative over StageName. MESA code 3 covers "
            "both 'Stage 3 sleep' (149577 rows) and 'Stage 4 sleep' (210 "
            "rows) -> both map to N3 (R&K Stage 3/4 merged into AASM N3)."
        ),
    )
    with open(os.path.join(args.out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, default=str)

    print(f"Processed {len(processed)} subjects in {dt:.1f}s -> {args.out_dir}")
    if out_of_range_subjects:
        print(f"WARNING: {len(out_of_range_subjects)} subjects had label rows "
              f"pointing past the causal EEG's epoch count: {out_of_range_subjects}")


if __name__ == "__main__":
    main()
