"""Run after forecast/run_causal_eeg_array.slurm's 42 tasks all finish.

1. Merges the 42 per-task manifest_task*.json fragments into one manifest.json.
2. Verifies: 2056 output files exist, every one's epoch count matches its
   label file (allowing at most one partial trailing epoch, same rule as
   the Step 2 test), no NaN/Inf in any channel, and reports total size.
3. Prints failures by subject id (missing file, epoch mismatch, NaN/Inf,
   or a recorded processing failure from a task's manifest fragment).

Read-only against the EDF/label data; writes only manifest.json (and prints
the report -- does not delete or move anything).
"""
import glob
import json
import os
import sys

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from build_causal_eeg import TARGET_SAMPLES_PER_EPOCH, CHANNELS  # noqa: E402

OUT_DIR = "/scratch/project_2019517/forecast/eeg_causal/mesa/v1"
LABELS_DIR = "/scratch/project_2019517/sleepfm-data/mesa/labels"
SUBJECT_LIST_PATH = os.path.join(os.path.dirname(__file__), "mesa_subjects.txt")


def merge_manifests():
    fragment_paths = sorted(glob.glob(os.path.join(OUT_DIR, "manifest_task*.json")))
    if not fragment_paths:
        print("No manifest_task*.json fragments found -- nothing to merge.")
        return None

    fragments = [json.load(open(p)) for p in fragment_paths]
    base = {k: v for k, v in fragments[0].items()
            if k not in ("subject_count", "failure_count", "failures", "timestamp", "elapsed_seconds")}

    all_failures = []
    total_subjects = 0
    total_elapsed = 0.0
    for frag in fragments:
        total_subjects += frag["subject_count"]
        total_elapsed += frag["elapsed_seconds"]
        all_failures.extend(frag["failures"])

    merged = dict(base)
    merged["subject_count"] = total_subjects
    merged["failure_count"] = len(all_failures)
    merged["failures"] = all_failures
    merged["elapsed_seconds_sum_across_tasks"] = total_elapsed
    merged["n_array_tasks_merged"] = len(fragments)

    manifest_path = os.path.join(OUT_DIR, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(merged, f, indent=2, default=str)
    os.chmod(manifest_path, 0o640)
    print(f"Merged {len(fragments)} manifest fragments -> {manifest_path} "
          f"({total_subjects} subjects processed, {len(all_failures)} processing failures)")
    return merged


def verify():
    expected_subjects = [line.strip() for line in open(SUBJECT_LIST_PATH) if line.strip()]
    print(f"\nExpected {len(expected_subjects)} subjects.")

    missing = []
    epoch_mismatch = []
    nan_inf = []
    bad_open = []
    total_size_bytes = 0
    n_ok = 0

    for subj in expected_subjects:
        path = os.path.join(OUT_DIR, f"{subj}.hdf5")
        if not os.path.exists(path):
            missing.append(subj)
            continue
        total_size_bytes += os.path.getsize(path)
        try:
            with h5py.File(path, "r") as hdf:
                if not all(ch in hdf for ch in CHANNELS):
                    bad_open.append((subj, "missing channel(s)"))
                    continue
                n_samples = hdf["EEG1"].shape[0]
                n_full_epochs = n_samples // TARGET_SAMPLES_PER_EPOCH
                n_label_epochs = len(pd.read_csv(os.path.join(LABELS_DIR, f"{subj}.csv")))
                if n_full_epochs not in (n_label_epochs, n_label_epochs - 1):
                    epoch_mismatch.append((subj, n_full_epochs, n_label_epochs))
                    continue
                has_bad = False
                for ch in CHANNELS:
                    data = hdf[ch][:].astype(np.float64)
                    if np.any(np.isnan(data)) or np.any(np.isinf(data)):
                        nan_inf.append((subj, ch))
                        has_bad = True
                if has_bad:
                    continue
                n_ok += 1
        except Exception as e:
            bad_open.append((subj, str(e)))

    print(f"\n=== Verification ===")
    print(f"OK: {n_ok} / {len(expected_subjects)}")
    print(f"Missing files: {len(missing)}")
    for s in missing:
        print(f"  MISSING: {s}")
    print(f"Unreadable / bad structure: {len(bad_open)}")
    for s, reason in bad_open:
        print(f"  BAD_OPEN: {s} ({reason})")
    print(f"Epoch count mismatches: {len(epoch_mismatch)}")
    for s, got, expected in epoch_mismatch:
        print(f"  EPOCH_MISMATCH: {s} got={got} label_epochs={expected}")
    print(f"NaN/Inf found: {len(nan_inf)}")
    for s, ch in nan_inf:
        print(f"  NAN_INF: {s}/{ch}")

    total_gb = total_size_bytes / 1e9
    print(f"\nTotal size of existing files: {total_gb:.2f} GB")

    all_failed_subjects = sorted(set(missing) | {s for s, _ in bad_open}
                                  | {s for s, _, _ in epoch_mismatch} | {s for s, _ in nan_inf})
    print(f"\nTotal distinct subjects with any failure: {len(all_failed_subjects)}")
    if all_failed_subjects:
        print("Failed subject ids:", ", ".join(all_failed_subjects))

    return dict(n_ok=n_ok, n_expected=len(expected_subjects), missing=missing,
                bad_open=bad_open, epoch_mismatch=epoch_mismatch, nan_inf=nan_inf,
                total_gb=total_gb)


def main():
    merge_manifests()
    verify()


if __name__ == "__main__":
    main()
