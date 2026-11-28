"""Per-subject 5x5 confusion-matrix extraction for the patience-50 seed
study (folds 1-4, seeds 1-3, 96 new runs; plus the 24 reused fold-0
seeds-1-3 runs from the patience pilot). Mirrors
scripts/analysis/build_confusion.py's exact iteration pattern (same
source files -- test_all_outputs/targets/masks/paths.pickle -- same
subject-id extraction: the hdf5 path's basename minus ".hdf5") so the
two are directly comparable, but reads an explicit list of
(model, condition, fold, seed, checkpoint_dir) rows instead of a fixed
dict, since this study spans folds and seeds build_confusion.py never
needed to.

Also verifies, for every run, that its evaluated test subjects exactly
match that fold's expected test-subject set from the split file (item 2
of the seed-study task) -- this is the ONE place that check happens, so
a confusion-matrix build IS the subject check for every run.
"""
import json
import os
import sys

import numpy as np
from sklearn.metrics import confusion_matrix

sys.path.insert(0, "/users/hamehd/projects/sleepfm-mesa/sleepfm")
from utils import load_data  # noqa: E402

LABELS = [0, 1, 2, 3, 4]


def subject_id_from_path(path):
    return os.path.basename(str(path)).replace(".hdf5", "")


def fold_cm_rows(fold_dir):
    """Returns (subject_ids: list[str], cms: list[5x5 np.ndarray]) for one
    run's fold_dir (one model/condition/fold/seed). Unscored epochs
    (mask != 0) are excluded before the confusion matrix is built."""
    outputs = load_data(os.path.join(fold_dir, "test_all_outputs.pickle"))
    targets = load_data(os.path.join(fold_dir, "test_all_targets.pickle"))
    masks = load_data(os.path.join(fold_dir, "test_all_masks.pickle"))
    paths = load_data(os.path.join(fold_dir, "test_all_paths.pickle"))

    subject_ids, cms = [], []
    for o_batch, t_batch, m_batch, p_batch in zip(outputs, targets, masks, paths):
        o_batch, t_batch, m_batch = np.array(o_batch), np.array(t_batch), np.array(m_batch)
        for i in range(o_batch.shape[0]):
            valid = m_batch[i] == 0
            if valid.sum() == 0:
                continue
            preds_s = np.argmax(o_batch[i], axis=-1)[valid]
            targets_s = t_batch[i][valid].astype(int)
            subject_ids.append(subject_id_from_path(p_batch[i]))
            cms.append(confusion_matrix(targets_s, preds_s, labels=LABELS))
    return subject_ids, cms


def check_subjects_match_fold(subject_ids, expected_subjects):
    """Returns (ok, n_found, n_expected, missing, extra) -- missing/extra
    are sets, empty when ok is True. Duplicate subject_ids in a run would
    also be flagged via n_found != len(expected_subjects)."""
    found = set(subject_ids)
    missing = expected_subjects - found
    extra = found - expected_subjects
    ok = (not missing) and (not extra) and (len(subject_ids) == len(expected_subjects))
    return ok, len(subject_ids), len(expected_subjects), missing, extra


def build_and_save(rows, split_path, out_path):
    """rows: list of dicts with model, condition, fold, seed, fold_dir.
    Writes an .npz with subjects__<key>, cm__<key> (key = sanitized
    "model__condition__fold{F}__seed{S}"), plus a subject-check report."""
    split = json.load(open(split_path))
    expected_by_fold = {
        f: set(os.path.basename(str(x)).replace(".hdf5", "") for x in split[f"fold_{f}"]["test"])
        for f in range(5)
    }

    out = {}
    check_report = []
    for row in rows:
        subject_ids, cms = fold_cm_rows(row["fold_dir"])
        key = f"{row['model']}__{row['condition']}__fold{row['fold']}__seed{row['seed']}".replace(" ", "_")
        out[f"subjects__{key}"] = np.array(subject_ids)
        out[f"cm__{key}"] = np.array(cms, dtype=np.int64)

        ok, n_found, n_expected, missing, extra = check_subjects_match_fold(
            subject_ids, expected_by_fold[row["fold"]])
        check_report.append(dict(model=row["model"], condition=row["condition"], fold=row["fold"],
                                  seed=row["seed"], ok=ok, n_found=n_found, n_expected=n_expected,
                                  n_missing=len(missing), n_extra=len(extra)))
        status = "OK" if ok else "MISMATCH"
        print(f"[{status}] {row['model']} / {row['condition']} / fold={row['fold']} seed={row['seed']}: "
              f"n_found={n_found} n_expected={n_expected} missing={len(missing)} extra={len(extra)}",
              flush=True)

    np.savez_compressed(out_path, **out)
    print(f"\nWrote {out_path} ({len(rows)} runs)")
    return check_report
