import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "analysis"))

import numpy as np  # noqa: E402
import seed_study_p50_confusion as sc  # noqa: E402


def test_subject_id_from_path_strips_hdf5_extension():
    assert sc.subject_id_from_path("/some/dir/mesa-sleep-1234.hdf5") == "mesa-sleep-1234"


def test_subject_id_from_path_handles_bytes_like_str_input():
    assert sc.subject_id_from_path("mesa-sleep-0001.hdf5") == "mesa-sleep-0001"


def test_check_subjects_match_fold_ok_case():
    expected = {"a", "b", "c"}
    ok, n_found, n_expected, missing, extra = sc.check_subjects_match_fold(["a", "b", "c"], expected)
    assert ok is True
    assert n_found == 3 and n_expected == 3
    assert missing == set() and extra == set()


def test_check_subjects_match_fold_detects_missing():
    expected = {"a", "b", "c"}
    ok, n_found, n_expected, missing, extra = sc.check_subjects_match_fold(["a", "b"], expected)
    assert ok is False
    assert missing == {"c"}
    assert extra == set()


def test_check_subjects_match_fold_detects_extra():
    expected = {"a", "b"}
    ok, n_found, n_expected, missing, extra = sc.check_subjects_match_fold(["a", "b", "z"], expected)
    assert ok is False
    assert extra == {"z"}
    assert missing == set()


def test_check_subjects_match_fold_detects_duplicate_even_if_set_matches():
    """A duplicated subject_id doesn't change the SET but does change the
    count -- must be caught via len(subject_ids) != len(expected), not
    just set equality."""
    expected = {"a", "b"}
    ok, n_found, n_expected, missing, extra = sc.check_subjects_match_fold(["a", "a", "b"], expected)
    assert ok is False
    assert n_found == 3
    assert missing == set() and extra == set()  # sets alone would wrongly look fine


def test_fold_cm_rows_excludes_unscored_epochs(tmp_path):
    """Build a tiny synthetic run directory (2 subjects, one epoch each
    unscored) and confirm the resulting confusion matrices only count
    valid (mask == 0) epochs."""
    sys.path.insert(0, "/users/hamehd/projects/sleepfm-mesa/sleepfm")
    from utils import save_data

    # One batch of 2 "subjects", seq_len=3, 5 classes.
    outputs = [np.array([
        [[0.9, 0.1, 0, 0, 0], [0, 0.9, 0.1, 0, 0], [0, 0, 0.9, 0.1, 0]],  # subject 0: preds 0,1,2
        [[0.1, 0.9, 0, 0, 0], [0, 0, 0.9, 0.1, 0], [0, 0, 0, 0.1, 0.9]],  # subject 1: preds 1,2,4
    ])]
    targets = [np.array([[0, 1, 2], [1, 2, 4]])]
    # subject 0's last epoch unscored (mask=1); subject 1 fully valid.
    masks = [np.array([[0, 0, 1], [0, 0, 0]])]
    paths = [["mesa-sleep-0001.hdf5", "mesa-sleep-0002.hdf5"]]

    fold_dir = str(tmp_path)
    save_data(outputs, os.path.join(fold_dir, "test_all_outputs.pickle"))
    save_data(targets, os.path.join(fold_dir, "test_all_targets.pickle"))
    save_data(masks, os.path.join(fold_dir, "test_all_masks.pickle"))
    save_data(paths, os.path.join(fold_dir, "test_all_paths.pickle"))

    subject_ids, cms = sc.fold_cm_rows(fold_dir)
    assert subject_ids == ["mesa-sleep-0001", "mesa-sleep-0002"]
    # subject 0: only epochs 0,1 valid -> targets [0,1] vs preds [0,1] -> perfect on those 2 classes
    assert cms[0][0, 0] == 1 and cms[0][1, 1] == 1 and cms[0].sum() == 2
    # subject 1: all 3 epochs valid -> targets [1,2,4] vs preds [1,2,4] -> perfect
    assert cms[1][1, 1] == 1 and cms[1][2, 2] == 1 and cms[1][4, 4] == 1 and cms[1].sum() == 3
