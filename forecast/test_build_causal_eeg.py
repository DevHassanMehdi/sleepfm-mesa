import glob
import os
import shutil
import sys

import h5py
import numpy as np
import pandas as pd
import pyedflib
import pytest

sys.path.insert(0, os.path.dirname(__file__))

from build_causal_eeg import (  # noqa: E402
    causal_downsample, design_filter, process_subject,
    DECIMATION_K, TARGET_SAMPLES_PER_EPOCH, EDF_DIR,
)

SCRATCH_TEST_DIR = "/tmp/hamehd/3752552/claude-10037248/-users-hamehd-projects-sleepfm-mesa/b3a96c61-4ad0-4a06-a16b-524c2afa4508/scratchpad/test_build_causal_eeg_out"
LABELS_DIR = "/scratch/project_2019517/sleepfm-data/mesa/labels"

TEST_SUBJECTS = ["mesa-sleep-0001", "mesa-sleep-0002"]


def _read_raw_eeg1(subject_id):
    path = os.path.join(EDF_DIR, f"{subject_id}.edf")
    with pyedflib.EdfReader(path) as edf:
        idx = edf.getSignalLabels().index("EEG1")
        return edf.readSignal(idx).astype(np.float64) * 1000.0  # mV -> uV


# -- causality: changing samples after native index k never changes output
#    samples whose native index is <= k -----------------------------------

@pytest.mark.parametrize("k", [1000, 50000, None])  # None -> near the end, set below
def test_causality_future_changes_dont_affect_past_output(k):
    x = _read_raw_eeg1(TEST_SUBJECTS[0])
    if k is None:
        k = len(x) - 500
    sos, _ = design_filter()

    y_before = causal_downsample(x, sos)

    rng = np.random.RandomState(k)
    x_modified = x.copy()
    x_modified[k + 1:] = rng.normal(scale=1000.0, size=len(x) - (k + 1))
    y_after = causal_downsample(x_modified, sos)

    last_safe_output_idx = k // DECIMATION_K
    np.testing.assert_array_equal(
        y_before[: last_safe_output_idx + 1], y_after[: last_safe_output_idx + 1],
    )
    # sanity: the fixture actually perturbed something (test isn't vacuous)
    assert not np.array_equal(x, x_modified)


# -- length and epoch-count checks ----------------------------------------

def _epoch_count(subject_id):
    df = pd.read_csv(os.path.join(LABELS_DIR, f"{subject_id}.csv"))
    return len(df)


@pytest.fixture(scope="module")
def built_subjects():
    if os.path.exists(SCRATCH_TEST_DIR):
        shutil.rmtree(SCRATCH_TEST_DIR)
    os.makedirs(SCRATCH_TEST_DIR)
    sos, delay_info = design_filter()
    results = {}
    for subj in TEST_SUBJECTS:
        process_subject(subj, sos, delay_info, SCRATCH_TEST_DIR)
        with pyedflib.EdfReader(os.path.join(EDF_DIR, f"{subj}.edf")) as edf:
            idx = edf.getSignalLabels().index("EEG1")
            native_length = edf.getNSamples()[idx]
        results[subj] = native_length
    yield results
    shutil.rmtree(SCRATCH_TEST_DIR, ignore_errors=True)


def test_output_length_matches_decimated_native_length(built_subjects):
    for subj, native_length in built_subjects.items():
        expected_len = -(-native_length // DECIMATION_K)  # ceil division
        with h5py.File(os.path.join(SCRATCH_TEST_DIR, f"{subj}.hdf5"), "r") as hdf:
            for ch in ["EEG1", "EEG2", "EEG3"]:
                assert hdf[ch].shape[0] == expected_len


def test_epoch_count_matches_label_file_allowing_one_partial_epoch(built_subjects):
    for subj in built_subjects:
        with h5py.File(os.path.join(SCRATCH_TEST_DIR, f"{subj}.hdf5"), "r") as hdf:
            n_samples = hdf["EEG1"].shape[0]
        n_full_epochs = n_samples // TARGET_SAMPLES_PER_EPOCH
        n_label_epochs = _epoch_count(subj)
        assert n_full_epochs in (n_label_epochs, n_label_epochs - 1), (
            f"{subj}: {n_full_epochs} full output epochs vs {n_label_epochs} label epochs"
        )


def test_no_nan_or_inf(built_subjects):
    for subj in built_subjects:
        with h5py.File(os.path.join(SCRATCH_TEST_DIR, f"{subj}.hdf5"), "r") as hdf:
            for ch in ["EEG1", "EEG2", "EEG3"]:
                data = hdf[ch][:].astype(np.float64)
                assert not np.any(np.isnan(data)), f"{subj}/{ch} has NaN"
                assert not np.any(np.isinf(data)), f"{subj}/{ch} has Inf"
