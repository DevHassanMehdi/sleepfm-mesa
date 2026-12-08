"""Builds a causal copy of the 3 MESA EEG channels (EEG1/EEG2/EEG3) directly
from the original EDF files, for the sleep-forecasting project.

Why: sleepfm/preprocessing/preprocessing.py's hdf5_full is NOT causal for
this purpose -- it low-pass filters with scipy.signal.filtfilt (zero-phase,
uses future samples) and (implicitly, via that filter being an
anti-aliasing step before whole-signal resampling) the resampling itself
operates over the full night. For forecasting, no sample at time t may
depend on data recorded after t.

What this does instead, per channel, per subject:
  1. Read EEG1/EEG2/EEG3 straight from the EDF at their native rate
     (confirmed 256 Hz for every MESA file -- see Step 0 report). Convert
     mV (the EDF's physical unit) -> uV (x1000).
  2. The SAME filter the old pipeline used for anti-aliasing -- a 4th-order
     Butterworth low-pass, cutoff 64 Hz (= the target 128 Hz rate's own
     Nyquist, matching the old pipeline's normalized cutoff) -- but applied
     causally: scipy.signal.sosfilt (forward only), never sosfiltfilt/
     filtfilt. Group delay for a Butterworth IIR filter is frequency
     dependent (not a fixed shift like an FIR's); see
     filter_group_delay_1to30hz_* in the manifest for its value over the
     sleep-EEG band (~1-30 Hz) -- about 1.3-1.6 samples at 256 Hz (5.1-6.3 ms),
     effectively negligible.
  3. Decimate by keeping every k-th sample (k = native_fs // 128 = 2).

No band-pass step: the old pipeline never had one to match (confirmed by
grep -- its only filter is the low-pass above, used purely as an
anti-aliasing step ahead of resampling). No whole-night normalization:
values are stored in raw microvolts; per-epoch scaling is left to the data
loader, same as BIOT/LaBraM already do for their own downstream steps.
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
import pyedflib
from scipy.signal import butter, sos2tf, sosfilt, group_delay

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

EDF_DIR = "/scratch/project_2019517/sleepfm-data/mesa/edf"
OUT_DIR = "/scratch/project_2019517/forecast/eeg_causal/mesa/v1"

CHANNELS = ["EEG1", "EEG2", "EEG3"]
NATIVE_FS = 256
TARGET_FS = 128
DECIMATION_K = NATIVE_FS // TARGET_FS  # 2
EPOCH_SEC = 30
TARGET_SAMPLES_PER_EPOCH = TARGET_FS * EPOCH_SEC  # 3840

# Anti-aliasing low-pass: the SAME filter as the old pipeline (4th-order
# Butterworth, cutoff 64 Hz = target Nyquist, same normalized cutoff 0.5),
# but applied causally (sosfilt, forward only -- never sosfiltfilt).
BUTTER_ORDER = 4
BUTTER_CUTOFF_HZ = 64.0

# Group delay for an IIR filter is frequency dependent. Computed once (see
# design_filter()) over the sleep-EEG band (~1-30 Hz) and reported in the
# manifest/HDF5 attrs as min/mean/max -- there is no single constant delay
# to report, unlike an FIR.
_GROUP_DELAY_BAND_HZ = np.arange(1, 31)

UV_PER_MV = 1000.0


def design_filter():
    sos = butter(BUTTER_ORDER, BUTTER_CUTOFF_HZ, btype="low", fs=NATIVE_FS, output="sos")
    b, a = sos2tf(sos)
    _, gd_samples = group_delay((b, a), w=_GROUP_DELAY_BAND_HZ, fs=NATIVE_FS)
    delay_info = dict(
        group_delay_1to30hz_samples_min=float(gd_samples.min()),
        group_delay_1to30hz_samples_mean=float(gd_samples.mean()),
        group_delay_1to30hz_samples_max=float(gd_samples.max()),
        group_delay_1to30hz_ms_min=float(gd_samples.min() / NATIVE_FS * 1000.0),
        group_delay_1to30hz_ms_mean=float(gd_samples.mean() / NATIVE_FS * 1000.0),
        group_delay_1to30hz_ms_max=float(gd_samples.max() / NATIVE_FS * 1000.0),
    )
    return sos, delay_info


def causal_downsample(x, sos):
    """x: 1D float64 array at NATIVE_FS. Returns 1D array at TARGET_FS,
    filtered causally (sosfilt, forward only) then decimated."""
    filtered = sosfilt(sos, x)
    return filtered[::DECIMATION_K]


def get_git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return None


def process_subject(subject_id, sos, delay_info, out_dir):
    edf_path = os.path.join(EDF_DIR, f"{subject_id}.edf")
    out_path = os.path.join(out_dir, f"{subject_id}.hdf5")

    with pyedflib.EdfReader(edf_path) as edf:
        labels = edf.getSignalLabels()
        out_signals = {}
        for ch in CHANNELS:
            idx = labels.index(ch)
            fs = edf.getSampleFrequency(idx)
            unit = edf.getPhysicalDimension(idx)
            if fs != NATIVE_FS:
                raise ValueError(f"{subject_id}/{ch}: expected {NATIVE_FS} Hz, got {fs}")
            if unit != "mV":
                raise ValueError(f"{subject_id}/{ch}: expected unit 'mV', got {unit!r}")
            raw = edf.readSignal(idx).astype(np.float64) * UV_PER_MV  # mV -> uV
            out_signals[ch] = causal_downsample(raw, sos)

    n_samples = len(out_signals["EEG1"])
    samples_per_chunk = min(n_samples, 5 * 60 * TARGET_FS)

    tmp_path = out_path + ".tmp"
    with h5py.File(tmp_path, "w") as hdf:
        for ch in CHANNELS:
            hdf.create_dataset(ch, data=out_signals[ch].astype(np.float16),
                                dtype="float16", chunks=(samples_per_chunk,),
                                compression="gzip")
        hdf.attrs["fs"] = TARGET_FS
        hdf.attrs["units"] = "uV"
        hdf.attrs["source_native_fs"] = NATIVE_FS
        hdf.attrs["decimation_factor"] = DECIMATION_K
        hdf.attrs["filter_type"] = "causal IIR Butterworth low-pass (order 4, cutoff 64 Hz, sosfilt, forward only)"
        hdf.attrs["filter_order"] = BUTTER_ORDER
        hdf.attrs["filter_cutoff_hz"] = BUTTER_CUTOFF_HZ
        for k, v in delay_info.items():
            hdf.attrs[f"filter_{k}"] = v
    os.replace(tmp_path, out_path)
    os.chmod(out_path, 0o640)
    return subject_id, n_samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", nargs="*", default=None,
                         help="Specific subject ids (e.g. mesa-sleep-0001). Default: all EDF files.")
    parser.add_argument("--limit", type=int, default=None,
                         help="Process only the first N subjects (sorted by filename).")
    parser.add_argument("--out_dir", default=OUT_DIR)
    parser.add_argument("--skip_existing", action="store_true",
                         help="Skip a subject whose output file already exists.")
    parser.add_argument("--manifest_suffix", default=None,
                         help="Write manifest_<suffix>.json instead of manifest.json -- "
                              "for SLURM array tasks writing concurrently to the same "
                              "output dir, so they don't race on one shared file. A "
                              "separate finalize step merges these afterwards.")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.chmod(args.out_dir, 0o750)

    if args.subjects:
        subject_ids = args.subjects
    else:
        edf_files = sorted(glob.glob(os.path.join(EDF_DIR, "*.edf")))
        subject_ids = [os.path.basename(f)[: -len(".edf")] for f in edf_files]
    if args.limit is not None:
        subject_ids = subject_ids[: args.limit]

    sos, delay_info = design_filter()

    t0 = time.time()
    processed = []
    failures = []
    for subject_id in subject_ids:
        out_path = os.path.join(args.out_dir, f"{subject_id}.hdf5")
        if args.skip_existing and os.path.exists(out_path):
            try:
                with h5py.File(out_path, "r") as hdf:
                    if all(ch in hdf for ch in CHANNELS):
                        processed.append((subject_id, hdf[CHANNELS[0]].shape[0]))
                        continue
            except Exception:
                pass  # corrupt/partial -- rebuild below
        try:
            processed.append(process_subject(subject_id, sos, delay_info, args.out_dir))
        except Exception as e:
            failures.append((subject_id, str(e)))
            print(f"FAILED {subject_id}: {e}", file=sys.stderr)
    dt = time.time() - t0

    manifest_name = f"manifest_{args.manifest_suffix}.json" if args.manifest_suffix else "manifest.json"
    manifest_path = os.path.join(args.out_dir, manifest_name)
    manifest = dict(
        git_commit=get_git_commit(),
        edf_dir=EDF_DIR,
        native_fs=NATIVE_FS,
        target_fs=TARGET_FS,
        decimation_factor=DECIMATION_K,
        units="uV",
        filter_type="causal IIR Butterworth low-pass (order 4, cutoff 64 Hz, sosfilt, forward only)",
        filter_order=BUTTER_ORDER,
        filter_cutoff_hz=BUTTER_CUTOFF_HZ,
        **{f"filter_{k}": v for k, v in delay_info.items()},
        no_bandpass_reason=(
            "The old pipeline (sleepfm/preprocessing/preprocessing.py) has no "
            "band-pass step to match -- its only filter is the low-pass above, "
            "used purely for anti-aliasing before resampling."
        ),
        subject_count=len(processed),
        failure_count=len(failures),
        failures=failures,
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
        elapsed_seconds=dt,
    )
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    os.chmod(manifest_path, 0o640)

    print(f"Processed {len(processed)} subjects ({len(failures)} failures) "
          f"in {dt:.1f}s -> {args.out_dir}")


if __name__ == "__main__":
    main()
