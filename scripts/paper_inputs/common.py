"""Shared helpers for the EEG channel paper inputs.

All inputs are read read-only from the project archive. Archives are
verified against their .md5 files and extracted to a temp dir outside the
repo ($TMPDIR, or /tmp). Nothing here trains, infers or uses a GPU.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

ARCHIVE_DIR = Path(os.environ.get("PAPER_ARCHIVE_DIR", "/projappl/project_2019517/archive"))
CAMPAIGN_TGZ = ARCHIVE_DIR / "seedchannel_campaign_results_2026-12-07.tar.gz"
STATS_TGZ = ARCHIVE_DIR / "eeg_channels_statistics_2026-12-07.tar.gz"

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "results" / "paper_inputs"

STAGES = ["Wake", "N1", "N2", "N3", "REM"]
MODELS = ["SleepFM From-Scratch", "SleepFM Next-Token", "BIOT"]
SINGLE = ["EEG1", "EEG2", "EEG3"]
CHANNEL_NAMES = {"EEG1": "Fz-Cz", "EEG2": "Cz-Oz", "EEG3": "C4-M1"}

CAMPAIGN_MODEL = {"fromscratch": "SleepFM From-Scratch", "nexttoken": "SleepFM Next-Token", "biot": "BIOT"}
CAMPAIGN_COND = {"EEG1": "EEG1", "EEG2": "EEG2", "EEG3": "EEG3", "3-channel": "3ch"}

# Single-seed runs behind the approved numbers (eeg_channels_statistics archive).
STATS_COND = {
    "EEG1 only": "EEG1",
    "EEG2 only": "EEG2",
    "EEG3 only": "EEG3",
    "3-channel, patience 10": "3ch_p10",
    "3-channel benchmark": "3ch",
}
# Patience recorded per single-seed run set (results/04_eeg_channels.md, results/07).
STATS_PATIENCE = {
    ("SleepFM From-Scratch", "EEG1"): 10, ("SleepFM From-Scratch", "EEG2"): 10, ("SleepFM From-Scratch", "EEG3"): 10,
    ("SleepFM From-Scratch", "3ch_p10"): 10, ("SleepFM From-Scratch", "3ch"): 50,
    ("SleepFM Next-Token", "EEG1"): 10, ("SleepFM Next-Token", "EEG2"): 10, ("SleepFM Next-Token", "EEG3"): 10,
    ("SleepFM Next-Token", "3ch_p10"): 10, ("SleepFM Next-Token", "3ch"): 50,
    ("BIOT", "EEG1"): 10, ("BIOT", "EEG2"): 10, ("BIOT", "EEG3"): 10, ("BIOT", "3ch"): 20,
}
# Three-channel reference used for single-channel drops in the single-seed source:
# the three-channel run with the same patience as the single-channel runs where it
# exists (SleepFM), else the only three-channel run (BIOT).
STATS_REF = {"SleepFM From-Scratch": "3ch_p10", "SleepFM Next-Token": "3ch_p10", "BIOT": "3ch"}

APPROVED = {  # macro F1, mean of 5 folds, as given by the authors. Never changed here.
    ("SleepFM From-Scratch", "EEG1"): 0.684, ("SleepFM From-Scratch", "EEG2"): 0.684, ("SleepFM From-Scratch", "EEG3"): 0.689,
    ("SleepFM Next-Token", "EEG1"): 0.702, ("SleepFM Next-Token", "EEG2"): 0.697, ("SleepFM Next-Token", "EEG3"): 0.696,
    ("BIOT", "EEG1"): 0.698, ("BIOT", "EEG2"): 0.689, ("BIOT", "EEG3"): 0.700,
    ("SleepFM From-Scratch", "3ch_p10"): 0.731, ("SleepFM From-Scratch", "3ch"): 0.745,
    ("SleepFM Next-Token", "3ch_p10"): 0.735, ("SleepFM Next-Token", "3ch"): 0.739,
    ("BIOT", "3ch"): 0.754,
}


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_md5(tgz: Path) -> tuple[str, str]:
    expected = Path(str(tgz) + ".md5").read_text().split()[0]
    got = md5(tgz)
    if got != expected:
        raise SystemExit(f"MD5 mismatch for {tgz}: expected {expected}, got {got}")
    return expected, got


def extract(tgz: Path) -> Path:
    """Verify md5 and extract to $TMPDIR/paper_inputs_extract/<name>. Reuses a prior extract."""
    base = Path(os.environ.get("TMPDIR", "/tmp")) / "paper_inputs_extract" / tgz.name.replace(".tar.gz", "")
    marker = base / ".md5_ok"
    expected, _ = verify_md5(tgz)
    if marker.exists() and marker.read_text() == expected:
        return base
    base.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tgz) as tf:
        tf.extractall(base, filter="data")
    marker.write_text(expected)
    return base


def campaign_dir() -> Path:
    return extract(CAMPAIGN_TGZ) / "seedchannel_campaign_results"


def stats_dir() -> Path:
    return extract(STATS_TGZ) / "eeg_channels_statistics"


def load_campaign() -> pd.DataFrame:
    rows = [json.load(open(f)) for f in sorted(glob.glob(str(campaign_dir() / "result_*.json")))]
    df = pd.DataFrame(rows)
    df["model_name"] = df["model"].map(CAMPAIGN_MODEL)
    df["cond"] = df["condition"].map(CAMPAIGN_COND)
    pcf = np.vstack(df["per_class_f1"].to_numpy())
    for i, s in enumerate(STAGES):
        df[f"f1_{s}"] = pcf[:, i]
    return df


def load_fold_level() -> pd.DataFrame:
    fl = pd.read_csv(stats_dir() / "fold_level_metrics.csv")
    fl["cond"] = fl["condition"].map(STATS_COND)
    return fl


def npz_key(model: str, condition: str) -> str:
    return (model + "__" + condition).replace(" ", "_").replace("-", "_").replace(",", "")


def load_confusions() -> dict:
    """Return {(model, cond): (subjects, folds, cm[n,5,5])}. Rows = true stage, cols = predicted."""
    z = np.load(stats_dir() / "per_subject_confusion.npz", allow_pickle=False)
    out = {}
    for m in MODELS:
        for c_long, c in STATS_COND.items():
            k = npz_key(m, c_long)
            if f"cm__{k}" in z.files:
                out[(m, c)] = (z[f"subjects__{k}"], z[f"fold__{k}"], z[f"cm__{k}"])
    return out


def metrics_from_cm(cm: np.ndarray) -> dict:
    cm = cm.astype(float)
    tp = np.diag(cm)
    true_n = cm.sum(1)
    pred_n = cm.sum(0)
    n = cm.sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        rec = tp / true_n
        prec = tp / pred_n
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    po = tp.sum() / n
    pe = (true_n * pred_n).sum() / n**2
    out = {"macro_f1": f1.mean(), "accuracy": po, "kappa": (po - pe) / (1 - pe)}
    for i, s in enumerate(STAGES):
        out[f"recall_{s}"] = rec[i]
        out[f"precision_{s}"] = prec[i]
        out[f"f1_{s}"] = f1[i]
    return out


def write_csv(df: pd.DataFrame, name: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / name
    df.to_csv(p, index=False, float_format="%.6f")
    print(f"wrote {p.relative_to(REPO_ROOT)}")
    return p
