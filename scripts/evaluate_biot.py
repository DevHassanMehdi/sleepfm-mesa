"""
Evaluate a fine-tuned BIOT checkpoint on the MESA held-out test split.

Usage:
    python scripts/evaluate_biot.py --modality EEG_ONLY
"""
import argparse
import os
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, accuracy_score, classification_report
from tqdm import tqdm

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
sys.path.insert(0, os.path.join(REPO_ROOT, "sleepfm"))
sys.path.insert(0, "/scratch/project_2019517/BIOT")

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

from biot_dataset import BIOTSleepDataset, MODALITY_CHANNELS, HDF5_DIR, LABELS_DIR
from finetune_biot import build_model
from experiment_paths import experiment_from_checkpoint_dir, write_metrics_bundle
from seed_utils import require_cuda
# A bare `from utils import ...` here is ambiguous: BIOT has its own
# unrelated utils.py also on sys.path, and whichever "utils" another
# import already cached in sys.modules silently wins. Load sleepfm's copy
# from its exact file path instead (same fix as biot_dataset.py).
import importlib.util as _importlib_util
_spec = _importlib_util.spec_from_file_location(
    "sleepfm_utils_for_evaluate_biot", os.path.join(REPO_ROOT, "sleepfm", "utils.py"))
_sleepfm_utils = _importlib_util.module_from_spec(_spec)
_spec.loader.exec_module(_sleepfm_utils)
rebase_old_home_paths = _sleepfm_utils.rebase_old_home_paths

STAGE_NAMES = ["Wake", "N1", "N2", "N3", "REM"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modality", required=True, choices=list(MODALITY_CHANNELS.keys()))
    parser.add_argument("--fold_key", default="fold_0")
    parser.add_argument("--checkpoint_dir", required=True,
                         help="A checkpoints/full_cohort/{run_name}/ directory "
                              "produced by finetune_biot.py.")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--hdf5_dir", type=str, default=HDF5_DIR,
                         help="Override the MESA HDF5 directory (default: "
                              "biot_dataset.py's built-in 350-subject "
                              "Puhti-era path). Pass the full-cohort path "
                              "for full-cohort evaluation -- must match "
                              "whatever --hdf5_dir the checkpoint was "
                              "fine-tuned with.")
    parser.add_argument("--labels_dir", type=str, default=LABELS_DIR,
                         help="Override the labels directory (default: "
                              "biot_dataset.py's built-in MESA labels path). "
                              "Was previously hardcoded to that default with "
                              "no override.")
    parser.add_argument("--split_path", type=str, default=None,
                         help="Override the split file path (default: "
                              "derived from --checkpoint_dir's own split_id, "
                              "i.e. sleepfm/configs/dataset_split_{split_id}.json "
                              "-- unchanged unless explicitly passed).")
    parser.add_argument("--root", type=str, default=None,
                         help="Pass the SAME --root used by finetune_biot.py for "
                              "this run, so results_dir (where per_subject_results.csv "
                              "etc. get written) resolves under that root instead of "
                              "falling back to REPO_ROOT/experiments_full_cohort/. "
                              "Default (omitted) preserves existing behavior exactly.")
    parser.add_argument("--allow_missing_subjects", action="store_true", default=False,
                         help="Allow fewer subjects/files to load than the split lists "
                              "(e.g. a deliberate smoke-test subset). Default off: a "
                              "shortfall raises instead of silently evaluating on fewer "
                              "subjects than intended.")
    parser.add_argument("--save_predictions", action="store_true", default=False,
                         help="Also save raw per-window predictions (labels, "
                              "predictions, softmax probabilities, and a parallel "
                              "subject-id array) as a .npz file under "
                              "~/analysis/eeg_channels/biot_predictions/<run_name>/"
                              "fold_<N>/predictions.npz -- never inside the "
                              "checkpoint folder. Default off.")
    parser.add_argument("--no_checkpoint_link", action="store_true", default=False,
                         help="Never write into checkpoint_dir's own config.json "
                              "(normally write_metrics_bundle cross-links it with "
                              "the current results_dir path). Use this for read-only "
                              "analysis reruns against existing checkpoints. Default "
                              "off preserves the original training/eval behavior.")
    args = parser.parse_args()

    require_cuda()
    device = torch.device("cuda")

    exp = experiment_from_checkpoint_dir(args.checkpoint_dir, root=args.root)
    fold_num = int(args.fold_key.replace("fold_", ""))
    fold_dir = exp.fold_dir(fold_num)
    ckpt_path = fold_dir / "best.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # Derived from exp.split_id (parsed from checkpoint_dir's own name) so
    # eval always uses the exact split file that produced this checkpoint --
    # not a separately-passed, possibly-mismatched --split_id.
    split_path = args.split_path or os.path.join(REPO_ROOT, f"sleepfm/configs/dataset_split_{exp.split_id}.json")
    test_ds = BIOTSleepDataset(split_path, "test", args.modality, fold_key=args.fold_key,
                                hdf5_dir=args.hdf5_dir, labels_dir=args.labels_dir,
                                allow_missing_subjects=args.allow_missing_subjects)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers)
    print(f"[{args.modality}] test={len(test_ds)}", flush=True)

    model = build_model().to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    all_preds, all_targets, all_paths, all_probs = [], [], [], []
    with torch.no_grad():
        for x, y, paths in tqdm(test_loader, desc="Evaluating"):
            x = x.to(device)
            logits = model(x)
            all_preds.append(logits.argmax(dim=-1).cpu().numpy())
            all_targets.append(y.numpy())
            all_paths.extend(paths)
            if args.save_predictions:
                all_probs.append(torch.softmax(logits, dim=-1).cpu().numpy())

    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)

    macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    acc = (all_preds == all_targets).mean()
    report = classification_report(
        all_targets, all_preds, labels=[0, 1, 2, 3, 4],
        target_names=STAGE_NAMES, zero_division=0, digits=4
    )
    print(f"\nMacro F1:  {macro_f1:.4f}\nAccuracy:  {acc:.4f}\n\n{report}")

    per_subject_rows = []
    for subject_id in sorted(set(os.path.basename(p).replace(".hdf5", "") for p in all_paths)):
        idx = [i for i, p in enumerate(all_paths) if os.path.basename(p).replace(".hdf5", "") == subject_id]
        t, p = all_targets[idx], all_preds[idx]
        per_subject_rows.append({
            "model": "biot",
            "condition": exp.modality,
            "subject_id": subject_id,
            "macro_f1": round(float(f1_score(t, p, average="macro", zero_division=0)), 6),
            "accuracy": round(float(accuracy_score(t, p)), 6),
            "n_valid_windows": len(idx),
        })

    if args.save_predictions:
        all_probs = np.concatenate(all_probs)
        subject_index = np.array([os.path.basename(p).replace(".hdf5", "") for p in all_paths])
        out_dir = os.path.expanduser(
            f"~/analysis/eeg_channels/biot_predictions/{exp.run_name}/fold_{fold_num}")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "predictions.npz")
        np.savez(out_path, labels=all_targets, predictions=all_preds,
                 probabilities=all_probs, subject_index=subject_index)
        print(f"Raw predictions saved to {out_path}")

    config_path = fold_dir / "config.json"
    import json
    config = json.load(open(config_path)) if config_path.exists() else {}
    config = rebase_old_home_paths(config)

    write_metrics_bundle(
        exp,
        fold_num,
        metrics={
            "model": "biot", "modality": exp.modality,
            "pretrain_method": exp.pretrain_method, "split_id": exp.split_id,
            "timestamp": exp.timestamp, "fold": fold_num,
            "overall_macro_f1": round(float(macro_f1), 6),
            "overall_accuracy": round(float(acc), 6),
        },
        classification_report_text=report,
        per_subject_rows=per_subject_rows,
        config=config,
        no_checkpoint_link=args.no_checkpoint_link,
    )
    print(f"\nWritten to {exp.results_dir / f'fold_{fold_num}'}")


if __name__ == "__main__":
    main()
