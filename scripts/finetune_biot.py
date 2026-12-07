"""
Fine-tune BIOT end-to-end on MESA PSG for 5-class sleep staging.

Loads the BIOT encoder pretrained on EEG-SHHS+PREST (5M MGH resting-EEG
samples + 5M Sleep Heart Health Study samples -- a sleep-PSG cohort
comparable to MESA), attaches a fresh randomly-initialized 5-class head, and
fine-tunes the whole model end-to-end. Saves the checkpoint with the best
validation macro F1 to best.pth.

A second checkpoint, latest.pth, is saved after every epoch (model +
optimizer state + early-stopping counters) so a run killed by SLURM wall
time can be resumed in place: re-running this script with the same
--modality/--fold_key picks up latest.pth automatically and continues from
the next epoch, rather than restarting from scratch.

Usage:
    python scripts/finetune_biot.py --modality EEG_ONLY
"""
import argparse
import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from tqdm import tqdm

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
sys.path.insert(0, "/scratch/project_2019517/BIOT")

# Must be set before h5py is imported (via biot_dataset) to take effect.
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

sys.path.insert(0, str(REPO_ROOT) + "/sleepfm")
from experiment_paths import new_experiment, experiment_from_checkpoint_dir, link_checkpoint_and_results
from run_tracking import init_run

from biot_dataset import BIOTSleepDataset, MODALITY_CHANNELS, HDF5_DIR
from model.biot import BIOTClassifier
from seed_utils import set_seed, seed_worker, get_git_commit, require_cuda, RANDOMNESS_SOURCES

SPLIT_PATH = os.path.join(REPO_ROOT, "sleepfm/configs/dataset_split_fromscratch_staging.json")
PRETRAINED_PATH = "/scratch/project_2019517/BIOT/pretrained-models/EEG-SHHS+PREST-18-channels.ckpt"
# Channel-token table size baked into the pretrained checkpoint. Any
# modality with <=18 channels uses the first len(channels) token slots
# (BIOT's channel tokens are positional IDs, not fixed electrode identities
# -- this is how the BIOT paper itself transfers across differently
# instrumented datasets).
CKPT_BIOT_N_CHANNELS = 18

STAGE_NAMES = ["Wake", "N1", "N2", "N3", "REM"]


def build_model(n_classes=5, pretrained_path=PRETRAINED_PATH):
    model = BIOTClassifier(
        emb_size=256, heads=8, depth=4, n_classes=n_classes,
        n_fft=200, hop_length=100, n_channels=CKPT_BIOT_N_CHANNELS,
    )
    state_dict = torch.load(pretrained_path, map_location="cpu")
    model.biot.load_state_dict(state_dict)
    return model


def compute_class_weights(dataset, n_classes=5):
    stages = np.array([s for _, _, s in dataset.index])
    counts = np.bincount(stages, minlength=n_classes).astype(np.float32)
    weights = counts.sum() / (n_classes * counts)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def run_epoch(model, loader, device, optimizer=None, class_weights=None):
    train = optimizer is not None
    model.train() if train else model.eval()

    total_loss = 0.0
    all_preds, all_targets = [], []
    with torch.set_grad_enabled(train):
        for x, y, _ in tqdm(loader, leave=False):
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y, weight=class_weights)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            all_preds.append(logits.argmax(dim=-1).detach().cpu().numpy())
            all_targets.append(y.detach().cpu().numpy())

    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)
    macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    per_class_f1 = f1_score(all_targets, all_preds, average=None, zero_division=0)
    return total_loss / len(loader.dataset), macro_f1, per_class_f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modality", required=True, choices=list(MODALITY_CHANNELS.keys()))
    parser.add_argument("--fold_key", default="fold_0")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--hdf5_dir", type=str, default=HDF5_DIR,
                         help="Override the MESA HDF5 directory (default: "
                              "biot_dataset.py's built-in 350-subject "
                              "Puhti-era path). Pass the full-cohort path "
                              "for full-cohort fine-tuning.")
    parser.add_argument("--labels_dir", type=str, default=None,
                         help="Override the labels directory (default: "
                              "biot_dataset.py's built-in MESA labels path, "
                              "via BIOTSleepDataset's own default). Required "
                              "for any non-MESA dataset.")
    parser.add_argument("--pretrained_path", default=PRETRAINED_PATH)
    parser.add_argument("--split_id", type=str, default="fold10_v1",
                         help="Selects which split file to use -- resolves to "
                              "sleepfm/configs/dataset_split_{split_id}.json "
                              "(e.g. 'fold5_v1' -> dataset_split_fold5_v1.json) "
                              "unless --split_path overrides it. Also used for "
                              "the full_cohort experiment naming scheme either way.")
    parser.add_argument("--split_path", type=str, default=None,
                         help="Override the split file path (default: derived "
                              "from --split_id under sleepfm/configs/, which "
                              "is git-tracked -- required for any split file "
                              "that must not be committed, e.g. one containing "
                              "non-MESA record IDs under a BDSP-licensed "
                              "dataset's own owner-only area). Pass the SAME "
                              "value again when resuming via --checkpoint_dir.")
    parser.add_argument("--checkpoint_dir", type=str, default=None,
                         help="Resume an existing full_cohort experiment "
                              "folder (e.g. after a SLURM timeout) instead of "
                              "starting a new timestamped run.")
    parser.add_argument("--root", type=str, default=None,
                         help="Override where checkpoint_dir/results_dir are "
                              "rooted (see experiment_paths.ExperimentID.root) "
                              "-- redirects BOTH away from "
                              "checkpoints/full_cohort/ and "
                              "experiments_full_cohort/full_cohort/ into this "
                              "directory instead. Pass the SAME value again "
                              "when resuming via --checkpoint_dir. Default "
                              "(omitted) preserves existing behavior exactly.")
    parser.add_argument("--skip_unscored", action="store_true", default=False,
                         help="Explicitly drop epochs with StageNumber == -1 "
                              "(unscored) when building the sample index. "
                              "Off by default; a no-op for MESA either way, "
                              "since np.isin(stages, [0,1,2,3,4]) already "
                              "excludes -1 unconditionally.")
    parser.add_argument("--allow_missing_subjects", action="store_true", default=False,
                         help="Allow fewer subjects/files to load than the split lists "
                              "(e.g. a deliberate smoke-test subset). Default off: a "
                              "shortfall raises instead of silently training/evaluating "
                              "on fewer subjects than intended.")
    parser.add_argument("--seed", type=int, default=None,
                         help="Seeds python/numpy/torch/CUDA, the training DataLoader's "
                              "shuffle generator, and per-worker RNGs for reproducibility. "
                              "Default (omitted) preserves existing behavior exactly: no "
                              "seeding call is made (this script has no config-file seed "
                              "field to begin with).")
    parser.add_argument("--no_checkpoint_link", action="store_true", default=False,
                         help="Never write into this run's own checkpoint-folder "
                              "config.json from link_checkpoint_and_results (only the "
                              "results-side config.json is written). Default False "
                              "preserves existing behavior exactly.")
    parser.add_argument("--timestamp", type=str, default=None,
                         help="Explicit run_name timestamp (passed straight to "
                              "new_experiment). Default (omitted) preserves existing "
                              "behavior exactly: auto-stamped at minute granularity, "
                              "which can collide between two array tasks that start in "
                              "the same minute. Pass a unique value (e.g. including the "
                              "SLURM array task id) for concurrently-submitted runs.")
    args = parser.parse_args()

    require_cuda()
    device = torch.device("cuda")

    git_commit = get_git_commit(REPO_ROOT)
    config_dict = {**vars(args), "git_commit": git_commit}
    if args.seed is not None:
        set_seed(args.seed)
        print(f"Reproducibility: seed={args.seed} applied to python/numpy/torch/CUDA; "
              f"cudnn.deterministic={torch.backends.cudnn.deterministic}", flush=True)
        print(RANDOMNESS_SOURCES, flush=True)
    else:
        print("Reproducibility: no --seed given; training is unseeded (existing behavior).",
              flush=True)

    fold_num = int(args.fold_key.replace("fold_", ""))
    if args.checkpoint_dir:
        exp = experiment_from_checkpoint_dir(args.checkpoint_dir, root=args.root)
    else:
        exp = new_experiment(model="biot", modality=args.modality,
                              pretrain_method="finetuned", split_id=args.split_id,
                              timestamp=args.timestamp, root=args.root)
    out_dir = str(exp.fold_dir(fold_num))
    os.makedirs(out_dir, exist_ok=True)
    print(f">>> OUTPUT PATH: {out_dir}", flush=True)
    print(f">>> RESULTS DIR: {exp.results_dir}", flush=True)

    tracker = init_run(model="biot", pretrain_method="finetuned", modality=exp.modality,
                        split_id=exp.split_id, fold=fold_num, seed=args.seed, git_commit=git_commit)

    try:
        # Derived from exp.split_id (not args.split_id directly) so a resumed
        # run (--checkpoint_dir) keeps using the split file it actually started
        # with, even if --split_id isn't re-passed on resume. --split_path
        # always wins when given (including on resume -- pass the same value
        # again, same as --root), since exp.split_id alone can't express a
        # split file living outside sleepfm/configs/.
        split_path = args.split_path or os.path.join(REPO_ROOT, f"sleepfm/configs/dataset_split_{exp.split_id}.json")
        biot_kwargs = dict(fold_key=args.fold_key, hdf5_dir=args.hdf5_dir, skip_unscored=args.skip_unscored,
                           allow_missing_subjects=args.allow_missing_subjects)
        if args.labels_dir:
            biot_kwargs["labels_dir"] = args.labels_dir
        train_ds = BIOTSleepDataset(split_path, "train", args.modality, **biot_kwargs)
        val_ds = BIOTSleepDataset(split_path, "validation", args.modality, **biot_kwargs)
        print(f"[{args.modality}] train={len(train_ds)} val={len(val_ds)} "
              f"channels={train_ds.channels}", flush=True)

        shuffle_generator = None
        worker_init = None
        if args.seed is not None:
            shuffle_generator = torch.Generator()
            shuffle_generator.manual_seed(args.seed)
            worker_init = seed_worker

        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                                   num_workers=args.num_workers, drop_last=True,
                                   generator=shuffle_generator, worker_init_fn=worker_init)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                                 num_workers=args.num_workers, worker_init_fn=worker_init)
        _probe_x, _probe_y, _ = next(iter(train_loader))
        print(f"[{args.modality}] input batch shape: {tuple(_probe_x.shape)} "
              f"(batch, channels, samples)", flush=True)
        del _probe_x, _probe_y

        model = build_model(pretrained_path=args.pretrained_path).to(device)
        class_weights = compute_class_weights(train_ds).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

        start_epoch = 0
        best_val_f1 = -1.0
        best_epoch = 0
        patience_counter = 0

        latest_path = os.path.join(out_dir, "latest.pth")
        if os.path.exists(latest_path):
            # weights_only=False: best_val_f1 (sklearn f1_score, a numpy.float64)
            # is embedded in this dict, which PyTorch 2.6+'s weights_only=True
            # default rejects. Safe here -- our own checkpoint, not external data.
            checkpoint = torch.load(latest_path, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            start_epoch = checkpoint["epoch"] + 1
            best_val_f1 = checkpoint["best_val_f1"]
            best_epoch = checkpoint["best_epoch"]
            patience_counter = checkpoint["patience_counter"]
            print(f"Resumed from {latest_path}: starting at epoch {start_epoch + 1}, "
                  f"best_val_f1={best_val_f1:.4f} @ epoch {best_epoch}, "
                  f"patience_counter={patience_counter}", flush=True)
        else:
            with open(os.path.join(out_dir, "config.json"), "w") as f:
                json.dump(config_dict, f, indent=2)

        for epoch in range(start_epoch, args.epochs):
            train_loss, train_f1, _ = run_epoch(model, train_loader, device, optimizer, class_weights)
            val_loss, val_f1, val_per_class_f1 = run_epoch(model, val_loader, device, None, class_weights)

            marker = ""
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_epoch = epoch + 1
                patience_counter = 0
                torch.save(model.state_dict(), os.path.join(out_dir, "best.pth"))
                with open(os.path.join(out_dir, "config.json"), "w") as f:
                    json.dump(config_dict, f, indent=2)
                link_checkpoint_and_results(exp, fold_num, skip_checkpoint_side=args.no_checkpoint_link)
                tracker.mark_best(epoch + 1, val_f1, per_class_f1=val_per_class_f1)
                marker = " *"
            else:
                patience_counter += 1

            print(f"E{epoch + 1:03d} train_loss={train_loss:.4f} train_f1={train_f1:.4f} "
                  f"val_loss={val_loss:.4f} val_f1={val_f1:.4f}{marker}", flush=True)
            tracker.log_epoch(epoch + 1, train_metric=train_f1, val_metric=val_f1,
                               per_class_f1=val_per_class_f1)

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_f1": best_val_f1,
                "best_epoch": best_epoch,
                "patience_counter": patience_counter,
            }, latest_path)

            if patience_counter >= args.patience:
                print(f"Early stop at epoch {epoch + 1} (best={best_val_f1:.4f} @ epoch {best_epoch})")
                tracker.finish("COMPLETED (patience triggered)")
                break
        else:
            tracker.finish("COMPLETED (max epochs)")
    except Exception as e:
        tracker.finish_failed(e)
        raise

    print(f"Done. Best val macro F1 = {best_val_f1:.4f} @ epoch {best_epoch}")


if __name__ == "__main__":
    main()
