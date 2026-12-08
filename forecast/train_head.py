"""Trains forecast/head.py's CausalGRUHead on pre-extracted embeddings
(forecast/extract_embeddings.py output) against targets v4
(forecast/build_targets_v4.py output).

fold5_v1 splits, --seed, early stopping on validation MAE. Scoring reuses
forecast/baselines.py's regression_metrics() (same L1/MSE/RMSE/R2-in-
minutes convention).

Loss: L1, computed only on valid, uncensored samples:
  - onset, duration: in_event_now[t] == 0  AND  the relevant *_censored == 0
  - remaining:        in_event_now[t] == 1  AND  remaining_censored == 0
  - every target additionally excludes stage[t] == -1 (Unscored) epochs,
    which v4 can produce (see build_targets_v4.py) and which have no
    reliable event membership at all.

--eval_test: evaluate and save test-set predictions/metrics. OFF BY
DEFAULT -- an exploration run (choosing model/K/fold/settings) must never
touch the test set; the Gate-2 exploration sweep (gpu_train_head_sweep.slurm)
relies on this default. Only gpu_train_final.slurm (chosen settings) passes
--eval_test.

--train_encoder: for TinySleepNet only (no pretrained weights to freeze),
trains forecast/encoders/tinysleepnet.py's CNN jointly with the head,
end-to-end, via RawEpochWindowDataset -- raw (per-epoch-resampled) windows
read straight from the causal EEG files, instead of WindowDataset reading
someone else's pre-extracted frozen embeddings.

GPU only (imports torch). Never run this on the login node.
"""
import argparse
import json
import os
import sys
import time

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# NOT adding forecast/encoders/ directly to sys.path here -- that would
# risk a bare `import hypnos` (etc.) elsewhere in the process colliding
# with forecast/encoders/hypnos.py's own filename (see Gate 2 notes /
# test_gpu_deferred.py). Importing as "encoders.tinysleepnet" below only
# needs forecast/ on sys.path.
from head import CausalGRUHead, output_names  # noqa: E402
from baselines import load_fold_splits, regression_metrics  # noqa: E402
from targets_loader import load_subject_data, build_window  # noqa: E402
from encoders.tinysleepnet import JointCNNHead, resample_window, EMBED_DIM as TSN_EMBED_DIM  # noqa: E402

EMBEDDINGS_ROOT = "/scratch/project_2019517/forecast/embeddings/mesa"
TARGETS_DIR = "/scratch/project_2019517/forecast/targets/mesa/v4"
EEG_CAUSAL_DIR = "/scratch/project_2019517/forecast/eeg_causal/mesa/v1"
OUT_ROOT = "/scratch/project_2019517/forecast/head_runs"
EPOCH_MIN = 30.0 / 60.0
EPOCH_SEC = 30
MESA_HZ = 128
SAMPLES_PER_EPOCH = MESA_HZ * EPOCH_SEC  # 3840


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class WindowDataset(Dataset):
    """One item = one decision epoch t in one subject: the last K
    embeddings up to and including t (left-zero-padded near the start of
    a recording), plus its 15 targets and their validity mask. Only
    epochs where at least one of the 15 targets is valid are included.

    Subjects in `subject_ids` with no embedding file on disk are skipped
    (with a warning) rather than raising -- useful whenever embeddings
    haven't been extracted for every fold subject yet (smoke runs,
    partial extraction jobs)."""

    def __init__(self, subject_ids, K, embeddings_dir):
        self.K = K
        self.embeddings = {}
        self.targets = {}
        self.masks = {}
        self.index = []  # (subject_id, t)
        skipped = []
        for sid in subject_ids:
            emb_path = os.path.join(embeddings_dir, f"{sid}.npz")
            if not os.path.exists(emb_path):
                skipped.append(sid)
                continue
            emb, _stage, targets, mask = load_subject_data(sid, embeddings_dir)
            self.embeddings[sid] = emb
            self.targets[sid] = targets
            self.masks[sid] = mask
            valid_t = np.nonzero(mask.any(axis=1))[0]
            self.index.extend((sid, int(t)) for t in valid_t)
        if skipped:
            print(f"WindowDataset: skipped {len(skipped)}/{len(subject_ids)} subjects "
                  f"with no embedding file in {embeddings_dir}", file=sys.stderr)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        sid, t = self.index[idx]
        window = build_window(self.embeddings[sid], t, self.K)
        return (
            torch.from_numpy(window),
            torch.from_numpy(self.targets[sid][t]),
            torch.from_numpy(self.masks[sid][t]),
        )


class RawEpochWindowDataset(Dataset):
    """TinySleepNet's --train_encoder counterpart to WindowDataset: same
    item shape and semantics (last K epochs up to and including t,
    left-zero-padded, plus targets/mask), but holding raw 128 Hz epochs
    read straight from the causal EEG files instead of pre-extracted
    embeddings. Each of the K epochs is resampled to 100 Hz independently
    in __getitem__ (resample_window -> encoders/tinysleepnet.py's
    resample_epoch, per-epoch only -- no cross-epoch state)."""

    def __init__(self, subject_ids, K, channel="EEG3"):
        self.K = K
        self.epochs = {}
        self.targets = {}
        self.masks = {}
        self.index = []
        skipped = []
        for sid in subject_ids:
            eeg_path = os.path.join(EEG_CAUSAL_DIR, f"{sid}.hdf5")
            if not os.path.exists(eeg_path):
                skipped.append(sid)
                continue
            with h5py.File(eeg_path, "r") as hdf:
                signal = hdf[channel][:].astype(np.float32)
            n_epochs = len(signal) // SAMPLES_PER_EPOCH
            signal = signal[: n_epochs * SAMPLES_PER_EPOCH].reshape(n_epochs, SAMPLES_PER_EPOCH)

            _, _stage, targets, mask = load_subject_data(sid, embeddings_dir=None)
            n = min(n_epochs, len(targets))
            self.epochs[sid] = signal[:n]
            self.targets[sid] = targets[:n]
            self.masks[sid] = mask[:n]
            valid_t = np.nonzero(mask[:n].any(axis=1))[0]
            self.index.extend((sid, int(t)) for t in valid_t)
        if skipped:
            print(f"RawEpochWindowDataset: skipped {len(skipped)}/{len(subject_ids)} subjects "
                  f"with no causal-EEG file in {EEG_CAUSAL_DIR}", file=sys.stderr)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        sid, t = self.index[idx]
        window_128 = build_window(self.epochs[sid], t, self.K)  # [K, 3840]
        window_100 = resample_window(window_128)                # [K, 3000]
        return (
            torch.from_numpy(window_100),
            torch.from_numpy(self.targets[sid][t]),
            torch.from_numpy(self.masks[sid][t]),
        )


def masked_l1_loss(pred, target, mask):
    diff = (pred - target).abs() * mask.float()
    denom = mask.float().sum().clamp_min(1.0)
    return diff.sum() / denom


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_pred, all_target, all_mask = [], [], []
    for window, target, mask in loader:
        window, target = window.to(device), target.to(device)
        pred = model(window).cpu().numpy()
        all_pred.append(pred)
        all_target.append(target.numpy())
        all_mask.append(mask.numpy())
    pred = np.concatenate(all_pred)
    target = np.concatenate(all_target)
    mask = np.concatenate(all_mask)

    names = output_names()
    per_output = {}
    for i, name in enumerate(names):
        m = mask[:, i]
        if m.sum() == 0:
            per_output[name] = dict(mae=float("nan"), rmse=float("nan"), r2=float("nan"), n=0)
            continue
        # target/pred are already in minutes; regression_metrics expects
        # epochs and re-applies EPOCH_MIN itself, so divide back first.
        metrics = regression_metrics(target[m, i] / EPOCH_MIN, pred[m, i] / EPOCH_MIN)
        metrics["n"] = int(m.sum())
        per_output[name] = metrics
    mean_mae = float(np.nanmean([v["mae"] for v in per_output.values()]))
    return per_output, mean_mae, pred, target, mask


def build_datasets(args, train_ids, val_ids, test_ids):
    if args.train_encoder:
        train_ds = RawEpochWindowDataset(train_ids, args.K, args.channel)
        val_ds = RawEpochWindowDataset(val_ids, args.K, args.channel)
        test_ds = RawEpochWindowDataset(test_ids, args.K, args.channel) if args.eval_test else None
        embed_dim = TSN_EMBED_DIM
    else:
        embeddings_dir = args.embeddings_dir or os.path.join(
            EMBEDDINGS_ROOT, f"{args.model}_{args.channel}_v1")
        train_ds = WindowDataset(train_ids, args.K, embeddings_dir)
        val_ds = WindowDataset(val_ids, args.K, embeddings_dir)
        test_ds = WindowDataset(test_ids, args.K, embeddings_dir) if args.eval_test else None
        embed_dim = next(iter(train_ds.embeddings.values())).shape[1]
    return train_ds, val_ds, test_ds, embed_dim


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True,
                         choices=["biot", "labram", "hypnos", "sleeplm", "singlem", "tinysleepnet"])
    parser.add_argument("--channel", default="EEG3", choices=["EEG1", "EEG2", "EEG3"])
    parser.add_argument("--fold", required=True, help="e.g. fold_0")
    parser.add_argument("--K", type=int, required=True, choices=[2, 5, 10, 20, 40, 60])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max_epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--embeddings_dir", default=None)
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--train_encoder", action="store_true",
                         help="TinySleepNet only: train the CNN encoder jointly with the "
                              "head instead of reading pre-extracted frozen embeddings.")
    parser.add_argument("--eval_test", action="store_true",
                         help="Evaluate and save test-set predictions/metrics. Off by "
                              "default -- exploration runs must never touch the test set.")
    parser.add_argument("--limit_subjects", type=int, default=None,
                         help="Truncate each split to its first N subjects (sorted) -- "
                              "for smoke-testing only, not real runs.")
    args = parser.parse_args()

    if args.train_encoder and args.model != "tinysleepnet":
        raise ValueError("--train_encoder is only defined for tinysleepnet")

    set_seed(args.seed)
    device = args.device

    fold_splits = load_fold_splits()[args.fold]
    train_ids = sorted(fold_splits["train"])
    val_ids = sorted(fold_splits["validation"])
    test_ids = sorted(fold_splits["test"])
    if args.limit_subjects is not None:
        train_ids = train_ids[: args.limit_subjects]
        val_ids = val_ids[: args.limit_subjects]
        test_ids = test_ids[: args.limit_subjects]

    train_ds, val_ds, test_ds, embed_dim = build_datasets(args, train_ids, val_ids, test_ids)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False) if args.eval_test else None

    if args.train_encoder:
        model = JointCNNHead(embed_dim=embed_dim, hidden_size=args.hidden_size).to(device)
    else:
        model = CausalGRUHead(embed_dim=embed_dim, hidden_size=args.hidden_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_mae = float("inf")
    best_state = None
    epochs_without_improvement = 0
    history = []

    for epoch in range(args.max_epochs):
        model.train()
        t0 = time.time()
        total_loss = 0.0
        for window, target, mask in train_loader:
            window, target, mask = window.to(device), target.to(device), mask.to(device)
            pred = model(window)
            loss = masked_l1_loss(pred, target, mask)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * window.size(0)
        train_loss = total_loss / len(train_ds)

        _, val_mae, _, _, _ = evaluate(model, val_loader, device)
        history.append(dict(epoch=epoch, train_loss=train_loss, val_mae=val_mae, seconds=time.time() - t0))
        print(f"epoch {epoch}: train_loss={train_loss:.4f} val_mae={val_mae:.4f}")

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping at epoch {epoch} (no improvement for {args.patience} epochs)")
                break

    model.load_state_dict(best_state)

    out_dir = args.out_dir or os.path.join(
        OUT_ROOT, f"{args.model}_{args.channel}_K{args.K}_{args.fold}_seed{args.seed}")
    os.makedirs(out_dir, exist_ok=True)
    torch.save(best_state, os.path.join(out_dir, "best_model.pt"))

    results = dict(
        model=args.model, channel=args.channel, fold=args.fold, K=args.K, seed=args.seed,
        train_encoder=args.train_encoder, eval_test=args.eval_test,
        best_val_mae=best_val_mae, history=history,
    )

    if args.eval_test:
        test_per_output, test_mean_mae, test_pred, test_target, test_mask = evaluate(model, test_loader, device)
        np.savez_compressed(
            os.path.join(out_dir, "test_predictions.npz"),
            pred=test_pred, target=test_target, mask=test_mask,
            subject_order=np.array([sid for sid, _ in test_ds.index], dtype=object),
            epoch_index=np.array([t for _, t in test_ds.index], dtype=np.int64),
        )
        results["test_mean_mae"] = test_mean_mae
        results["test_per_output"] = test_per_output
        print(f"Done. best_val_mae={best_val_mae:.4f} test_mean_mae={test_mean_mae:.4f} -> {out_dir}")
    else:
        print(f"Done. best_val_mae={best_val_mae:.4f} (test not evaluated) -> {out_dir}")

    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)


if __name__ == "__main__":
    main()
