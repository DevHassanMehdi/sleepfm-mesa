import click
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from loguru import logger
import wandb
import yaml
import os
import random
import subprocess

# Must be set before h5py is imported (via models.dataset) to take effect.
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

from datetime import datetime
import sys

SLEEPFM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(SLEEPFM_DIR)
sys.path.append(SLEEPFM_DIR)

from utils import *
from experiment_paths import new_experiment, link_checkpoint_and_results
from run_tracking import init_run
from models.models import SleepEventLSTMClassifier
from models.dataset import SleepEventClassificationDataset as Dataset
from models.dataset import sleep_event_finetune_full_collate_fn as collate_fn
from tqdm import tqdm
import pandas as pd
import numpy as np
import torch.nn.functional as F
from sklearn.metrics import f1_score

torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)


def require_cuda():
    """Fail fast if CUDA is not available, instead of silently falling back
    to CPU/MPS (e.g. a forgotten `module load` leaving torch.cuda.is_available()
    False) -- a CPU run of this model is many hours slower per epoch and would
    burn a job's wall-clock budget without anyone noticing until too late."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available (torch.cuda.is_available() is False). "
            "Refusing to silently fall back to CPU/MPS -- check that the GPU "
            "module/container was loaded before this script started."
        )


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    """Pass as DataLoader(..., worker_init_fn=seed_worker) alongside a
    seeded generator= so each DataLoader worker process gets its own
    deterministic RNG state instead of inheriting an identical fork of
    whatever state the parent process happened to be in."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def masked_cross_entropy_loss(outputs, y_data, mask, device):
    # Reshape outputs and labels to (B * seq_len, num_classes) and (B * seq_len,)
    B, seq_len, num_classes = outputs.shape
    outputs = outputs.reshape(B * seq_len, num_classes)
    y_data = y_data.reshape(B * seq_len).long()  # Convert y_data to Long for cross_entropy
    mask = mask.reshape(B * seq_len)

    # Inverse-frequency class weights computed from actual label distribution
    # Wake: 20.3% (14013), N1: 30.1% (20783), N2: 34.4% (23720), N3: 9.4% (6518), REM: 5.8% (4008)
    counts = torch.tensor([14013, 20783, 23720, 6518, 4008], dtype=torch.float32, device=device)
    total = counts.sum()
    weights_tensor = total / (num_classes * counts)
    # Normalize so mean weight = 1.0
    weights_tensor = weights_tensor / weights_tensor.mean()

    loss = F.cross_entropy(outputs, y_data, weight=weights_tensor, reduction='none')

    loss = loss * (mask == 0).float()

    loss = loss.sum() / (mask == 0).float().sum()

    return loss


@click.command("finetune_sleep_staging")
@click.option("--config_path", type=str, default=os.path.join(SLEEPFM_DIR, "configs/config_finetune_sleep_events.yaml"))
@click.option("--channel_groups_path", type=str, default=os.path.join(SLEEPFM_DIR, "configs/channel_groups.json"))
@click.option("--checkpoint_path", type=str, default=None)
@click.option("--split_path", type=str, default=None,
              help="Explicit split file path. Overrides --split_id if both are given.")
@click.option("--hdf5_dir", type=str, default=None,
              help="Override the MESA HDF5 directory (default: config's own "
                   "data_path, the 350-subject Puhti-era path). Pass the "
                   "full-cohort path for full-cohort fine-tuning.")
@click.option("--train_split", type=str, default="train")
@click.option("--fold", type=int, default=0)
@click.option("--pretrain_approach", type=str, default=None,
              help="Encoder pretraining approach (e.g. spectral, combined, fromscratch). "
                   "Auto-detected from model_path if omitted, but explicit is strongly preferred.")
@click.option("--split_id", type=str, default="fold10_v1",
              help="Selects which split file to use -- resolves to "
                   "sleepfm/configs/dataset_split_{split_id}.json (e.g. "
                   "'fold5_v1' -> dataset_split_fold5_v1.json) unless "
                   "--split_path is also given. Also used for the "
                   "full_cohort experiment naming scheme.")
@click.option("--timestamp", type=str, default=None,
              help="Override the auto-generated YYYY-MM-DD_HHMM timestamp "
                   "component of the experiment name, so a caller (e.g. a "
                   "SLURM script chaining evaluate_sleep_staging.py / "
                   "compute_metrics.py afterward) knows the exact "
                   "checkpoint_dir path without parsing stdout.")
@click.option("--patience", type=int, default=50,
              help="Early-stopping patience (epochs with no val-F1 "
                   "improvement before stopping). Default 50 matches this "
                   "script's previous hardcoded behavior exactly, so every "
                   "existing invocation (including the finished 90-run "
                   "benchmark) is unaffected unless this flag is passed "
                   "explicitly.")
@click.option("--root", type=str, default=None,
              help="Override where checkpoint_dir/results_dir are rooted "
                   "(see experiment_paths.ExperimentID.root) -- redirects "
                   "BOTH away from checkpoints/full_cohort/ and "
                   "experiments_full_cohort/full_cohort/ into this directory "
                   "instead, keeping the same naming underneath it. Default "
                   "(omitted) preserves existing behavior exactly.")
@click.option("--split_tmp_dir", type=str, default=None,
              help="Override where the intermediate per-fold flat split file "
                   "is written (default: data/mesa/, i.e. "
                   "/scratch/project_2019517/sleepfm-data/mesa/ via the "
                   "data/ symlink -- gitignored, but group-readable and "
                   "MESA-specific, not owner-only). This file is a full "
                   "{train, validation, test} listing of every file in the "
                   "dataset, so it must go somewhere owner-only for any "
                   "dataset whose record names can't be shared. Default "
                   "(omitted) preserves existing behavior exactly.")
@click.option("--allow_missing_subjects", is_flag=True, default=False,
              help="Allow fewer subjects/files to load than the split lists for a "
                   "given split name. Default off: a shortfall raises instead of "
                   "silently training/evaluating on fewer subjects than intended.")
@click.option("--seed", type=int, default=None,
              help="Seeds python/numpy/torch/CUDA, the training DataLoader's "
                   "shuffle generator, and per-worker RNGs for reproducibility. "
                   "Default (omitted) preserves existing behavior exactly: no "
                   "seeding call is made, regardless of the config's own "
                   "(otherwise unused) 'seed' field.")
@click.option("--no_checkpoint_link", is_flag=True, default=False,
              help="Never write into this run's own checkpoint-folder config.json "
                   "from link_checkpoint_and_results (only the results-side "
                   "config.json is written). Default False preserves existing "
                   "behavior exactly.")
def finetune_sleep_staging(config_path, channel_groups_path, checkpoint_path, split_path, hdf5_dir, train_split, fold, pretrain_approach, split_id, timestamp, patience, root, split_tmp_dir, allow_missing_subjects, seed, no_checkpoint_link):
    # Load configuration
    config = load_config(config_path)
    channel_groups = load_config(channel_groups_path)

    # Resolve relative config paths against the repo root so the script
    # works regardless of the current working directory.
    for key in ["data_path", "model_path", "split_path", "labels_path"]:
        if config.get(key) and not os.path.isabs(config[key]):
            config[key] = os.path.join(REPO_ROOT, config[key])

    if hdf5_dir:
        config["data_path"] = hdf5_dir

    prefix = config["labels_path"].split("/")[-1]
    current_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # --split_id genuinely drives split-file resolution (not just cosmetic
    # experiment naming) unless --split_path explicitly overrides it.
    if split_path is None:
        split_path = os.path.join(SLEEPFM_DIR, f"configs/dataset_split_{split_id}.json")
    if not os.path.isabs(split_path):
        split_path = os.path.join(REPO_ROOT, split_path)
    config["split_path"] = split_path

    # Select the requested fold from the N-fold split and write it out as a
    # flat {train, validation, test} split for the dataset class to consume.
    # The intermediate filename must be unique per running process: it used
    # to be keyed on `fold` alone, so a fold5_v1 run and a fold10_v1 run
    # sharing the same fold number (e.g. both fold_0) running concurrently
    # would clobber each other's file and silently train/eval on the wrong
    # split's data. PID guarantees no collision regardless of which
    # split_id/fold combinations happen to overlap across concurrent jobs.
    full_split = load_data(config["split_path"])
    fold_split = full_split[f"fold_{fold}"]
    _split_tmp_base = split_tmp_dir if split_tmp_dir else os.path.join(REPO_ROOT, "data/mesa")
    os.makedirs(_split_tmp_base, exist_ok=True)
    fold_split_path = os.path.join(
        _split_tmp_base, f"dataset_split_{split_id}_fold{fold}_{os.getpid()}.json"
    )
    save_data(fold_split, fold_split_path)
    config["split_path"] = fold_split_path

    split_path = config["split_path"]
    channel_like = config["channel_like"]
    channel_like_string = "_".join(channel_like)

    dataset_prefix = "_".join(config["dataset"].split(","))

    if checkpoint_path:
        output = checkpoint_path
        config = load_data(os.path.join(output, "config.json"))
        config = rebase_old_home_paths(config)
        # channel_like_string above was computed from THIS invocation's
        # --config_path (defaults to config_finetune_sleep_events.yaml if not
        # passed) -- stale/unrelated to the resumed run once config gets
        # reloaded from the checkpoint's own config.json here. Recompute from
        # the reloaded config so the tracker (and anything else using
        # channel_like_string below) reflects the actual resumed run's
        # modality, not whatever the default/incidental --config_path had.
        # Confirmed via testing: without this fix, a resume invoked without
        # --config_path resolved modality as "BAS" (the default config's
        # channel_like) instead of the checkpoint's real "EEG_ONLY".
        if "channel_like" in config:
            channel_like_string = "_".join(config["channel_like"])
        exp = None
    else:
        if pretrain_approach is None:
            mp = config.get("model_path", "")
            if "fromscratch_eegonly" in mp or "fromscratch" in mp:
                pretrain_approach = "fromscratch"
            elif "spectral" in mp:
                pretrain_approach = "spectral"
            elif "combined" in mp:
                pretrain_approach = "combined"
            else:
                pretrain_approach = "unknown"
            logger.warning(
                f"--pretrain_approach not provided; auto-detected '{pretrain_approach}' "
                f"from model_path. Pass --pretrain_approach explicitly to suppress this warning."
            )
        exp = new_experiment(
            model="sleepfm",
            modality=channel_like_string,
            pretrain_method=pretrain_approach,
            split_id=split_id,
            timestamp=timestamp,
            root=root,
        )
        output = str(exp.fold_dir(fold))
        os.makedirs(output, exist_ok=True)
        print(f"\n>>> OUTPUT PATH: {output}\n", flush=True)
        print(f">>> RESULTS DIR: {exp.results_dir}\n", flush=True)
        logger.info(f"Output path: {output}")

    config["allow_missing_subjects"] = allow_missing_subjects

    # config["seed"] previously existed as a static, unapplied field (always
    # 42 regardless of whether any seeding actually happened). Overwrite it
    # with the truth: the actual --seed value used for THIS run (None if the
    # flag was omitted), so config.json never implies seeding that didn't
    # happen. git_commit is recorded unconditionally -- cheap, and useful
    # provenance for every run, not just seeded ones.
    git_commit = get_git_commit()
    config["seed"] = seed
    config["git_commit"] = git_commit

    if seed is not None:
        set_seed(seed)
        logger.info(f"Reproducibility: seed={seed} applied to python/numpy/torch/CUDA; "
                    f"cudnn.deterministic={torch.backends.cudnn.deterministic}")
        logger.info(
            "Randomness sources and what --seed controls: "
            "(1) model head initialization (SleepEventLSTMClassifier's "
            "AttentionPooling/TransformerEncoder/LSTM/Linear layers, freshly "
            "initialized at construction) -- controlled by torch.manual_seed + "
            "torch.cuda.manual_seed_all; "
            "(2) training data order (train_loader shuffle=True) -- controlled "
            "by an explicit per-run torch.Generator seeded from --seed; "
            "(3) dropout masks during training (AttentionPooling/"
            "TransformerEncoder/LSTM dropout) -- controlled by the CUDA RNG via "
            "torch.cuda.manual_seed_all; "
            "(4) DataLoader worker processes (num_workers>0) -- controlled by "
            "worker_init_fn, seeded deterministically per worker. "
            "The frozen pretrained encoder (model_path) is not reinitialized "
            "here and has no randomness of its own at fine-tuning time; no "
            "data augmentation or random subsampling is used by this script."
        )
    else:
        logger.info("Reproducibility: no --seed given; training is unseeded (existing behavior).")

    # exp is None only on the --checkpoint_path resume branch, which doesn't
    # preserve pretrain_approach/split_id as robustly as the --checkpoint_dir
    # convention used by finetune_biot.py/finetune_labram.py/finetune_sensorlm.py
    # -- fall back to the function's own already-resolved locals in that case.
    tracker = init_run(
        model="sleepfm",
        pretrain_method=(exp.pretrain_method if exp is not None else (pretrain_approach or "unknown")),
        modality=(exp.modality if exp is not None else channel_like_string),
        split_id=(exp.split_id if exp is not None else split_id),
        fold=fold,
        seed=seed,
        git_commit=git_commit,
    )

    try:
      # Set device
      require_cuda()
      device = torch.device("cuda")

      # Initialize model
      model_params = config['model_params']
      model_class = getattr(sys.modules[__name__], config['model'])
      model = model_class(**model_params).to(device)
      model_name = type(model).__name__

      if torch.cuda.device_count() > 1:
          model = nn.DataParallel(model)

      total_layers, total_params = count_parameters(model)
      logger.info(f"Device: {device.type} | Model: {model_name} | Params: {total_params / 1e6:.2f}M")

      # Initialize dataset and dataloaders
      batch_size = config.get('batch_size', 1)
      num_workers = config.get('num_workers', 4)

      train_dataset = Dataset(config, channel_groups, split=train_split)
      val_dataset = Dataset(config, channel_groups, split="validation")

      # Only meaningful when --seed is given: an explicit generator for the
      # shuffling sampler (so train-data order doesn't depend on whatever
      # state the global torch RNG happens to be in by this point) and a
      # worker_init_fn so num_workers>0 doesn't give every worker an
      # identical fork of the same RNG state. No-op either way when --seed
      # is omitted (generator=None, worker_init_fn=None -- default DataLoader
      # behavior, unchanged).
      shuffle_generator = None
      worker_init = None
      if seed is not None:
          shuffle_generator = torch.Generator()
          shuffle_generator.manual_seed(seed)
          worker_init = seed_worker

      train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                                 collate_fn=collate_fn, generator=shuffle_generator, worker_init_fn=worker_init)
      val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                               collate_fn=collate_fn, worker_init_fn=worker_init)

      logger.info(f"Data: fold={fold} | train={len(train_dataset)} | val={len(val_dataset)}")

      # Optimizer and loss function
      num_epochs = config.get('epochs', 500)
      optimizer = optim.AdamW(model.parameters(), lr=config['lr'])
      scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)

      start_epoch = 0
      if checkpoint_path:
          checkpoint_path = os.path.join(output, "checkpoint.pth")
          if os.path.isfile(checkpoint_path):
              checkpoint = torch.load(checkpoint_path)
              start_epoch = checkpoint['epoch']
              model.load_state_dict(checkpoint['model_state_dict'])
              optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

      # Set up Weights & Biases
      if config["use_wandb"]:
          current_timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
          wandb.init(project="PSG-fm", name=f"run_at_{current_timestamp}", config=config)

      # Training loop
      best_val_f1 = -float('inf')
      best_epoch = 0
      patience_counter = 0
      # was hardcoded at 50; now the --patience CLI option (default 50, so
      # unchanged unless passed explicitly -- see its help text above)

      class_abbrev = ['W', 'N1', 'N2', 'N3', 'R']

      for epoch in range(start_epoch, num_epochs):
        model.train()
        running_loss = 0.0
        train_preds, train_targets, train_masks = [], [], []
        for x_data, y_data, padded_matrix, structural_mask, hdf5_path_list in train_loader:
            x_data, y_data, padded_matrix, structural_mask = x_data.to(device), y_data.to(device), padded_matrix.to(device), structural_mask.to(device)
            outputs, mask = model(x_data, padded_matrix, structural_mask)
            loss = masked_cross_entropy_loss(outputs, y_data, mask, device)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            running_loss += loss.item()
            train_preds.append(outputs.argmax(dim=2).detach().cpu().numpy())
            train_targets.append(y_data.detach().cpu().numpy())
            train_masks.append(mask.detach().cpu().numpy())

        train_loss = running_loss / len(train_loader)

        # Train macro F1 (masked, same convention as validation below)
        train_preds_flat = np.concatenate([p.flatten() for p in train_preds])
        train_targets_flat = np.concatenate([t.flatten() for t in train_targets])
        train_masks_flat = np.concatenate([m.flatten() for m in train_masks])
        train_valid_mask = train_masks_flat == 0
        train_f1 = f1_score(train_targets_flat[train_valid_mask], train_preds_flat[train_valid_mask],
                             average='macro', zero_division=0)

        # Validation loop at the end of each epoch
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_targets = []
        all_masks = []
        with torch.no_grad():
            for x_data, y_data, padded_matrix, structural_mask, _ in val_loader:
                x_data, y_data, padded_matrix, structural_mask = x_data.to(device), y_data.to(device), padded_matrix.to(device), structural_mask.to(device)
                outputs, mask = model(x_data, padded_matrix, structural_mask)
                loss = masked_cross_entropy_loss(outputs, y_data, mask, device)
                val_loss += loss.item()
                all_preds.append(outputs.argmax(dim=2).cpu().numpy())
                all_targets.append(y_data.cpu().numpy())
                all_masks.append(mask.cpu().numpy())

        val_loss /= len(val_loader)

        # Compute F1 scores on valid (unmasked) predictions
        all_preds_flat = np.concatenate([p.flatten() for p in all_preds])
        all_targets_flat = np.concatenate([t.flatten() for t in all_targets])
        all_masks_flat = np.concatenate([m.flatten() for m in all_masks])
        valid_mask = all_masks_flat == 0
        all_preds_valid = all_preds_flat[valid_mask]
        all_targets_valid = all_targets_flat[valid_mask]

        val_f1 = f1_score(all_targets_valid, all_preds_valid, average='macro', zero_division=0)
        per_class_f1 = f1_score(all_targets_valid, all_preds_valid, average=None, zero_division=0)

        # Format per-class F1 scores
        per_class_str = " ".join([f"{abbr}={f1:.2f}" for abbr, f1 in zip(class_abbrev, per_class_f1)])

        # Plain text epoch log
        best_marker = " *" if val_f1 > best_val_f1 else ""
        epoch_log = f"E{epoch + 1:03d} loss={train_loss:.3f} vl={val_loss:.3f} vf1={val_f1:.3f} | {per_class_str}{best_marker}"
        logger.info(epoch_log)
        tracker.log_epoch(epoch + 1, train_metric=train_f1, val_metric=val_f1,
                           per_class_f1=per_class_f1)

        # Log to wandb if enabled
        if config["use_wandb"]:
            wandb.log({
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_f1": val_f1,
                "epoch": epoch + 1
            })

        # Early stopping
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch + 1
            patience_counter = 0
            best_model_path = os.path.join(output, "best.pth")
            torch.save(model.state_dict(), best_model_path)
            save_data(config, os.path.join(output, "config.json"))
            tracker.mark_best(epoch + 1, val_f1, per_class_f1=per_class_f1)
            if exp is not None:
                # fold_num=fold: results_dir is experiment-level (shared by
                # every fold of the same model/modality/split_id/timestamp),
                # so cross-linking at the top level would let concurrently
                # running folds clobber each other's link -- the same
                # collision class already found and fixed for
                # BIOT/LaBraM/SensorLM. fold_dir(fold)/config.json (written
                # just above) is already the authoritative per-fold copy.
                link_checkpoint_and_results(exp, fold_num=fold, skip_checkpoint_side=no_checkpoint_link)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"E{epoch + 1} Early stop | best_f1={best_val_f1:.3f} @ epoch {best_epoch}")
                tracker.finish("COMPLETED (patience triggered)")
                break

        scheduler.step()
        model.train()
      else:
        tracker.finish("COMPLETED (max epochs)")
    except Exception as e:
        tracker.finish_failed(e)
        raise

if __name__ == "__main__":
    finetune_sleep_staging()