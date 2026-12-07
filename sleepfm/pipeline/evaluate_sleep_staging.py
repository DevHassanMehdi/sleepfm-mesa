import click
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from torch.utils.data import DataLoader
from loguru import logger
import wandb
import yaml
import os

# Must be set before h5py is imported (via models.dataset) to take effect.
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

from datetime import datetime
import sys

SLEEPFM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(SLEEPFM_DIR)
sys.path.append(SLEEPFM_DIR)

from utils import *

from models.models import SleepEventLSTMClassifier
from models.dataset import SleepEventClassificationDataset as Dataset
from models.dataset import sleep_event_finetune_full_collate_fn as collate_fn
from tqdm import tqdm

torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)


@click.command("evaluate_sleep_staging")
@click.option("--config_path", type=str, default=os.path.join(SLEEPFM_DIR, "configs/config_finetune_sleep_events.yaml"))
@click.option("--channel_groups_path", type=str, default=os.path.join(SLEEPFM_DIR, "configs/channel_groups.json"))
@click.option("--output_path", type=str, required=True)
@click.option("--split", type=str, default="test")
@click.option("--dataset", type=str, default=None)
@click.option("--fold", type=int, default=0)
@click.option("--allow_missing_subjects", is_flag=True, default=False,
              help="Allow fewer subjects/files to load than the split lists for this "
                   "split name. Default off: a shortfall raises instead of silently "
                   "evaluating on fewer subjects than intended.")
def evaluate_sleep_staging(config_path, channel_groups_path, output_path, split, dataset, fold,
                           allow_missing_subjects):
    # Load configuration
    config = load_config(config_path)
    channel_groups = load_config(channel_groups_path)

    # Resolve relative config paths against the repo root so the script
    # works regardless of the current working directory.
    for key in ["data_path", "model_path", "split_path", "labels_path"]:
        if config.get(key) and not os.path.isabs(config[key]):
            config[key] = os.path.join(REPO_ROOT, config[key])

    if not os.path.isabs(output_path):
        output_path = os.path.join(REPO_ROOT, output_path)

    # Each fold's checkpoint lives in its own subdirectory (see
    # finetune_sleep_staging.py), so load from output_path/fold_{fold}.
    output_path = os.path.join(output_path, f"fold_{fold}")

    if "config.json" in os.listdir(output_path):
        config = load_data(os.path.join(output_path, "config.json"))
        config = rebase_old_home_paths(config)
    config["allow_missing_subjects"] = allow_missing_subjects

    # Set up logging
    logger.add("logs/evaluation_{time}.log", rotation="10 MB")
    logger.info("Loaded configuration file")

    # Set device
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available (torch.cuda.is_available() is False). "
            "Refusing to silently fall back to CPU/MPS -- check that the GPU "
            "module/container was loaded before this script started."
        )
    device = torch.device("cuda")
    logger.info(f"Using device: {device}")

    model_params = config['model_params']
    model_class = getattr(sys.modules[__name__], config['model'])
    logger.info(f"Model Class: {config['model']}")
    model = model_class(**model_params).to(device)
    model_name = type(model).__name__

    logger.info(f"Model initialized: {model_name}")
    total_layers, total_params = count_parameters(model)
    logger.info(f'Trainable parameters: {total_params / 1e6:.2f} million')
    logger.info(f'Number of layers: {total_layers}')

    logger.info(f'Loading Data...')

    # Load checkpoint
    checkpoint_path = os.path.join(output_path, "best.pth")
    if os.path.isfile(checkpoint_path):
        logger.info(f"Loading checkpoint '{checkpoint_path}'")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        # A saved checkpoint may or may not carry the "module." prefix
        # nn.DataParallel adds to every key, depending on how many GPUs
        # happened to be visible when the run that saved it was training
        # (finetune_sleep_staging.py auto-wraps the same way). Load into
        # the UNWRAPPED model -- stripping the prefix if present -- so
        # loading never depends on how many GPUs are visible right now;
        # only wrap in DataParallel afterward, which is purely a
        # multi-GPU work-splitting layer and does not change the loaded
        # weights or any computed output.
        if any(k.startswith("module.") for k in checkpoint):
            checkpoint = {k[len("module."):]: v for k, v in checkpoint.items()}
        model.load_state_dict(checkpoint)
        logger.info("Checkpoint loaded successfully")
    else:
        logger.error(f"Checkpoint '{checkpoint_path}' not found")
        return

    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
        logger.info(f"Using {torch.cuda.device_count()} GPUs")

    if dataset:
        config["dataset"] = dataset

    # New full_cohort scheme stores the 5 pickles directly under fold_N/,
    # filenames prefixed with a short split tag (val_*, test_*) so multiple
    # splits' outputs coexist under the same fold_N/ without a subfolder.
    # The split-file lookup key stays "validation" (matching every existing
    # split file's convention) -- only the pickle filename prefix is
    # shortened, since the two must be decoupled: KeyError results if you
    # pass "val" straight through as the dict key.
    file_prefix = {"validation": "val"}.get(split, split)
    save_path = output_path
    os.makedirs(save_path, exist_ok=True)

    # Initialize dataset and dataloaders
    test_dataset = Dataset(config, channel_groups, split=split)

    num_workers = config.get('num_workers', 4) 
    num_workers = 4
    logger.info(f'Number of workers: {num_workers}')

    batch_size = config.get('batch_size', 1)
    batch_size = 4
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_fn)

    logger.info(f'Data Loaded!')

    # Validation loop at the end of each epoch
    model.eval()
    val_loss = 0.0
    all_targets = []
    all_logits = []
    all_outputs = []
    all_masks = []
    all_paths = []

    count = 0
    with torch.no_grad():
        for (x_data, y_data, padded_matrix, structural_mask, hdf5_path_list) in tqdm(test_loader, desc="Evaluating"):
            x_data, y_data, padded_matrix, structural_mask, hdf5_path_list = x_data.to(device), y_data.to(device), padded_matrix.to(device), structural_mask.to(device), list(hdf5_path_list)
            outputs, mask = model(x_data, padded_matrix, structural_mask)
            all_targets.append(y_data.cpu().numpy())
            all_outputs.append(torch.softmax(outputs, dim=-1).cpu().numpy())
            all_logits.append(outputs.cpu().numpy())
            all_masks.append(mask.cpu().numpy())
            all_paths.append(hdf5_path_list)


    targets_path = os.path.join(save_path, f"{file_prefix}_all_targets.pickle")
    outputs_path = os.path.join(save_path, f"{file_prefix}_all_outputs.pickle")
    logits_path = os.path.join(save_path, f"{file_prefix}_all_logits.pickle")
    mask_path = os.path.join(save_path, f"{file_prefix}_all_masks.pickle")
    file_paths = os.path.join(save_path, f"{file_prefix}_all_paths.pickle")

    save_data(all_targets, targets_path)
    save_data(all_outputs, outputs_path)
    save_data(all_logits, logits_path)
    save_data(all_masks, mask_path)
    save_data(all_paths, file_paths)

    logger.info(f"All outputs saved at {outputs_path}")
    logger.info(f"Logits saved at {logits_path}")


if __name__ == "__main__":
    evaluate_sleep_staging()