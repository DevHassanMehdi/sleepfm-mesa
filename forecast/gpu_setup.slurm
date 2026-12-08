#!/bin/bash
#SBATCH --account=project_2019517
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --job-name=forecast_gpu_setup
#SBATCH --output=/users/hamehd/projects/sleepfm-mesa/logs/forecast_gpu_setup_%j.log

# Builds a NEW venv for the 6-model forecasting pipeline, on top of the
# same base ARM/GH200 PyTorch container everything else in this project
# uses, WITHOUT touching /projappl/project_2019517/sleepfm_venv_arm (the
# shared venv -- explicitly off limits per the Gate 1/2 rules).
#
# --system-site-packages inherits torch/numpy/scipy/etc. from the base
# container; everything pip-installed below is a superset safety net for
# packages this pipeline's 6 encoders need that may not already be
# present there (pip no-ops on anything already satisfied).

set -e
cd /users/hamehd/projects/sleepfm-mesa
module use /appl/modulefiles/manual/aida/aarch64
module load python-pytorch/2.10

VENV=/scratch/project_2019517/forecast/venv_gpu
if [ ! -d "$VENV" ]; then
    python3 -m venv --system-site-packages "$VENV"
fi
source "$VENV/bin/activate"

# Gate 1/Gate 2 install plan -- confirmed-needed extras per model:
#   Hypnos:  huggingface-hub, safetensors, fsspec, pyedflib (safetensors/
#            fsspec/pyedflib already in the shared venv's own package
#            list per Gate 1 -- installed here too since this is a
#            separate venv that doesn't inherit from it)
#   SleepLM: ftfy, regex (confirmed required just to import open_clip,
#            even though we never call its text/caption path -- found
#            via an actual ModuleNotFoundError while testing). transformers
#            is NOT installed -- confirmed no `import transformers`
#            anywhere in the biosignals-encoder code path we use.
#   SingLEM: einops, timm, mne, scikit-learn, scipy
#   LaBraM:  timm, einops, mne, h5py
#   BIOT:    linear_attention_transformer, einops
#   TinySleepNet: no extra deps (our own architecture, torch only)
pip install --upgrade pip
pip install \
    huggingface-hub safetensors fsspec pyedflib \
    ftfy regex \
    einops timm mne h5py pandas scikit-learn scipy \
    linear_attention_transformer

cd /users/hamehd/projects/sleepfm-mesa
python3 -I -m pytest forecast/ -v

echo "========== GPU setup + full test suite done =========="
