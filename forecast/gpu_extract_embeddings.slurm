#!/bin/bash
#SBATCH --account=project_2019517
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --time=12:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --array=0-4
#SBATCH --job-name=forecast_extract_embeddings
#SBATCH --output=/users/hamehd/projects/sleepfm-mesa/logs/forecast_extract_%A_%a.log

# Full embedding extraction, all 2056 MESA subjects, channel EEG3, one
# array task per encoder (5 frozen-weight models -> array=0-4). Run only
# after gpu_setup.slurm (venv + tests) and gpu_smoke.slurm have both passed.
#
# TinySleepNet deliberately excluded (Gate 2): it has no pretrained
# weights, so a frozen-embedding extraction pass would just be
# meaningless random-init noise. It's trained end-to-end instead, via
# train_head.py --train_encoder (see gpu_train_head_sweep.slurm /
# gpu_train_final.slurm).

set -e
cd /users/hamehd/projects/sleepfm-mesa
module use /appl/modulefiles/manual/aida/aarch64
module load python-pytorch/2.10
source /scratch/project_2019517/forecast/venv_gpu/bin/activate

MODELS=(biot labram hypnos sleeplm singlem)
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}

echo "=== extracting embeddings: model=$MODEL channel=EEG3 ==="
python3 -I forecast/extract_embeddings.py \
    --model "$MODEL" --channel EEG3 --skip_existing

echo "========== DONE model=$MODEL =========="
