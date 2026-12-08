#!/bin/bash
#SBATCH --account=project_2019517
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --time=04:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-24%12
#SBATCH --job-name=forecast_train_head_final
#SBATCH --output=/users/hamehd/projects/sleepfm-mesa/logs/forecast_train_head_final_%A_%a.log

# FINAL run, chosen settings only -- all 5 folds, seeds 1-5, WITH
# --eval_test (this is the only script in the pipeline that's meant to
# touch the test set at all). Settings are placeholders: fill in MODEL
# and K from gpu_train_head_sweep.slurm's exploration results
# (/scratch/project_2019517/forecast/head_runs_explore/*/results.json,
# best validation MAE) before submitting this.
#
# 1 chosen model x 1 chosen K x 5 folds x 5 seeds = 25 tasks.

set -e
cd /users/hamehd/projects/sleepfm-mesa
module use /appl/modulefiles/manual/aida/aarch64
module load python-pytorch/2.10
source /scratch/project_2019517/forecast/venv_gpu/bin/activate

# --- PLACEHOLDERS: fill in after reviewing the exploration sweep ---
MODEL="REPLACE_ME"          # e.g. biot | labram | hypnos | sleeplm | singlem | tinysleepnet
K="REPLACE_ME"               # one of 2 5 10 20 40 60
TRAIN_ENCODER_FLAG=""        # set to "--train_encoder" if MODEL=tinysleepnet, else leave empty
# --------------------------------------------------------------------

FOLDS=(fold_0 fold_1 fold_2 fold_3 fold_4)
SEEDS=(1 2 3 4 5)
N_SEED=${#SEEDS[@]}  # 5

task=$SLURM_ARRAY_TASK_ID
fold_idx=$(( task / N_SEED ))
seed_idx=$(( task % N_SEED ))
FOLD=${FOLDS[$fold_idx]}
SEED=${SEEDS[$seed_idx]}

if [ "$MODEL" = "REPLACE_ME" ] || [ "$K" = "REPLACE_ME" ]; then
    echo "ERROR: fill in MODEL and K (and TRAIN_ENCODER_FLAG if needed) from the" >&2
    echo "exploration sweep's results before submitting this script." >&2
    exit 1
fi

echo "=== final task $task: model=$MODEL K=$K fold=$FOLD seed=$SEED (test scoring ON) ==="
python3 -I forecast/train_head.py \
    --model "$MODEL" --channel EEG3 --fold "$FOLD" --K "$K" --seed "$SEED" --eval_test $TRAIN_ENCODER_FLAG \
    --out_dir "/scratch/project_2019517/forecast/head_runs_final/${MODEL}_EEG3_K${K}_${FOLD}_seed${SEED}"

echo "========== DONE final task $task (fold=$FOLD seed=$SEED) =========="
