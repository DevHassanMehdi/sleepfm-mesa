#!/bin/bash
#SBATCH --account=project_2019517
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --time=04:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-35%12
#SBATCH --job-name=forecast_train_head_explore
#SBATCH --output=/users/hamehd/projects/sleepfm-mesa/logs/forecast_train_head_explore_%A_%a.log

# EXPLORATION sweep for choosing model/K settings. fold_1 ONLY, seed 1,
# scored on VALIDATION only -- --eval_test is never passed, so no task
# here ever touches the test set (train_head.py's --eval_test defaults to
# off; this script relies on that default rather than re-asserting it).
#
# 5 frozen-weight encoders x 6 K values = 30 runs, plus TinySleepNet's own
# 6 K values trained end-to-end (--train_encoder) = 36 tasks total.
#
# Run only after gpu_extract_embeddings.slurm has completed for the 5
# frozen-weight models. Chosen settings go into gpu_train_final.slurm
# (all 5 folds, seeds 1-5, --eval_test) -- NOT this script.

set -e
cd /users/hamehd/projects/sleepfm-mesa
module use /appl/modulefiles/manual/aida/aarch64
module load python-pytorch/2.10
source /scratch/project_2019517/forecast/venv_gpu/bin/activate

FOLD=fold_1
SEED=1

MODELS=(biot labram hypnos sleeplm singlem)  # frozen-embedding models
KS=(2 5 10 20 40 60)
N_K=${#KS[@]}  # 6

task=$SLURM_ARRAY_TASK_ID

if [ "$task" -lt 30 ]; then
    model_idx=$(( task / N_K ))
    k_idx=$(( task % N_K ))
    MODEL=${MODELS[$model_idx]}
    K=${KS[$k_idx]}
    echo "=== exploration task $task: model=$MODEL K=$K fold=$FOLD seed=$SEED ==="
    python3 -I forecast/train_head.py \
        --model "$MODEL" --channel EEG3 --fold "$FOLD" --K "$K" --seed "$SEED" \
        --out_dir "/scratch/project_2019517/forecast/head_runs_explore/${MODEL}_EEG3_K${K}_${FOLD}_seed${SEED}"
else
    k_idx=$(( task - 30 ))
    K=${KS[$k_idx]}
    echo "=== exploration task $task: model=tinysleepnet (--train_encoder) K=$K fold=$FOLD seed=$SEED ==="
    python3 -I forecast/train_head.py \
        --model tinysleepnet --train_encoder --channel EEG3 --fold "$FOLD" --K "$K" --seed "$SEED" \
        --out_dir "/scratch/project_2019517/forecast/head_runs_explore/tinysleepnet_EEG3_K${K}_${FOLD}_seed${SEED}"
fi

echo "========== DONE exploration task $task =========="
