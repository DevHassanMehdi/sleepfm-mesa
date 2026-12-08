#!/bin/bash
#SBATCH --account=project_2019517
#SBATCH --partition=small
#SBATCH --time=00:40:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=1
#SBATCH --array=0-41%20
#SBATCH --job-name=causal_eeg_mesa
#SBATCH --output=/users/hamehd/projects/sleepfm-mesa/logs/causal_eeg_mesa_%A_%a.log

# 2056 MESA subjects, chunked 50-per-task (42 tasks: 41 of 50 + 1 of 6),
# to stay under the cluster's MaxArraySize=1001 and avoid per-task SLURM
# scheduling overhead for 2056 separate tiny jobs. --skip_existing makes
# this safe to re-run for just the tasks that failed.

cd /users/hamehd/projects/sleepfm-mesa
source /scratch/project_2019517/kaggle_venv_py312/bin/activate

CHUNK_SIZE=50
SUBJECT_LIST=forecast/mesa_subjects.txt

START=$((SLURM_ARRAY_TASK_ID * CHUNK_SIZE + 1))  # sed is 1-indexed
END=$((START + CHUNK_SIZE - 1))

SUBJECTS=$(sed -n "${START},${END}p" "$SUBJECT_LIST")
if [ -z "$SUBJECTS" ]; then
    echo "No subjects for task $SLURM_ARRAY_TASK_ID (lines $START-$END) -- nothing to do"
    exit 0
fi

python3 -I forecast/build_causal_eeg.py \
    --subjects $SUBJECTS \
    --skip_existing \
    --manifest_suffix "task${SLURM_ARRAY_TASK_ID}"

echo "========== DONE task $SLURM_ARRAY_TASK_ID (lines $START-$END) =========="
