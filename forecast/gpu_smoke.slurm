#!/bin/bash
#SBATCH --account=project_2019517
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --time=00:45:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --job-name=forecast_gpu_smoke
#SBATCH --output=/users/hamehd/projects/sleepfm-mesa/logs/forecast_gpu_smoke_%j.log

# The 5 frozen-weight encoders on 2 real MESA nights, then one short head
# training run, PLUS a short TinySleepNet --train_encoder smoke run
# (joint CNN+GRU training needs no pre-extraction -- it reads the causal
# EEG files directly; --limit_subjects keeps it a real smoke test rather
# than a full-fold run). Run only after gpu_setup.slurm has completed
# successfully (needs its venv + a passing test suite first).

set -e
cd /users/hamehd/projects/sleepfm-mesa
module use /appl/modulefiles/manual/aida/aarch64
module load python-pytorch/2.10
source /scratch/project_2019517/forecast/venv_gpu/bin/activate

SMOKE_DIR=/scratch/project_2019517/forecast/embeddings_smoke/mesa

for model in biot labram hypnos sleeplm singlem; do
    echo "=== extracting 2 nights, model=$model ==="
    python3 -I forecast/extract_embeddings.py \
        --model "$model" --channel EEG3 --limit 2 \
        --out_dir "${SMOKE_DIR}/${model}_EEG3_smoke"
done

echo "=== one short head-training smoke run (biot, K=10, fold_0) ==="
python3 -I forecast/train_head.py \
    --model biot --channel EEG3 --fold fold_0 --K 10 --seed 0 \
    --embeddings_dir "${SMOKE_DIR}/biot_EEG3_smoke" \
    --max_epochs 2 --patience 2 \
    --out_dir /scratch/project_2019517/forecast/head_runs_smoke/biot_smoke

echo "=== TinySleepNet --train_encoder smoke run (2 subjects/split, K=10, fold_0) ==="
python3 -I forecast/train_head.py \
    --model tinysleepnet --train_encoder --channel EEG3 --fold fold_0 --K 10 --seed 0 \
    --limit_subjects 2 --max_epochs 2 --patience 2 \
    --out_dir /scratch/project_2019517/forecast/head_runs_smoke/tinysleepnet_smoke

echo "========== GPU smoke test done =========="
