# EEG Channel Paper: Inputs (T1 to T4, claim checks, abstract facts)

**Scope:** Sleep staging on MESA, 2056 subjects, 5-fold subject-level CV (fold5_v1). Inputs are EEG1 (Fz-Cz), EEG2 (Cz-Oz), EEG3 (C4-M1) and all three together. Models are SleepFM From-Scratch, SleepFM Next-Token and BIOT.

**How to rebuild:** `bash scripts/paper_inputs/run_all.sh` from the repo root. See [scripts/paper_inputs/README.md](../scripts/paper_inputs/README.md). All CSVs are in [results/paper_inputs/](paper_inputs/). Nothing was trained, inferred or profiled for this note.

Patience is recorded per run only. It is not analysed here.

## Readings taken

1. There are two run sets. The **single-seed runs** (one run per fold, in the `eeg_channels_statistics` archive) are the runs behind the approved numbers. They have per-subject confusion matrices. The **campaign** (300 runs, 5 folds x 5 seeds per cell) has macro F1, accuracy and per-stage F1 only. The campaign is not a rerun of the single-seed runs. Its seed 1 differs from the single-seed runs on every fold.
2. T1 compares the approved numbers with both run sets.
3. T2 uses the confusion matrices of the single-seed runs for recall, precision, F1 and kappa. Campaign per-stage F1 is added with seed SD.
4. "Three-channel reference" for the single-channel drop: the three-channel run with the same patience as the single-channel runs. This is the p10 run for SleepFM and the only three-channel run for BIOT. This is the same choice as results/07. Its range of 0.0331 to 0.0654 used epoch-pooled macro F1. With fold means the top end is 0.0655. The drop against the SleepFM p50 run is also given.
5. "Best channel per stage" uses per-stage F1. Recall and precision are shown as a check.
6. Seed SD uses the same pooling as the approved 0.0074 and 0.0032 values: SD over seeds within a fold, pooled as the square root of the mean variance over folds.
7. FLOPs come from the stored compute profile. "SleepFM" in the 5.6x and 10.5x ratios means encoder plus head, as in results/07.
8. Fold SDs here use ddof 1. results/04 uses ddof 0, so its ± values are about 10% smaller (0.0120 there, 0.0134 here, for From-Scratch EEG1).

## Step A. Inventory

Both archive MD5 sums match their `.md5` files.

**Campaign (300 runs):** 300 = 3 models x 4 inputs (EEG1, EEG2, EEG3, three channels) x 5 folds (0 to 4) x 5 seeds (1 to 5). Every cell has 25 runs. No model or input has fewer seeds or folds. BIOT is complete too.

| Model | Inputs | Runs per input | Folds | Seeds | Patience |
|---|---|---|---|---|---|
| SleepFM From-Scratch | EEG1, EEG2, EEG3, 3 channels | 25 | 5 | 5 | 50 |
| SleepFM Next-Token | EEG1, EEG2, EEG3, 3 channels | 25 | 5 | 5 | 50 |
| BIOT | EEG1, EEG2, EEG3, 3 channels | 25 | 5 | 5 | 20 |

JSON keys (SleepFM): accuracy, array_task_id, best_epoch, best_val_f1_log, biot_stop_reason, condition, config_path, eval_seconds, fold, index, job_id, macro_f1, model, n_test, n_test_subjects, node_name, patience, per_class_f1, possibly_truncated_by_cap, pretrain_approach, seed, stop_epoch, test_subjects, total_seconds, train_seconds. BIOT JSONs have `epochs` and `modality` instead of `config_path` and `pretrain_approach`. The 34 runs recovered from logs (all fold 0) also have `recovered_from_crash` and `recovered_from_log`, and lack `array_task_id`, `job_id` and `node_name`.

Metric content: macro F1, accuracy and per-stage F1 (Wake, N1, N2, N3, REM). The mean of the 5 per-stage F1 values equals macro F1 exactly. There are **no confusion matrices, no per-stage recall or precision and no kappa** in any campaign JSON.

Other run facts: all 100 BIOT runs stopped at epoch 24. 97 report `epoch_cap` and 3 report `patience` as stop reason. 14 BIOT runs carry `possibly_truncated_by_cap = true`. No SleepFM run does.

**Single-seed runs (eeg_channels_statistics archive):** 14 model x input sets, 5 folds each, 1 run per fold (70 run-folds). Files: `fold_level_metrics.csv` (macro F1, accuracy, n_valid per fold) and `per_subject_confusion.npz` (2056 subject confusion matrices per set). Patience: 10 for all single-channel runs, including BIOT. Three channels: SleepFM p10 and p50, BIOT p20.

**Prediction files:** none exist for the campaign or the single-seed runs in the repo, in `/scratch/project_2019517` or in `/projappl/project_2019517`. They were removed on purpose in the 7 Dec cleanup. The older archive `raw_predictions_mesa_2026-11-12.tar.zst` exists but was not opened. It was not needed because the confusion matrices are already stored.

**Epoch counts:** BIOT is scored on 2,607,753 epochs over the 5 test folds, SleepFM on 2,573,504. The subject set is the same (2056).

## Step B. T1, macro F1 check

Mean of 5 folds. Campaign mean is over 25 runs. Differences larger than 0.0005 are discussed below the table. The approved numbers are unchanged.

| Model | Input | Approved | Single-seed mean | Diff | Campaign mean (5 seeds) | Campaign diff | Patience (single-seed / campaign) |
|---|---|---|---|---|---|---|---|
| SleepFM From-Scratch | EEG1 (Fz-Cz) | 0.684 | 0.6835 | -0.0005 | 0.7023 | +0.0182 | 10 / 50 |
| SleepFM From-Scratch | EEG2 (Cz-Oz) | 0.684 | 0.6843 | +0.0003 | 0.7050 | +0.0210 | 10 / 50 |
| SleepFM From-Scratch | EEG3 (C4-M1) | 0.689 | 0.6886 | -0.0004 | 0.7083 | +0.0193 | 10 / 50 |
| SleepFM Next-Token | EEG1 (Fz-Cz) | 0.702 | 0.7015 | -0.0006 | 0.7125 | +0.0105 | 10 / 50 |
| SleepFM Next-Token | EEG2 (Cz-Oz) | 0.697 | 0.6966 | -0.0004 | 0.7115 | +0.0145 | 10 / 50 |
| SleepFM Next-Token | EEG3 (C4-M1) | 0.696 | 0.6964 | +0.0004 | 0.7173 | +0.0213 | 10 / 50 |
| BIOT | EEG1 (Fz-Cz) | 0.698 | 0.6976 | -0.0004 | 0.6960 | -0.0020 | 10 / 20 |
| BIOT | EEG2 (Cz-Oz) | 0.689 | 0.6887 | -0.0003 | 0.6876 | -0.0014 | 10 / 20 |
| BIOT | EEG3 (C4-M1) | 0.700 | 0.6998 | -0.0002 | 0.6987 | -0.0013 | 10 / 20 |
| SleepFM From-Scratch | 3 channels (p10 run) | 0.731 | 0.7306 | -0.0004 |  |  | 10 /  |
| SleepFM From-Scratch | 3 channels | 0.745 | 0.7451 | +0.0001 | 0.7435 | -0.0015 | 50 / 50 |
| SleepFM Next-Token | 3 channels (p10 run) | 0.735 | 0.7346 | -0.0004 |  |  | 10 /  |
| SleepFM Next-Token | 3 channels | 0.739 | 0.7394 | +0.0004 | 0.7406 | +0.0016 | 50 / 50 |
| BIOT | 3 channels | 0.754 | 0.7541 | +0.0001 | 0.7554 | +0.0014 | 20 / 20 |

- **Single-seed runs** match the approved numbers in 12 of 14 cells. Two cells differ by just over 0.0005. From-Scratch EEG1 is 0.68348 against 0.684, and Next-Token EEG1 is 0.70145 against 0.702. Likely cause: double rounding. Both values round to 0.6835 and 0.7015 at four decimals, which then round up to 0.684 and 0.702. At three decimals the direct values are 0.683 and 0.701.
- **Campaign, SleepFM single channel:** 0.0105 to 0.0213 above the approved numbers. These are different runs with a different patience (50 in the campaign, 10 in the approved runs). The approved single-channel numbers therefore cannot be reproduced from the campaign.
- **Campaign, BIOT and SleepFM three channels:** within 0.0021 of the approved numbers, but above the 0.0005 tolerance. These are different runs (other seeds). For BIOT single channel the patience also differs (20 in the campaign, 10 in the approved runs). The size matches the seed noise in T4.

## Step C. T2, per-stage metrics

Macro F1 recomputed from the confusion matrices matches the stored fold macro F1 in all 70 run-folds (largest difference 2e-16). Epoch counts match `n_valid` in all 70.

What can and cannot be computed:

| Metric | Single-seed runs (1 seed, 5 folds) | Campaign (5 seeds, 5 folds) |
|---|---|---|
| Per-stage F1 | yes | yes |
| Per-stage recall | yes | **missing for all three models** |
| Per-stage precision | yes | **missing for all three models** |
| Cohen's kappa | yes | **missing for all three models** |
| Seed SD of any metric | not possible (1 seed) | per-stage F1 and macro F1 only |

### T2a. Per-stage F1, single-seed runs, mean ± SD over folds

| Model | Input | Patience | Wake | N1 | N2 | N3 | REM | Macro F1 | Kappa |
|---|---|---|---|---|---|---|---|---|---|
| SleepFM From-Scratch | EEG1 (Fz-Cz) | 10 | 0.9176 ± 0.0044 | 0.3200 ± 0.0427 | 0.7826 ± 0.0067 | 0.6291 ± 0.0107 | 0.7681 ± 0.0152 | 0.6835 ± 0.0134 | 0.7121 ± 0.0103 |
| SleepFM From-Scratch | EEG2 (Cz-Oz) | 10 | 0.9226 ± 0.0058 | 0.3526 ± 0.0207 | 0.7694 ± 0.0131 | 0.6231 ± 0.0205 | 0.7536 ± 0.0157 | 0.6843 ± 0.0112 | 0.7086 ± 0.0134 |
| SleepFM From-Scratch | EEG3 (C4-M1) | 10 | 0.9169 ± 0.0049 | 0.3394 ± 0.0348 | 0.7746 ± 0.0036 | 0.6456 ± 0.0148 | 0.7663 ± 0.0212 | 0.6886 ± 0.0135 | 0.7097 ± 0.0089 |
| SleepFM From-Scratch | 3 channels (p10 run) | 10 | 0.9431 ± 0.0043 | 0.4270 ± 0.0224 | 0.8036 ± 0.0143 | 0.6583 ± 0.0148 | 0.8211 ± 0.0105 | 0.7306 ± 0.0114 | 0.7560 ± 0.0123 |
| SleepFM From-Scratch | 3 channels | 50 | 0.9468 ± 0.0033 | 0.4661 ± 0.0109 | 0.8182 ± 0.0074 | 0.6569 ± 0.0140 | 0.8373 ± 0.0062 | 0.7451 ± 0.0058 | 0.7688 ± 0.0078 |
| SleepFM Next-Token | EEG1 (Fz-Cz) | 10 | 0.9218 ± 0.0034 | 0.3831 ± 0.0155 | 0.7901 ± 0.0088 | 0.6353 ± 0.0135 | 0.7769 ± 0.0060 | 0.7015 ± 0.0070 | 0.7244 ± 0.0077 |
| SleepFM Next-Token | EEG2 (Cz-Oz) | 10 | 0.9274 ± 0.0032 | 0.3911 ± 0.0226 | 0.7787 ± 0.0093 | 0.6323 ± 0.0213 | 0.7534 ± 0.0265 | 0.6966 ± 0.0109 | 0.7197 ± 0.0108 |
| SleepFM Next-Token | EEG3 (C4-M1) | 10 | 0.9213 ± 0.0043 | 0.3412 ± 0.0242 | 0.7857 ± 0.0059 | 0.6501 ± 0.0217 | 0.7835 ± 0.0117 | 0.6964 ± 0.0101 | 0.7226 ± 0.0082 |
| SleepFM Next-Token | 3 channels (p10 run) | 10 | 0.9425 ± 0.0041 | 0.4220 ± 0.0194 | 0.8148 ± 0.0073 | 0.6708 ± 0.0117 | 0.8229 ± 0.0117 | 0.7346 ± 0.0059 | 0.7622 ± 0.0063 |
| SleepFM Next-Token | 3 channels | 50 | 0.9444 ± 0.0048 | 0.4443 ± 0.0135 | 0.8158 ± 0.0069 | 0.6684 ± 0.0150 | 0.8241 ± 0.0084 | 0.7394 ± 0.0057 | 0.7650 ± 0.0071 |
| BIOT | EEG1 (Fz-Cz) | 10 | 0.9070 ± 0.0052 | 0.4824 ± 0.0086 | 0.7568 ± 0.0108 | 0.6245 ± 0.0151 | 0.7175 ± 0.0084 | 0.6976 ± 0.0059 | 0.6881 ± 0.0079 |
| BIOT | EEG2 (Cz-Oz) | 10 | 0.9149 ± 0.0030 | 0.4829 ± 0.0109 | 0.7437 ± 0.0153 | 0.6174 ± 0.0207 | 0.6845 ± 0.0076 | 0.6887 ± 0.0098 | 0.6831 ± 0.0144 |
| BIOT | EEG3 (C4-M1) | 10 | 0.9181 ± 0.0050 | 0.4800 ± 0.0102 | 0.7462 ± 0.0110 | 0.6396 ± 0.0231 | 0.7152 ± 0.0147 | 0.6998 ± 0.0098 | 0.6911 ± 0.0101 |
| BIOT | 3 channels | 20 | 0.9455 ± 0.0047 | 0.5364 ± 0.0125 | 0.8023 ± 0.0081 | 0.6797 ± 0.0197 | 0.8068 ± 0.0109 | 0.7541 ± 0.0053 | 0.7551 ± 0.0061 |

### T2b. Per-stage recall, single-seed runs, mean ± SD over folds

| Model | Input | Patience | Wake | N1 | N2 | N3 | REM | Macro F1 | Kappa |
|---|---|---|---|---|---|---|---|---|---|
| SleepFM From-Scratch | EEG1 (Fz-Cz) | 10 | 0.9212 ± 0.0044 | 0.2364 ± 0.0421 | 0.7578 ± 0.0098 | 0.7539 ± 0.0221 | 0.9032 ± 0.0076 | 0.6835 ± 0.0134 | 0.7121 ± 0.0103 |
| SleepFM From-Scratch | EEG2 (Cz-Oz) | 10 | 0.9321 ± 0.0095 | 0.2680 ± 0.0238 | 0.7247 ± 0.0229 | 0.7694 ± 0.0321 | 0.9001 ± 0.0128 | 0.6843 ± 0.0112 | 0.7086 ± 0.0134 |
| SleepFM From-Scratch | EEG3 (C4-M1) | 10 | 0.9325 ± 0.0086 | 0.2699 ± 0.0390 | 0.7325 ± 0.0078 | 0.7432 ± 0.0251 | 0.9026 ± 0.0193 | 0.6886 ± 0.0135 | 0.7097 ± 0.0089 |
| SleepFM From-Scratch | 3 channels (p10 run) | 10 | 0.9510 ± 0.0035 | 0.3536 ± 0.0226 | 0.7639 ± 0.0319 | 0.7898 ± 0.0445 | 0.9386 ± 0.0147 | 0.7306 ± 0.0114 | 0.7560 ± 0.0123 |
| SleepFM From-Scratch | 3 channels | 50 | 0.9467 ± 0.0039 | 0.4105 ± 0.0169 | 0.8018 ± 0.0130 | 0.7237 ± 0.0172 | 0.9200 ± 0.0135 | 0.7451 ± 0.0058 | 0.7688 ± 0.0078 |
| SleepFM Next-Token | EEG1 (Fz-Cz) | 10 | 0.9206 ± 0.0040 | 0.2975 ± 0.0188 | 0.7543 ± 0.0191 | 0.7837 ± 0.0343 | 0.9248 ± 0.0148 | 0.7015 ± 0.0070 | 0.7244 ± 0.0077 |
| SleepFM Next-Token | EEG2 (Cz-Oz) | 10 | 0.9244 ± 0.0089 | 0.2978 ± 0.0281 | 0.7344 ± 0.0168 | 0.7984 ± 0.0188 | 0.9255 ± 0.0163 | 0.6966 ± 0.0109 | 0.7197 ± 0.0108 |
| SleepFM Next-Token | EEG3 (C4-M1) | 10 | 0.9315 ± 0.0087 | 0.2511 ± 0.0258 | 0.7500 ± 0.0088 | 0.8083 ± 0.0255 | 0.9134 ± 0.0123 | 0.6964 ± 0.0101 | 0.7226 ± 0.0082 |
| SleepFM Next-Token | 3 channels (p10 run) | 10 | 0.9415 ± 0.0122 | 0.3351 ± 0.0230 | 0.7958 ± 0.0115 | 0.7945 ± 0.0272 | 0.9328 ± 0.0090 | 0.7346 ± 0.0059 | 0.7622 ± 0.0063 |
| SleepFM Next-Token | 3 channels | 50 | 0.9420 ± 0.0035 | 0.3663 ± 0.0201 | 0.7956 ± 0.0091 | 0.7742 ± 0.0169 | 0.9358 ± 0.0105 | 0.7394 ± 0.0057 | 0.7650 ± 0.0071 |
| BIOT | EEG1 (Fz-Cz) | 10 | 0.8938 ± 0.0092 | 0.6262 ± 0.0091 | 0.6774 ± 0.0210 | 0.7520 ± 0.0348 | 0.7583 ± 0.0246 | 0.6976 ± 0.0059 | 0.6881 ± 0.0079 |
| BIOT | EEG2 (Cz-Oz) | 10 | 0.9037 ± 0.0127 | 0.5830 ± 0.0429 | 0.6696 ± 0.0266 | 0.7705 ± 0.0341 | 0.7340 ± 0.0529 | 0.6887 ± 0.0098 | 0.6831 ± 0.0144 |
| BIOT | EEG3 (C4-M1) | 10 | 0.9044 ± 0.0080 | 0.6233 ± 0.0201 | 0.6661 ± 0.0199 | 0.7968 ± 0.0372 | 0.7462 ± 0.0293 | 0.6998 ± 0.0098 | 0.6911 ± 0.0101 |
| BIOT | 3 channels | 20 | 0.9242 ± 0.0094 | 0.7169 ± 0.0441 | 0.7395 ± 0.0150 | 0.7755 ± 0.0378 | 0.8152 ± 0.0189 | 0.7541 ± 0.0053 | 0.7551 ± 0.0061 |

### T2c. Per-stage precision, single-seed runs, mean ± SD over folds

| Model | Input | Patience | Wake | N1 | N2 | N3 | REM | Macro F1 | Kappa |
|---|---|---|---|---|---|---|---|---|---|
| SleepFM From-Scratch | EEG1 (Fz-Cz) | 10 | 0.9140 ± 0.0066 | 0.5036 ± 0.0135 | 0.8092 ± 0.0109 | 0.5408 ± 0.0271 | 0.6685 ± 0.0243 | 0.6835 ± 0.0134 | 0.7121 ± 0.0103 |
| SleepFM From-Scratch | EEG2 (Cz-Oz) | 10 | 0.9135 ± 0.0142 | 0.5178 ± 0.0186 | 0.8206 ± 0.0142 | 0.5259 ± 0.0416 | 0.6485 ± 0.0246 | 0.6843 ± 0.0112 | 0.7086 ± 0.0134 |
| SleepFM From-Scratch | EEG3 (C4-M1) | 10 | 0.9019 ± 0.0088 | 0.4619 ± 0.0191 | 0.8221 ± 0.0114 | 0.5715 ± 0.0241 | 0.6672 ± 0.0409 | 0.6886 ± 0.0135 | 0.7097 ± 0.0089 |
| SleepFM From-Scratch | 3 channels (p10 run) | 10 | 0.9354 ± 0.0100 | 0.5395 ± 0.0289 | 0.8486 ± 0.0119 | 0.5668 ± 0.0344 | 0.7301 ± 0.0203 | 0.7306 ± 0.0114 | 0.7560 ± 0.0123 |
| SleepFM From-Scratch | 3 channels | 50 | 0.9469 ± 0.0069 | 0.5395 ± 0.0060 | 0.8354 ± 0.0076 | 0.6027 ± 0.0334 | 0.7685 ± 0.0155 | 0.7451 ± 0.0058 | 0.7688 ± 0.0078 |
| SleepFM Next-Token | EEG1 (Fz-Cz) | 10 | 0.9230 ± 0.0074 | 0.5391 ± 0.0083 | 0.8299 ± 0.0056 | 0.5363 ± 0.0370 | 0.6701 ± 0.0154 | 0.7015 ± 0.0070 | 0.7244 ± 0.0077 |
| SleepFM Next-Token | EEG2 (Cz-Oz) | 10 | 0.9305 ± 0.0045 | 0.5736 ± 0.0197 | 0.8289 ± 0.0131 | 0.5243 ± 0.0315 | 0.6367 ± 0.0433 | 0.6966 ± 0.0109 | 0.7197 ± 0.0108 |
| SleepFM Next-Token | EEG3 (C4-M1) | 10 | 0.9114 ± 0.0048 | 0.5355 ± 0.0120 | 0.8251 ± 0.0146 | 0.5452 ± 0.0365 | 0.6864 ± 0.0239 | 0.6964 ± 0.0101 | 0.7226 ± 0.0082 |
| SleepFM Next-Token | 3 channels (p10 run) | 10 | 0.9437 ± 0.0070 | 0.5710 ± 0.0133 | 0.8349 ± 0.0078 | 0.5819 ± 0.0314 | 0.7365 ± 0.0229 | 0.7346 ± 0.0059 | 0.7622 ± 0.0063 |
| SleepFM Next-Token | 3 channels | 50 | 0.9469 ± 0.0084 | 0.5658 ± 0.0101 | 0.8372 ± 0.0069 | 0.5886 ± 0.0239 | 0.7366 ± 0.0179 | 0.7394 ± 0.0057 | 0.7650 ± 0.0071 |
| BIOT | EEG1 (Fz-Cz) | 10 | 0.9208 ± 0.0147 | 0.3926 ± 0.0141 | 0.8578 ± 0.0078 | 0.5357 ± 0.0314 | 0.6821 ± 0.0261 | 0.6976 ± 0.0059 | 0.6881 ± 0.0079 |
| BIOT | EEG2 (Cz-Oz) | 10 | 0.9266 ± 0.0133 | 0.4155 ± 0.0351 | 0.8368 ± 0.0073 | 0.5180 ± 0.0468 | 0.6455 ± 0.0396 | 0.6887 ± 0.0098 | 0.6831 ± 0.0144 |
| BIOT | EEG3 (C4-M1) | 10 | 0.9324 ± 0.0102 | 0.3909 ± 0.0172 | 0.8487 ± 0.0106 | 0.5371 ± 0.0472 | 0.6881 ± 0.0309 | 0.6998 ± 0.0098 | 0.6911 ± 0.0101 |
| BIOT | 3 channels | 20 | 0.9679 ± 0.0100 | 0.4306 ± 0.0299 | 0.8771 ± 0.0070 | 0.6093 ± 0.0563 | 0.7990 ± 0.0175 | 0.7541 ± 0.0053 | 0.7551 ± 0.0061 |

### T2d. Single-seed runs, pooled over folds

All subject matrices of a run set summed, then one value.

| Model | Input | Patience | Wake | N1 | N2 | N3 | REM | Macro F1 | Kappa |
|---|---|---|---|---|---|---|---|---|---|
| SleepFM From-Scratch | EEG1 (Fz-Cz) | 10 | 0.9176 | 0.3210 | 0.7826 | 0.6290 | 0.7676 | 0.6836 | 0.7121 |
| SleepFM From-Scratch | EEG2 (Cz-Oz) | 10 | 0.9226 | 0.3534 | 0.7695 | 0.6224 | 0.7532 | 0.6842 | 0.7086 |
| SleepFM From-Scratch | EEG3 (C4-M1) | 10 | 0.9169 | 0.3409 | 0.7746 | 0.6456 | 0.7657 | 0.6887 | 0.7097 |
| SleepFM From-Scratch | 3 channels (p10 run) | 10 | 0.9431 | 0.4273 | 0.8039 | 0.6582 | 0.8209 | 0.7307 | 0.7560 |
| SleepFM From-Scratch | 3 channels | 50 | 0.9468 | 0.4663 | 0.8182 | 0.6568 | 0.8372 | 0.7451 | 0.7688 |
| SleepFM Next-Token | EEG1 (Fz-Cz) | 10 | 0.9218 | 0.3837 | 0.7902 | 0.6351 | 0.7768 | 0.7015 | 0.7244 |
| SleepFM Next-Token | EEG2 (Cz-Oz) | 10 | 0.9274 | 0.3913 | 0.7787 | 0.6324 | 0.7523 | 0.6964 | 0.7196 |
| SleepFM Next-Token | EEG3 (C4-M1) | 10 | 0.9213 | 0.3414 | 0.7857 | 0.6498 | 0.7833 | 0.6963 | 0.7226 |
| SleepFM Next-Token | 3 channels (p10 run) | 10 | 0.9425 | 0.4223 | 0.8148 | 0.6706 | 0.8228 | 0.7346 | 0.7622 |
| SleepFM Next-Token | 3 channels | 50 | 0.9444 | 0.4447 | 0.8159 | 0.6685 | 0.8241 | 0.7395 | 0.7650 |
| BIOT | EEG1 (Fz-Cz) | 10 | 0.9070 | 0.4824 | 0.7569 | 0.6244 | 0.7175 | 0.6976 | 0.6881 |
| BIOT | EEG2 (Cz-Oz) | 10 | 0.9149 | 0.4820 | 0.7439 | 0.6169 | 0.6846 | 0.6885 | 0.6831 |
| BIOT | EEG3 (C4-M1) | 10 | 0.9181 | 0.4801 | 0.7463 | 0.6390 | 0.7151 | 0.6997 | 0.6911 |
| BIOT | 3 channels | 20 | 0.9454 | 0.5358 | 0.8024 | 0.6789 | 0.8068 | 0.7539 | 0.7551 |

### T2e. Per-stage F1, campaign, mean over 25 runs ± SD over seeds

| Model | Input | Patience | Wake | N1 | N2 | N3 | REM | Macro F1 |
|---|---|---|---|---|---|---|---|---|
| SleepFM From-Scratch | EEG1 (Fz-Cz) | 50 | 0.9202 ± 0.0010 | 0.4008 ± 0.0064 | 0.7863 ± 0.0022 | 0.6084 ± 0.0019 | 0.7956 ± 0.0030 | 0.7023 ± 0.0021 |
| SleepFM From-Scratch | EEG2 (Cz-Oz) | 50 | 0.9257 ± 0.0021 | 0.4191 ± 0.0068 | 0.7845 ± 0.0019 | 0.6156 ± 0.0064 | 0.7803 ± 0.0038 | 0.7050 ± 0.0019 |
| SleepFM From-Scratch | EEG3 (C4-M1) | 50 | 0.9220 ± 0.0005 | 0.4016 ± 0.0041 | 0.7862 ± 0.0012 | 0.6363 ± 0.0021 | 0.7956 ± 0.0015 | 0.7083 ± 0.0009 |
| SleepFM From-Scratch | 3 channels | 50 | 0.9464 ± 0.0005 | 0.4646 ± 0.0036 | 0.8154 ± 0.0021 | 0.6541 ± 0.0042 | 0.8371 ± 0.0019 | 0.7435 ± 0.0014 |
| SleepFM Next-Token | EEG1 (Fz-Cz) | 50 | 0.9247 ± 0.0004 | 0.4099 ± 0.0016 | 0.7975 ± 0.0018 | 0.6305 ± 0.0020 | 0.7999 ± 0.0014 | 0.7125 ± 0.0008 |
| SleepFM Next-Token | EEG2 (Cz-Oz) | 50 | 0.9268 ± 0.0011 | 0.4319 ± 0.0018 | 0.7869 ± 0.0028 | 0.6289 ± 0.0021 | 0.7831 ± 0.0063 | 0.7115 ± 0.0024 |
| SleepFM Next-Token | EEG3 (C4-M1) | 50 | 0.9250 ± 0.0010 | 0.4128 ± 0.0027 | 0.7945 ± 0.0020 | 0.6515 ± 0.0047 | 0.8025 ± 0.0026 | 0.7173 ± 0.0016 |
| SleepFM Next-Token | 3 channels | 50 | 0.9447 ± 0.0003 | 0.4454 ± 0.0031 | 0.8184 ± 0.0015 | 0.6685 ± 0.0037 | 0.8261 ± 0.0027 | 0.7406 ± 0.0011 |
| BIOT | EEG1 (Fz-Cz) | 20 | 0.9061 ± 0.0010 | 0.4822 ± 0.0029 | 0.7599 ± 0.0046 | 0.6190 ± 0.0024 | 0.7128 ± 0.0036 | 0.6960 ± 0.0017 |
| BIOT | EEG2 (Cz-Oz) | 20 | 0.9136 ± 0.0015 | 0.4841 ± 0.0032 | 0.7424 ± 0.0023 | 0.6187 ± 0.0028 | 0.6794 ± 0.0045 | 0.6876 ± 0.0016 |
| BIOT | EEG3 (C4-M1) | 20 | 0.9157 ± 0.0016 | 0.4744 ± 0.0037 | 0.7497 ± 0.0040 | 0.6414 ± 0.0052 | 0.7122 ± 0.0044 | 0.6987 ± 0.0018 |
| BIOT | 3 channels | 20 | 0.9475 ± 0.0011 | 0.5478 ± 0.0014 | 0.8017 ± 0.0033 | 0.6700 ± 0.0057 | 0.8102 ± 0.0015 | 0.7554 ± 0.0016 |

SD over folds for the same cells is in `t2_per_stage.csv` (column `sd_folds`).

### Claim checks

Drops are three channels minus one channel, averaged over EEG1, EEG2 and EEG3. Positive means three channels score higher.

**(i) The loss from three channels to one is concentrated in N1 and REM, while Wake and N2 hold up. Verdict: PARTLY.**

Per-stage F1 drop, single-seed runs, reference with the singles' patience:

| Model | Wake | N1 | N2 | N3 | REM | Macro F1 |
|---|---|---|---|---|---|---|
| SleepFM From-Scratch | 0.0241 | 0.0896 | 0.0280 | 0.0258 | 0.0584 | 0.0452 |
| SleepFM Next-Token | 0.0190 | 0.0501 | 0.0300 | 0.0315 | 0.0516 | 0.0365 |
| BIOT | 0.0321 | 0.0546 | 0.0534 | 0.0526 | 0.1011 | 0.0588 |

Per-stage F1 drop, campaign (5 seeds, same patience within model):

| Model | Wake | N1 | N2 | N3 | REM | Macro F1 |
|---|---|---|---|---|---|---|
| SleepFM From-Scratch | 0.0238 | 0.0574 | 0.0298 | 0.0340 | 0.0466 | 0.0383 |
| SleepFM Next-Token | 0.0192 | 0.0272 | 0.0255 | 0.0315 | 0.0310 | 0.0269 |
| BIOT | 0.0357 | 0.0675 | 0.0510 | 0.0437 | 0.1088 | 0.0613 |

- N1 and REM have the two largest F1 drops in all three models in the single-seed runs. The same holds in the campaign for From-Scratch and BIOT. It does not hold for Next-Token in the campaign. There the largest drop is N3 (0.0315) and the drops are nearly flat (0.0192 to 0.0315).
- Wake has the smallest drop in every model and both run sets.
- N2 does not clearly hold up. For BIOT the N2 drop (0.0534) is about the same as N1 (0.0546) and N3 (0.0526). For SleepFM the N2 drop is close to the N3 drop.
- With recall instead of F1 the pattern is weaker. For Next-Token the REM recall drop is 0.0116 and N2 is 0.0496.
- Against the SleepFM p50 three-channel run the order is the same (N1 then REM largest) but all drops are larger. See `claim_checks.csv`.

**(ii) EEG1 is best for N2, EEG3 for N3 and EEG2 for N1, in all three models. Verdict: TRUE by per-stage F1, with two thin margins.**

Best channel by per-stage F1 (margin to the second-best channel):

| Model | Run set | N1 | N2 | N3 |
|---|---|---|---|---|
| SleepFM From-Scratch | single-seed | EEG2 (0.0131) | EEG1 (0.0080) | EEG3 (0.0165) |
| SleepFM Next-Token | single-seed | EEG2 (0.0080) | EEG1 (0.0045) | EEG3 (0.0148) |
| BIOT | single-seed | EEG2 (0.0005) | EEG1 (0.0106) | EEG3 (0.0152) |
| SleepFM From-Scratch | campaign | EEG2 (0.0174) | EEG1 (0.0001) | EEG3 (0.0207) |
| SleepFM Next-Token | campaign | EEG2 (0.0192) | EEG1 (0.0030) | EEG3 (0.0210) |
| BIOT | campaign | EEG2 (0.0020) | EEG1 (0.0101) | EEG3 (0.0224) |

- The pattern holds in all 6 model x run set rows.
- Two margins are smaller than the seed SD of that stage's F1 (T2e): BIOT N1 (0.0005 single-seed, 0.0020 campaign, seed SD 0.0029 to 0.0037) and From-Scratch N2 in the campaign (0.0001, seed SD 0.0012 to 0.0022).
- By recall the pattern fails for From-Scratch (N1 best is EEG3, N3 best is EEG2) and for BIOT (N1 best is EEG1). By precision it fails for From-Scratch (N2 best is EEG3).

**(iii) The gap between the best and worst single channel within a model is at most 0.011 macro F1. Verdict: PARTLY.**

| Model | Single-seed gap | Campaign gap |
|---|---|---|
| SleepFM From-Scratch | 0.0051 (EEG3 minus EEG1) | 0.0061 (EEG3 minus EEG1) |
| SleepFM Next-Token | 0.0051 (EEG1 minus EEG3) | 0.0057 (EEG3 minus EEG2) |
| BIOT | 0.0112 (EEG3 minus EEG2) | 0.0110 (EEG3 minus EEG2) |

- True for both SleepFM models.
- For BIOT the gap is 0.01115 in the single-seed runs and 0.01104 in the campaign. Both are just above 0.011. With the approved three-decimal numbers (0.700 minus 0.689) the gap is exactly 0.011. "About 0.011" is safe. "At most 0.011" is not, at four decimals.
- The best and worst channel for Next-Token differ between run sets.

## Step D. T3, FLOPs per night

From the stored profile `part_e2_flops_v2.json` (written by `scripts/analysis/compute_profile.py`). One night is 960 30-s epochs. SleepFM From-Scratch and Next-Token share one architecture, so their FLOPs are the same. "Second method" is fvcore with hand-added terms. The stored notes mark it as the trustworthy count. FlopCounterMode undercounts the SleepFM encoder and head.

| component | channels | method | GFLOPs per night |
|---|---|---|---|
| BIOT end-to-end | 1 | second method | 369.9 |
| BIOT end-to-end | 1 | FlopCounterMode | 366.7 |
| SleepFM encoder | 1 | second method | 58.9 |
| SleepFM encoder | 1 | FlopCounterMode (undercount) | 9.4 |
| SleepFM head | 1 | second method | 7.0 |
| SleepFM encoder+head | 1 | second method | 65.9 |
| BIOT end-to-end | 3 | second method | 1,113.2 |
| BIOT end-to-end | 3 | FlopCounterMode | 1,100.1 |
| SleepFM encoder | 3 | second method | 99.4 |
| SleepFM encoder | 3 | FlopCounterMode (undercount) | 28.2 |
| SleepFM head | 3 | second method | 7.0 |
| SleepFM encoder+head | 3 | second method | 106.4 |

| component | channels | method | ratio |
|---|---|---|---|
| ratio BIOT / SleepFM encoder+head | 1 | second method / second method | 5.61 |
| ratio BIOT / SleepFM encoder only | 1 | second method / second method | 6.28 |
| ratio BIOT / SleepFM encoder+head | 1 | BIOT FlopCounterMode / SleepFM second method | 5.56 |
| ratio BIOT / SleepFM encoder+head | 3 | second method / second method | 10.46 |
| ratio BIOT / SleepFM encoder only | 3 | second method / second method | 11.20 |
| ratio BIOT / SleepFM encoder+head | 3 | BIOT FlopCounterMode / SleepFM second method | 10.34 |

- The approved 5.6x and 10.5x are reproduced: 5.61x and 10.46x, BIOT against SleepFM encoder plus head, second method on both sides.
- Against the SleepFM encoder alone the ratios are 6.28x and 11.20x. The wording "than the SleepFM encoder" should say "encoder plus head" to match 5.6x and 10.5x.
- With BIOT's FlopCounterMode count instead, the 3-channel ratio is 10.34x (10.3x, not 10.5x).

## Step E. T4, seed noise

Campaign, 5 folds x 5 seeds in every cell. No cell has fewer than 5 seeds. `sd_within_fold_pooled` is the SD over seeds within a fold, pooled over the 5 folds. `sd_seed_means` is the SD over seeds of the 5-fold mean, which is the noise on a T1-style number.

| model | condition | patience | n_folds | n_seeds | sd_within_fold_pooled | sd_within_fold_min | sd_within_fold_max | sd_seed_means | flag_fewer_than_5_seeds |
|---|---|---|---|---|---|---|---|---|---|
| SleepFM From-Scratch | 3 channels | 50 | 5 | 5 | 0.0028 | 0.0012 | 0.0045 | 0.0014 | False |
| SleepFM From-Scratch | EEG1 (Fz-Cz) | 50 | 5 | 5 | 0.0035 | 0.0024 | 0.0046 | 0.0021 | False |
| SleepFM From-Scratch | EEG2 (Cz-Oz) | 50 | 5 | 5 | 0.0032 | 0.0013 | 0.0048 | 0.0019 | False |
| SleepFM From-Scratch | EEG3 (C4-M1) | 50 | 5 | 5 | 0.0024 | 0.0018 | 0.0030 | 0.0009 | False |
| SleepFM Next-Token | 3 channels | 50 | 5 | 5 | 0.0026 | 0.0014 | 0.0037 | 0.0011 | False |
| SleepFM Next-Token | EEG1 (Fz-Cz) | 50 | 5 | 5 | 0.0027 | 0.0010 | 0.0033 | 0.0008 | False |
| SleepFM Next-Token | EEG2 (Cz-Oz) | 50 | 5 | 5 | 0.0029 | 0.0012 | 0.0035 | 0.0024 | False |
| SleepFM Next-Token | EEG3 (C4-M1) | 50 | 5 | 5 | 0.0029 | 0.0012 | 0.0047 | 0.0016 | False |
| BIOT | 3 channels | 20 | 5 | 5 | 0.0038 | 0.0022 | 0.0053 | 0.0016 | False |
| BIOT | EEG1 (Fz-Cz) | 20 | 5 | 5 | 0.0037 | 0.0016 | 0.0061 | 0.0017 | False |
| BIOT | EEG2 (Cz-Oz) | 20 | 5 | 5 | 0.0039 | 0.0022 | 0.0053 | 0.0016 | False |
| BIOT | EEG3 (C4-M1) | 20 | 5 | 5 | 0.0037 | 0.0015 | 0.0054 | 0.0018 | False |

- Pooled within-fold seed SD: 0.0024 to 0.0039 over the 12 cells, mean 0.0032. SleepFM 0.0024 to 0.0035, BIOT 0.0037 to 0.0039.
- SleepFM single-channel cells pooled together: 0.0029. This is close to the approved p50 value of about 0.0032 (from an earlier pilot on fold 0).
- The approved p10 value of about 0.0074 cannot be checked. The campaign has no patience-10 runs.
- SD of the 5-fold mean over seeds: 0.0008 to 0.0024, mean 0.0016.

## Step F. Abstract facts block

Tags: [CM] from confusion matrices, [JSON] from JSON, [CP] from compute profile. Primary values are from the single-seed runs behind the approved numbers. Campaign values are given as a cross-check.

**Single-channel macro F1, single-seed runs [CM]:**

| Model | EEG1 (Fz-Cz) | EEG2 (Cz-Oz) | EEG3 (C4-M1) |
|---|---|---|---|
| SleepFM From-Scratch | 0.6835 | 0.6843 | 0.6886 |
| SleepFM Next-Token | 0.7015 | 0.6966 | 0.6964 |
| BIOT | 0.6976 | 0.6887 | 0.6998 |

Campaign cross-check [JSON]: From-Scratch 0.7023, 0.7050, 0.7083. Next-Token 0.7125, 0.7115, 0.7173. BIOT 0.6960, 0.6876, 0.6987.

**Three-channel reference [CM]:** SleepFM From-Scratch 0.7306 (p10 run) and 0.7451 (p50 run). SleepFM Next-Token 0.7346 (p10 run) and 0.7394 (p50 run). BIOT 0.7541.

**Drop from three channels to one [CM]**, reference with the singles' patience:
- All 9 pairs: between 0.0331 and 0.0655, averaging 0.0468.
- SleepFM From-Scratch: between 0.0420 and 0.0471, averaging 0.0452.
- SleepFM Next-Token: between 0.0331 and 0.0382, averaging 0.0364.
- BIOT: between 0.0543 and 0.0655, averaging 0.0588.

Against the SleepFM p50 three-channel run [CM]: all 9 pairs between 0.0380 and 0.0655, averaging 0.0532 (From-Scratch 0.0565 to 0.0616, average 0.0596. Next-Token 0.0380 to 0.0431, average 0.0413. BIOT unchanged).

Campaign cross-check [JSON]: all 9 pairs between 0.0234 and 0.0678, averaging 0.0422 (From-Scratch 0.0352 to 0.0413, average 0.0383. Next-Token 0.0234 to 0.0291, average 0.0269. BIOT 0.0568 to 0.0678, average 0.0613).

**Best channel per stage, per-stage F1 [CM], same in the campaign [JSON]:**

| Model | Wake | N1 | N2 | N3 | REM |
|---|---|---|---|---|---|
| SleepFM From-Scratch | EEG2 | EEG2 | EEG1 | EEG3 | EEG1 |
| SleepFM Next-Token | EEG2 | EEG2 | EEG1 | EEG3 | EEG3 |
| BIOT | EEG3 | EEG2 | EEG1 | EEG3 | EEG1 |

**FLOPs per night [CP]:** BIOT needs 5.6x (1 channel) and 10.5x (3 channels) the FLOPs of the SleepFM encoder plus head.

**Seed SD of macro F1 [JSON]:** pooled within-fold SD between 0.0024 and 0.0039, averaging 0.0032, over 12 model x input cells with 5 seeds each.

## Gaps

1. Campaign: no confusion matrices. Per-stage recall, precision and Cohen's kappa are missing for all three models. Only per-stage F1 and macro F1 exist. Seed SD for recall, precision and kappa cannot be given.
2. Single-seed runs: one seed per fold. Recall, precision and kappa have fold SD but no seed SD.
3. The campaign does not reproduce the approved SleepFM single-channel numbers. It is 0.0105 to 0.0213 higher (different runs, patience 50 against 10).
4. Two approved values differ from the recomputed mean by just over 0.0005 (From-Scratch EEG1 and Next-Token EEG1). Likely double rounding.
5. The campaign has no patience-10 runs. The approved seed SD of about 0.0074 cannot be checked.
6. Claim (iii) fails at four decimals for BIOT (0.0112 and 0.0110 against 0.011).
7. Claim (ii) rests on two margins below seed noise (BIOT N1, From-Scratch N2 in the campaign). It does not hold by recall.
8. The FLOPs ratios 5.6x and 10.5x are against SleepFM encoder plus head, not the encoder alone (6.3x and 11.2x).
9. BIOT is scored on 34,249 more epochs than SleepFM (2,607,753 against 2,573,504) over the same 2056 subjects.
10. 34 fold-0 campaign runs had their metrics recovered from logs after a crash. Their timing fields are empty.
11. All 100 BIOT campaign runs stopped at epoch 24. 14 are flagged as possibly truncated by the epoch cap.
