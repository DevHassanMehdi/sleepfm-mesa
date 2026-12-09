# Paper inputs: EEG channel paper

These scripts produce every number in `results/09_paper_inputs.md` and the CSVs in `results/paper_inputs/`.
They read archives only. They do not train, infer, profile or use a GPU.

## Inputs (read-only)

| File | Used for |
|---|---|
| `/projappl/project_2019517/archive/seedchannel_campaign_results_2026-12-07.tar.gz` (+ `.md5`) | 300 campaign result JSONs and `manifest.json`. Macro F1, accuracy and per-stage F1 per run. |
| `/projappl/project_2019517/archive/eeg_channels_statistics_2026-12-07.tar.gz` (+ `.md5`) | `fold_level_metrics.csv`, `per_subject_confusion.npz` (single-seed runs behind the approved numbers), `part_e2_flops_v2.json` (stored compute profile). |

Each archive is checked against its `.md5` file and extracted to `$TMPDIR/paper_inputs_extract/` (outside the repo).
Set `PAPER_ARCHIVE_DIR` to read the archives from another folder.

## Commands

Run from the repo root. Needs numpy and pandas (on Roihu: `module load python-data`).

```bash
bash scripts/paper_inputs/run_all.sh
```

or one step at a time:

| Script | Step | Output |
|---|---|---|
| `a_inventory.py` | A, run inventory | `inventory.csv` |
| `b_t1_macro_f1.py` | B, T1 macro F1 check | `t1_macro_f1.csv` |
| `c_t2_per_stage.py` | C, T2 per-stage metrics and claims (i) to (iii) | `t2_per_stage.csv`, `claim_checks.csv` |
| `d_t3_flops.py` | D, T3 FLOPs per night | `t3_flops.csv` |
| `e_t4_seed_noise.py` | E, T4 seed noise | `t4_seed_noise.csv` |
| `f_abstract_facts.py` | F, abstract facts | `abstract_facts.csv` |
| `g_markdown_tables.py` | markdown tables for the note (stdout) | none |

`common.py` holds paths, labels, the approved numbers and the confusion-matrix metrics.

## Definitions

- Confusion matrices: rows are true stages, columns are predicted stages, order Wake, N1, N2, N3, REM.
- Per fold: subject matrices are summed within the fold, then recall, precision, F1 and Cohen's kappa are computed. Mean and SD (ddof 1) over the 5 folds.
- Pooled: all subject matrices of a run set are summed, then metrics are computed once.
- Campaign: mean over 25 runs. SD over folds uses the seed-averaged fold values. SD over seeds uses the fold-averaged seed values.
- Seed SD (T4): per fold, SD over 5 seeds (ddof 1). Pooled as the square root of the mean variance over the 5 folds.
- One night is 960 30-s epochs.
