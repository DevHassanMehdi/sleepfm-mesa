"""Step B: Table T1, mean macro F1 per model x channel, checked against the approved numbers.

Two sources are reported side by side:
  single-seed : the 70 single-seed run-folds behind the approved numbers
                (fold_level_metrics.csv in the eeg_channels_statistics archive)
  campaign    : the 300-run seed/channel campaign JSONs (5 folds x 5 seeds per cell)
The approved numbers are never changed. Differences > 0.0005 are flagged.
Run from the repo root: python scripts/paper_inputs/b_t1_macro_f1.py
"""
import pandas as pd

import common as C

TOL = 0.0005


def main():
    fl = C.load_fold_level()
    camp = C.load_campaign()
    rows = []
    for (m, c), approved in C.APPROVED.items():
        g = fl[(fl.model == m) & (fl.cond == c)]
        cg = camp[(camp.model_name == m) & (camp.cond == c)]
        r = dict(model=m, condition=c, approved=approved,
                 single_seed_patience=C.STATS_PATIENCE[(m, c)],
                 single_seed_n_folds=len(g), single_seed_mean=g.macro_f1.mean(), single_seed_sd_folds=g.macro_f1.std(ddof=1))
        r["single_seed_diff"] = r["single_seed_mean"] - approved
        r["single_seed_flag"] = abs(r["single_seed_diff"]) > TOL
        if len(cg):
            seed_means = cg.groupby("seed").macro_f1.mean()
            r.update(campaign_patience=int(cg.patience.iloc[0]), campaign_n_runs=len(cg),
                     campaign_n_folds=cg.fold.nunique(), campaign_n_seeds=cg.seed.nunique(),
                     campaign_mean=cg.macro_f1.mean(),
                     campaign_sd_folds=cg.groupby("fold").macro_f1.mean().std(ddof=1),
                     campaign_sd_seed_means=seed_means.std(ddof=1))
            r["campaign_diff"] = r["campaign_mean"] - approved
            r["campaign_flag"] = abs(r["campaign_diff"]) > TOL
        rows.append(r)
    t1 = pd.DataFrame(rows)
    C.write_csv(t1, "t1_macro_f1.csv")
    with pd.option_context("display.width", 250, "display.float_format", "{:.5f}".format):
        print(t1.drop(columns=["single_seed_n_folds", "campaign_n_runs", "campaign_n_folds"]).to_string(index=False))


if __name__ == "__main__":
    main()
