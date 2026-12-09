"""Step E: Table T4, seed noise of macro F1 per model x channel, from the 300-run campaign.

For each model x condition (5 folds x 5 seeds):
  sd_within_fold_pooled : sqrt(mean over folds of the across-seed variance, ddof=1).
                          Same pooling as the approved 0.0074 / 0.0032 pilot values.
  sd_within_fold_min/max: smallest and largest single-fold across-seed SD.
  sd_fold0              : across-seed SD in fold 0 only.
  sd_seed_means         : SD over seeds of the 5-fold mean macro F1 (noise on a T1-style number).
Cells with fewer than 5 seeds are flagged.
Writes results/paper_inputs/t4_seed_noise.csv.
Run from the repo root: python scripts/paper_inputs/e_t4_seed_noise.py
"""
import numpy as np
import pandas as pd

import common as C


def main():
    camp = C.load_campaign()
    rows = []
    for (m, c), g in camp.groupby(["model_name", "cond"]):
        per_fold = g.groupby("fold").macro_f1.agg(lambda x: x.std(ddof=1))
        n_seeds_per_fold = g.groupby("fold").seed.nunique()
        rows.append(dict(
            model=m, condition=c, patience=int(g.patience.iloc[0]),
            n_folds=g.fold.nunique(), n_seeds=g.seed.nunique(), min_seeds_in_a_fold=int(n_seeds_per_fold.min()),
            flag_fewer_than_5_seeds=bool(n_seeds_per_fold.min() < 5),
            sd_within_fold_pooled=float(np.sqrt((per_fold**2).mean())),
            sd_within_fold_min=per_fold.min(), sd_within_fold_max=per_fold.max(),
            sd_fold0=per_fold.loc[0],
            sd_seed_means=g.groupby("seed").macro_f1.mean().std(ddof=1),
        ))
    t4 = pd.DataFrame(rows)
    order_m = {m: i for i, m in enumerate(C.MODELS)}
    t4 = t4.sort_values(["model", "condition"], key=lambda s: s.map(order_m) if s.name == "model" else s)
    C.write_csv(t4, "t4_seed_noise.csv")
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(t4.to_string(index=False))
    for col in ["sd_within_fold_pooled", "sd_seed_means"]:
        print(f"{col}: range {t4[col].min():.4f} to {t4[col].max():.4f}, mean {t4[col].mean():.4f}")
    sf = t4[t4.model != "BIOT"]
    print("SleepFM only, pooled over its 8 cells:",
          f"{np.sqrt((sf.sd_within_fold_pooled**2).mean()):.4f}")
    sf1 = sf[sf.condition != "3ch"]
    print("SleepFM single-channel only, pooled over its 6 cells (comparable to the approved p50 pilot value):",
          f"{np.sqrt((sf1.sd_within_fold_pooled**2).mean()):.4f}")


if __name__ == "__main__":
    main()
