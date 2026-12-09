"""Print the markdown tables used in results/09_paper_inputs.md from the CSVs in results/paper_inputs/.

Run from the repo root (after b to f): python scripts/paper_inputs/g_markdown_tables.py
"""
import pandas as pd

import common as C

COND_LABEL = {"EEG1": "EEG1 (Fz-Cz)", "EEG2": "EEG2 (Cz-Oz)", "EEG3": "EEG3 (C4-M1)",
              "3ch_p10": "3 channels (p10 run)", "3ch": "3 channels"}


def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


def pm(mean, sd):
    return f"{mean:.4f} ± {sd:.4f}"


def t2_table(t2, source, metric, value="fold"):
    rows = []
    d = t2[t2.source == source]
    for m in C.MODELS:
        for c in ["EEG1", "EEG2", "EEG3", "3ch_p10", "3ch"]:
            g = d[(d.model == m) & (d.condition == c)]
            if g.empty:
                continue
            r = {"Model": m, "Input": COND_LABEL[c], "Patience": int(g.patience.iloc[0])}
            for s in C.STAGES:
                x = g[(g.metric == metric) & (g.stage == s)].iloc[0]
                r[s] = (f"{x.pooled:.4f}" if value == "pooled" else
                        pm(x["mean"], x.sd_seeds) if value == "seed" else pm(x["mean"], x.sd_folds))
            for extra, lab in [("macro_f1", "Macro F1"), ("kappa", "Kappa")]:
                x = g[(g.metric == extra) & (g.stage == "all")]
                if len(x):
                    x = x.iloc[0]
                    r[lab] = (f"{x.pooled:.4f}" if value == "pooled" else
                              pm(x["mean"], x.sd_seeds) if value == "seed" else pm(x["mean"], x.sd_folds))
            rows.append(r)
    return md(pd.DataFrame(rows))


def main():
    t1 = pd.read_csv(C.OUT_DIR / "t1_macro_f1.csv")
    t2 = pd.read_csv(C.OUT_DIR / "t2_per_stage.csv")
    t3 = pd.read_csv(C.OUT_DIR / "t3_flops.csv")
    t4 = pd.read_csv(C.OUT_DIR / "t4_seed_noise.csv")

    print("## T1\n")
    r = t1.assign(**{
        "Input": t1.condition.map(COND_LABEL),
        "Approved": t1.approved.map("{:.3f}".format),
        "Single-seed mean": t1.single_seed_mean.map("{:.4f}".format),
        "Diff": t1.single_seed_diff.map("{:+.4f}".format),
        "Campaign mean (5 seeds)": t1.campaign_mean.map(lambda v: "" if pd.isna(v) else f"{v:.4f}"),
        "Campaign diff": t1.campaign_diff.map(lambda v: "" if pd.isna(v) else f"{v:+.4f}"),
        "Patience (single-seed / campaign)": [f"{a} / {'' if pd.isna(b) else int(b)}" for a, b in zip(t1.single_seed_patience, t1.campaign_patience)],
    })
    print(md(r[["model", "Input", "Approved", "Single-seed mean", "Diff", "Campaign mean (5 seeds)", "Campaign diff", "Patience (single-seed / campaign)"]].rename(columns={"model": "Model"})))

    for title, metric, value, source in [
        ("T2a per-stage F1, single-seed runs, mean ± SD over 5 folds", "f1", "fold", "confusion"),
        ("T2b per-stage recall, single-seed runs, mean ± SD over 5 folds", "recall", "fold", "confusion"),
        ("T2c per-stage precision, single-seed runs, mean ± SD over 5 folds", "precision", "fold", "confusion"),
        ("T2d per-stage F1, single-seed runs, pooled over folds", "f1", "pooled", "confusion"),
        ("T2e per-stage F1, campaign, mean over 25 runs ± SD over 5 seeds", "f1", "seed", "campaign"),
        ("T2f per-stage F1, campaign, mean over 25 runs ± SD over 5 folds", "f1", "fold", "campaign"),
    ]:
        print(f"\n## {title}\n")
        print(t2_table(t2, source, metric, value))

    print("\n## T3\n")
    fl = t3[t3.flops_per_night.notna()].copy()
    fl["GFLOPs per night"] = (fl.flops_per_night / 1e9).map("{:,.1f}".format)
    print(md(fl[["component", "channels", "method", "GFLOPs per night"]]))
    rt = t3[t3.ratio.notna()].copy()
    rt["ratio"] = rt.ratio.map("{:.2f}".format)
    print()
    print(md(rt[["component", "channels", "method", "ratio"]]))

    print("\n## T4\n")
    t4r = t4.assign(**{c: t4[c].map("{:.4f}".format) for c in ["sd_within_fold_pooled", "sd_within_fold_min", "sd_within_fold_max", "sd_fold0", "sd_seed_means"]})
    t4r["condition"] = t4r.condition.map(COND_LABEL)
    print(md(t4r[["model", "condition", "patience", "n_folds", "n_seeds", "sd_within_fold_pooled", "sd_within_fold_min", "sd_within_fold_max", "sd_seed_means", "flag_fewer_than_5_seeds"]]))


if __name__ == "__main__":
    main()
