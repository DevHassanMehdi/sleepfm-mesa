"""Step C: Table T2, per-stage recall, precision, F1 and Cohen's kappa, plus claim checks (i)-(iii).

Sources:
  confusion   : per-subject 5x5 confusion matrices of the single-seed runs (the approved runs).
                Summed per fold -> metrics per fold (mean, SD over 5 folds), and summed over
                all folds -> pooled metrics. Gives recall, precision, F1, kappa.
  campaign    : the 300 campaign JSONs. Only per-stage F1 and macro F1 exist there.
                Mean over 25 runs, SD over folds (of seed-averaged fold values) and
                SD over seeds (of fold-averaged seed values). No recall, precision or kappa.
Writes results/paper_inputs/t2_per_stage.csv and results/paper_inputs/claim_checks.csv.
Run from the repo root: python scripts/paper_inputs/c_t2_per_stage.py
"""
import numpy as np
import pandas as pd

import common as C

CHECK_TOL = 1e-4


def confusion_rows(fl):
    cms = C.load_confusions()
    rows, checks = [], []
    for (m, c), (subj, folds, cm) in cms.items():
        assert len(set(subj)) == 2056, (m, c, len(set(subj)))
        per_fold = []
        for f in sorted(np.unique(folds)):
            met = C.metrics_from_cm(cm[folds == f].sum(0))
            stored = fl[(fl.model == m) & (fl.cond == c) & (fl.fold == f)]
            checks.append(dict(model=m, condition=c, fold=int(f), macro_f1_from_cm=met["macro_f1"],
                               macro_f1_stored=float(stored.macro_f1.iloc[0]),
                               n_epochs_cm=int(cm[folds == f].sum()), n_epochs_stored=int(stored.n_valid.iloc[0])))
            per_fold.append(met)
        pf = pd.DataFrame(per_fold)
        pooled = C.metrics_from_cm(cm.sum(0))
        for key in pf.columns:
            metric, stage = (key.split("_", 1) if key.startswith(("recall_", "precision_", "f1_")) else (key, "all"))
            rows.append(dict(source="confusion", model=m, condition=c, patience=C.STATS_PATIENCE[(m, c)],
                             metric=metric, stage=stage, n_folds=len(pf), n_seeds=1,
                             mean=pf[key].mean(), sd_folds=pf[key].std(ddof=1), sd_seeds=np.nan,
                             pooled=pooled[key]))
    return rows, pd.DataFrame(checks)


def campaign_rows():
    camp = C.load_campaign()
    rows = []
    for (m, c), g in camp.groupby(["model_name", "cond"]):
        for key in ["macro_f1", "accuracy"] + [f"f1_{s}" for s in C.STAGES]:
            metric, stage = (key.split("_", 1) if key.startswith("f1_") else (key, "all"))
            rows.append(dict(source="campaign", model=m, condition=c, patience=int(g.patience.iloc[0]),
                             metric=metric, stage=stage, n_folds=g.fold.nunique(), n_seeds=g.seed.nunique(),
                             mean=g[key].mean(),
                             sd_folds=g.groupby("fold")[key].mean().std(ddof=1),
                             sd_seeds=g.groupby("seed")[key].mean().std(ddof=1),
                             pooled=np.nan))
    return rows


def val(t2, source, m, c, metric, stage="all", col="mean"):
    s = t2[(t2.source == source) & (t2.model == m) & (t2.condition == c) & (t2.metric == metric) & (t2.stage == stage)]
    return float(s[col].iloc[0])


def claims(t2):
    out = []
    # (i) per-stage drop, single vs three channels. Positive = three channels higher.
    setups = [
        ("confusion", "f1", lambda m: C.STATS_REF[m], "single-seed runs, per-stage F1, reference = 3ch run with same patience as singles (SleepFM p10, BIOT p20)"),
        ("confusion", "recall", lambda m: C.STATS_REF[m], "single-seed runs, per-stage recall, same reference"),
        ("confusion", "f1", lambda m: "3ch", "single-seed runs, per-stage F1, reference = 3ch benchmark (SleepFM p50, BIOT p20)"),
        ("campaign", "f1", lambda m: "3ch", "campaign, per-stage F1, 5 seeds, singles and 3ch share patience within model"),
    ]
    for source, metric, ref_of, label in setups:
        for m in C.MODELS:
            ref = ref_of(m)
            drops = {s: np.mean([val(t2, source, m, ref, metric, s) - val(t2, source, m, ch, metric, s) for ch in C.SINGLE])
                     for s in C.STAGES}
            mf = np.mean([val(t2, source, m, ref, "macro_f1") - val(t2, source, m, ch, "macro_f1") for ch in C.SINGLE])
            ranked = sorted(drops, key=drops.get, reverse=True)
            out.append(dict(claim="i", setup=label, model=m, reference=ref,
                            **{f"drop_{s}": drops[s] for s in C.STAGES}, drop_macro_f1=mf,
                            stage_rank_by_drop=" > ".join(ranked),
                            n1_rem_top2=set(ranked[:2]) == {"N1", "REM"},
                            wake_n2_bottom2=set(ranked[-2:]) == {"Wake", "N2"}))
    # (ii) best channel per stage.
    for source, metric in [("confusion", "f1"), ("confusion", "recall"), ("confusion", "precision"), ("campaign", "f1")]:
        for m in C.MODELS:
            r = dict(claim="ii", setup=f"{source}, per-stage {metric}", model=m)
            for s in C.STAGES:
                v = {ch: val(t2, source, m, ch, metric, s) for ch in C.SINGLE}
                best = max(v, key=v.get)
                r[f"best_{s}"] = best
                r[f"margin_{s}"] = v[best] - sorted(v.values())[-2]
            r["claim_ii_holds"] = (r["best_N2"], r["best_N3"], r["best_N1"]) == ("EEG1", "EEG3", "EEG2")
            out.append(r)
    # (iii) best minus worst single-channel macro F1 within a model.
    for source in ["confusion", "campaign"]:
        for m in C.MODELS:
            v = {ch: val(t2, source, m, ch, "macro_f1") for ch in C.SINGLE}
            gap = max(v.values()) - min(v.values())
            out.append(dict(claim="iii", setup=f"{source}, macro F1 mean over folds" + (" and seeds" if source == "campaign" else ""),
                            model=m, best=max(v, key=v.get), worst=min(v, key=v.get), gap=gap, gap_le_0011=gap <= 0.011))
    return pd.DataFrame(out)


def main():
    fl = C.load_fold_level()
    rows, checks = confusion_rows(fl)
    rows += campaign_rows()
    t2 = pd.DataFrame(rows)
    order_c = {c: i for i, c in enumerate(["EEG1", "EEG2", "EEG3", "3ch_p10", "3ch"])}
    order_m = {m: i for i, m in enumerate(C.MODELS)}
    t2 = t2.sort_values(["source", "model", "condition", "metric", "stage"],
                        key=lambda s: s.map(order_m) if s.name == "model" else s.map(order_c) if s.name == "condition" else s)
    C.write_csv(t2, "t2_per_stage.csv")

    checks["abs_diff"] = (checks.macro_f1_from_cm - checks.macro_f1_stored).abs()
    print(f"macro F1 from confusion vs stored fold value: max abs diff {checks.abs_diff.max():.2e} "
          f"over {len(checks)} run-folds, all within {CHECK_TOL}: {bool((checks.abs_diff <= CHECK_TOL).all())}")
    print(f"epoch counts match stored n_valid: {bool((checks.n_epochs_cm == checks.n_epochs_stored).all())}")

    cl = claims(t2)
    C.write_csv(cl, "claim_checks.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.4f}".format):
        for k in ["i", "ii", "iii"]:
            print(f"\n=== claim {k} ===")
            print(cl[cl.claim == k].dropna(axis=1, how="all").drop(columns="claim").to_string(index=False))


if __name__ == "__main__":
    main()
