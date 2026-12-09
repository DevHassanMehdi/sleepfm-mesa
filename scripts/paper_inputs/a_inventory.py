"""Step A: inventory of the 300-run seed/channel campaign and the single-seed statistics archive.

Writes results/paper_inputs/inventory.csv. Read-only on all inputs.
Run from the repo root: python scripts/paper_inputs/a_inventory.py
"""
import json

import numpy as np
import pandas as pd

import common as C


def main():
    for tgz in (C.CAMPAIGN_TGZ, C.STATS_TGZ):
        exp, got = C.verify_md5(tgz)
        print(f"md5 OK {tgz.name}: {got}")

    df = C.load_campaign()
    manifest = json.load(open(C.campaign_dir() / "manifest.json"))
    print(f"campaign result JSONs: {len(df)}, manifest entries: {len(manifest)}")
    assert sorted(df["index"]) == sorted(m["index"] for m in manifest)

    # Per-class F1 ordering check: mean of the 5 values must equal macro F1.
    pcf = np.vstack(df["per_class_f1"].to_numpy())
    print("max |mean(per_class_f1) - macro_f1|:", float(np.abs(pcf.mean(1) - df["macro_f1"]).max()))

    rows = []
    for (m, c), g in df.groupby(["model_name", "cond"]):
        rows.append(dict(
            source="campaign (300 runs)", model=m, condition=c,
            n_runs=len(g), n_folds=g["fold"].nunique(), n_seeds=g["seed"].nunique(),
            folds=" ".join(map(str, sorted(g["fold"].unique()))),
            seeds=" ".join(map(str, sorted(g["seed"].unique()))),
            patience=" ".join(map(str, sorted(g["patience"].unique()))),
            has_macro_f1=True, has_per_class_f1=True, has_per_class_recall=False,
            has_per_class_precision=False, has_kappa=False, has_confusion_matrix=False,
            n_truncated_by_cap=int(g["possibly_truncated_by_cap"].sum()),
            biot_stop_reasons=" ".join(f"{k}:{v}" for k, v in g["biot_stop_reason"].value_counts().items()),
            n_recovered_from_log=int((g.get("recovered_from_crash") == True).sum()),
            json_keys=" ".join(sorted(set().union(*[
                set(json.load(open(C.campaign_dir() / f"result_{i:03d}.json")).keys()) for i in g["index"]
            ]))),
        ))

    fl = C.load_fold_level()
    cms = C.load_confusions()
    for (m, c), g in fl.groupby(["model", "cond"]):
        subj, folds, cm = cms[(m, c)]
        rows.append(dict(
            source="single-seed runs (eeg_channels_statistics archive)", model=m, condition=c,
            n_runs=len(g), n_folds=g["fold"].nunique(), n_seeds=1, folds=" ".join(map(str, sorted(g["fold"].unique()))),
            seeds="1 (single run per fold)", patience=str(C.STATS_PATIENCE[(m, c)]),
            has_macro_f1=True, has_per_class_f1=True, has_per_class_recall=True,
            has_per_class_precision=True, has_kappa=True, has_confusion_matrix=True,
            n_truncated_by_cap=np.nan, biot_stop_reasons="", n_recovered_from_log=np.nan,
            json_keys=f"fold_level_metrics.csv: {' '.join(fl.columns[:6])}; per_subject_confusion.npz: subjects, fold, cm ({cm.shape[0]} subjects x 5 x 5)",
        ))
    inv = pd.DataFrame(rows)
    order = {m: i for i, m in enumerate(C.MODELS)}
    inv = inv.sort_values(["source", "model", "condition"], key=lambda s: s.map(order) if s.name == "model" else s)
    C.write_csv(inv, "inventory.csv")
    print(inv[["source", "model", "condition", "n_runs", "n_folds", "n_seeds", "patience", "n_truncated_by_cap", "biot_stop_reasons"]].to_string(index=False))

    # Are the single-seed runs the same runs as campaign seed 1?
    camp1 = df[df.seed == 1].set_index(["model_name", "cond", "fold"])["macro_f1"]
    fl_i = fl.set_index(["model", "cond", "fold"])["macro_f1"]
    common_idx = camp1.index.intersection(fl_i.index)
    d = (camp1.loc[common_idx] - fl_i.loc[common_idx]).abs()
    print("\n|campaign seed 1 - single-seed run| per fold, max by model x cond:")
    print(d.groupby(level=[0, 1]).max().round(4).to_string())
    print("\nepochs evaluated over the 5 test folds (sum of n_test, campaign seed 1):")
    print(df[df.seed == 1].groupby(["model_name", "cond"])["n_test"].sum().to_string())


if __name__ == "__main__":
    main()
