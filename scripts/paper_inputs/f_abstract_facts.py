"""Step F: abstract facts block. Reads the CSVs written by steps B to E.

Primary run set: the single-seed runs behind the approved numbers (macro F1 recomputed
from the confusion matrices, identical to the stored fold values). Campaign values
(5 seeds) are added as secondary lines. Each line carries a source tag:
"from JSON", "from confusion matrices" or "from compute profile".
Writes results/paper_inputs/abstract_facts.csv.
Run from the repo root (after b to e): python scripts/paper_inputs/f_abstract_facts.py
"""
import numpy as np
import pandas as pd

import common as C


def rng(vals):
    vals = np.asarray(vals)
    return f"between {vals.min():.4f} and {vals.max():.4f}, averaging {vals.mean():.4f}"


def main():
    t2 = pd.read_csv(C.OUT_DIR / "t2_per_stage.csv")
    t3 = pd.read_csv(C.OUT_DIR / "t3_flops.csv")
    t4 = pd.read_csv(C.OUT_DIR / "t4_seed_noise.csv")
    cl = pd.read_csv(C.OUT_DIR / "claim_checks.csv")

    def mf(source, m, c):
        s = t2[(t2.source == source) & (t2.model == m) & (t2.condition == c) & (t2.metric == "macro_f1")]
        return float(s["mean"].iloc[0])

    rows = []
    add = lambda **kw: rows.append(kw)
    CM, JS, CP = "from confusion matrices", "from JSON", "from compute profile"
    SS, CA = "single-seed runs (approved)", "campaign, 5 seeds"

    for m in C.MODELS:
        for ch in C.SINGLE:
            add(fact="single-channel macro F1", model=m, channel=f"{ch} ({C.CHANNEL_NAMES[ch]})",
                value=f"{mf('confusion', m, ch):.4f}", patience=C.STATS_PATIENCE[(m, ch)], run_set=SS, source_tag=CM)
    for m in C.MODELS:
        for c in (["3ch_p10", "3ch"] if m != "BIOT" else ["3ch"]):
            add(fact="three-channel reference macro F1", model=m, channel=c, value=f"{mf('confusion', m, c):.4f}",
                patience=C.STATS_PATIENCE[(m, c)], run_set=SS, source_tag=CM)

    def drops(source, ref_of):
        return {m: [mf(source, m, ref_of(m)) - mf(source, m, ch) for ch in C.SINGLE] for m in C.MODELS}

    for label, source, ref_of, rs, tag in [
        ("reference = three-channel run with the singles' patience (SleepFM p10, BIOT p20)", "confusion", lambda m: C.STATS_REF[m], SS, CM),
        ("reference = three-channel benchmark (SleepFM p50, BIOT p20)", "confusion", lambda m: "3ch", SS, CM),
        ("campaign, singles and three-channel share patience within model (SleepFM p50, BIOT p20)", "campaign", lambda m: "3ch", CA, JS),
    ]:
        d = drops(source, ref_of)
        allv = sum(d.values(), [])
        add(fact="drop three to one channel, all 9 model x channel pairs", model="all", channel="all",
            value=rng(allv), patience="", run_set=rs, source_tag=tag, note=label)
        for m in C.MODELS:
            add(fact="drop three to one channel, per model", model=m, channel="EEG1/EEG2/EEG3",
                value=rng(d[m]) + " (" + ", ".join(f"{x:.4f}" for x in d[m]) + ")", patience="", run_set=rs, source_tag=tag, note=label)

    for _, r in cl[(cl.claim == "ii") & (cl.setup.isin(["confusion, per-stage f1", "campaign, per-stage f1"]))].iterrows():
        src = r.setup.split(",")[0]
        add(fact="best channel per stage (per-stage F1)", model=r.model, channel="",
            value="; ".join(f"{s} {r[f'best_{s}']}" for s in C.STAGES), patience="",
            run_set=SS if src == "confusion" else CA, source_tag=CM if src == "confusion" else JS)

    for n in (1, 3):
        r = t3[(t3.component == "ratio BIOT / SleepFM encoder+head") & (t3.channels == n) & (t3.method == "second method / second method")]
        add(fact="FLOPs per night ratio, BIOT / SleepFM encoder+head", model="BIOT vs SleepFM", channel=f"{n} channel(s)",
            value=f"{float(r.ratio.iloc[0]):.1f}x ({float(r.ratio.iloc[0]):.3f})", patience="", run_set="", source_tag=CP)

    add(fact="seed SD of macro F1 (pooled within-fold), range over 12 model x channel cells", model="all", channel="all",
        value=f"{t4.sd_within_fold_pooled.min():.4f} to {t4.sd_within_fold_pooled.max():.4f}, mean {t4.sd_within_fold_pooled.mean():.4f}",
        patience="SleepFM 50, BIOT 20", run_set=CA, source_tag=JS)
    add(fact="seed SD of the 5-fold mean macro F1, range over 12 cells", model="all", channel="all",
        value=f"{t4.sd_seed_means.min():.4f} to {t4.sd_seed_means.max():.4f}, mean {t4.sd_seed_means.mean():.4f}",
        patience="SleepFM 50, BIOT 20", run_set=CA, source_tag=JS)

    af = pd.DataFrame(rows)
    C.write_csv(af, "abstract_facts.csv")
    with pd.option_context("display.width", 250, "display.max_colwidth", 120):
        print(af.to_string(index=False))


if __name__ == "__main__":
    main()
