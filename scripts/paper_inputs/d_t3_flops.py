"""Step D: Table T3, FLOPs per night, from the stored compute-profile output.

Input: part_e2_flops_v2.json in the eeg_channels_statistics archive (written by
scripts/analysis/compute_profile.py). Nothing is profiled here.
One night = 960 30-s epochs (8 h), as in the stored output.

Two counting methods are stored:
  FlopCounterMode : PyTorch op-level counter. Under no_grad it misses the fused
                    transformer fast path, so it undercounts the SleepFM encoder and head.
  second method   : fvcore with grad enabled plus hand-added LSTM, attention matmul,
                    STFT and elementwise terms. The stored notes call this the trustworthy figure.
Writes results/paper_inputs/t3_flops.csv.
Run from the repo root: python scripts/paper_inputs/d_t3_flops.py
"""
import json

import pandas as pd

import common as C

EPOCHS_PER_NIGHT = 960


def main():
    v2 = json.load(open(C.stats_dir() / "part_e2_flops_v2.json"))
    biot = {r["condition"]: r for r in v2 if r["model"] == "BIOT"}
    enc = {r["condition"]: r for r in v2 if r["component"] == "encoder"}
    head = next(r for r in v2 if r["component"] == "head")

    rows = []
    for nch, cond in [(1, "1 channel"), (3, "3 channels")]:
        b_fcm = biot[cond]["flops_flopcountermode"] * EPOCHS_PER_NIGHT
        b_2nd = biot[cond]["flops_second_method_total"] * EPOCHS_PER_NIGHT
        assert b_fcm == biot[cond]["flops_per_night"]
        e_2nd = enc[cond]["flops_per_night_second_method"]
        e_fcm = enc[cond]["flops_per_night_flopcountermode"]
        h_2nd = head["flops_second_method_total_per_night"]
        rows += [
            dict(component="BIOT end-to-end", channels=nch, method="second method", flops_per_night=b_2nd),
            dict(component="BIOT end-to-end", channels=nch, method="FlopCounterMode", flops_per_night=b_fcm),
            dict(component="SleepFM encoder", channels=nch, method="second method", flops_per_night=e_2nd),
            dict(component="SleepFM encoder", channels=nch, method="FlopCounterMode (undercount)", flops_per_night=e_fcm),
            dict(component="SleepFM head", channels=nch, method="second method", flops_per_night=h_2nd),
            dict(component="SleepFM encoder+head", channels=nch, method="second method", flops_per_night=e_2nd + h_2nd),
            dict(component="ratio BIOT / SleepFM encoder+head", channels=nch, method="second method / second method", ratio=b_2nd / (e_2nd + h_2nd)),
            dict(component="ratio BIOT / SleepFM encoder only", channels=nch, method="second method / second method", ratio=b_2nd / e_2nd),
            dict(component="ratio BIOT / SleepFM encoder+head", channels=nch, method="BIOT FlopCounterMode / SleepFM second method", ratio=b_fcm / (e_2nd + h_2nd)),
        ]
    t3 = pd.DataFrame(rows)
    t3["note"] = "SleepFM From-Scratch and Next-Token share this architecture, so FLOPs are identical for both"
    C.write_csv(t3, "t3_flops.csv")
    with pd.option_context("display.width", 200, "display.float_format", "{:,.3f}".format):
        print(t3.drop(columns="note").to_string(index=False))


if __name__ == "__main__":
    main()
