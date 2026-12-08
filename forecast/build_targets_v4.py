"""Targets v4: same stage-array construction as v3 (by time, Unscored(-1)
fill for any epoch with no label row -- see build_targets_v3.py), but
fixes a censoring bug v3 introduced.

The bug: v3's bout/onset/duration/remaining logic is build_targets.py's
build_targets_for_stages(), UNCHANGED -- which never treats Unscored (-1)
specially; it is simply "not a member" of any event, like any other
non-matching stage. So a bout immediately followed by an Unscored epoch
was treated as cleanly ENDING there (duration_censored=0), exactly as if
we had positively observed the event stop -- when in fact we have no
labels for what happens during the unscored stretch, so the bout could
have continued through it. Concretely: in v2, a recording's final wake
bout touched the literal last epoch of the recording and was correctly
duration-censored (excluded from "observed duration" statistics). In v3,
that same bout now ends one epoch early, at the new trailing Unscored
epoch -- and was wrongly scored as a complete, known-length observation.
That is why v3's wake duration/remaining-time baselines got worse, not
better.

v4 adds two rules on top of v3's bout-finding (which is otherwise
unchanged -- same events, same min_bout_epochs, same in_event_now):

  Rule 1: a bout whose epoch right after its own end is Unscored has an
  unknown true end -- treated exactly like a bout touching the last
  epoch of the recording: duration_censored=1 and remaining_censored=1
  along it.

  Rule 2: a bout whose epoch right before its own start is Unscored has
  an unknown true start. Every decision point t for which this bout is
  the "next" bout gets onset_censored=1 (onset_epochs itself is still
  reported -- same right-censored-lower-bound convention already used
  for "no bout at all") AND duration_censored=1 for that bout reference.

NaN stays reserved for "no applicable bout exists at all" (unchanged from
v1/v2/v3). v1, v2, v3 and their code are untouched.
"""
import argparse
import bisect
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from build_targets import CANONICAL_CODE, MESA_STAGE_CODE_MAP, get_git_commit, REPO_ROOT  # noqa: E402
from build_targets_v3 import (  # noqa: E402
    build_stage_array_by_time, get_eeg_epoch_count, load_config, EEG_CAUSAL_DIR,
)

UNSCORED_CODE = CANONICAL_CODE["Unscored"]  # -1

NOTE_V4_FIX = (
    "v4 fixes a censoring bug in v3: v3 reused build_targets_for_stages() "
    "unchanged, which never treats Unscored (-1) epochs specially -- so a "
    "bout immediately followed (or preceded) by an Unscored epoch was "
    "scored as if its end (or start) were positively observed. In "
    "particular, the 85 subjects whose causal EEG has one extra trailing "
    "epoch (now Unscored in v3) had their final wake bout wrongly "
    "'complete' instead of right-censored, which is why v3's wake "
    "duration_epochs/remaining_epochs baselines got measurably worse than "
    "v2's. v4 adds: (1) a bout followed by Unscored -> duration_censored=1, "
    "remaining_censored=1, same as touching the recording's last epoch; "
    "(2) a bout preceded by Unscored -> onset_censored=1 for every decision "
    "point referencing it as the next bout, and duration_censored=1 for "
    "that bout. v1/v2/v3 are untouched."
)


def build_targets_for_stages_v4(stages, events_config):
    """Same bout-finding as build_targets.build_targets_for_stages(), plus
    the two Unscored-adjacency censoring rules described in the module
    docstring. See that function's docstring for the base semantics this
    extends (strict "next bout" via bisect_right, NaN for no applicable
    bout, etc.)."""
    stages = np.asarray(stages)
    n = len(stages)
    out = {}

    for event_name, spec in events_config.items():
        event_codes = {CANONICAL_CODE[s] for s in spec["stages"]}
        min_bout = int(spec["min_bout_epochs"])

        member = np.isin(stages, list(event_codes))

        bouts = []  # (start, end_inclusive, length), sorted by start
        t = 0
        while t < n:
            if member[t]:
                start = t
                while t < n and member[t]:
                    t += 1
                end = t - 1
                length = end - start + 1
                if length >= min_bout:
                    bouts.append((start, end, length))
            else:
                t += 1

        starts = [b[0] for b in bouts]

        in_event_now = np.zeros(n, dtype=np.int8)
        for start, end, _ in bouts:
            in_event_now[start:end + 1] = 1

        # Rule 1: unknown true end -- touches the recording's last epoch,
        # OR the epoch right after it is Unscored.
        end_uncertain = [
            (end == n - 1) or (end + 1 < n and stages[end + 1] == UNSCORED_CODE)
            for start, end, _ in bouts
        ]
        # Rule 2: unknown true start -- the epoch right before it is Unscored.
        start_uncertain = [
            (start > 0 and stages[start - 1] == UNSCORED_CODE)
            for start, end, _ in bouts
        ]

        remaining_epochs = np.full(n, np.nan, dtype=np.float64)
        remaining_censored = np.zeros(n, dtype=np.float64)
        for (start, end, _), end_unc in zip(bouts, end_uncertain):
            for tt in range(start, end + 1):
                remaining_epochs[tt] = end - tt
            if end_unc:
                remaining_censored[start:end + 1] = 1.0

        onset_epochs = np.zeros(n, dtype=np.float64)
        onset_censored = np.zeros(n, dtype=np.int8)
        duration_epochs = np.zeros(n, dtype=np.float64)
        duration_censored = np.zeros(n, dtype=np.float64)

        for tt in range(n):
            idx = bisect.bisect_right(starts, tt)
            if idx < len(bouts):
                s, e, length = bouts[idx]
                onset_epochs[tt] = s - tt
                onset_censored[tt] = 1 if start_uncertain[idx] else 0
                duration_epochs[tt] = length
                duration_censored[tt] = 1.0 if (end_uncertain[idx] or start_uncertain[idx]) else 0.0
            else:
                onset_epochs[tt] = n - tt
                onset_censored[tt] = 1
                duration_epochs[tt] = np.nan
                duration_censored[tt] = np.nan

        out[event_name] = dict(
            in_event_now=in_event_now,
            onset_epochs=onset_epochs,
            onset_censored=onset_censored,
            duration_epochs=duration_epochs,
            duration_censored=duration_censored,
            remaining_epochs=remaining_epochs,
            remaining_censored=remaining_censored,
        )

    return out


def process_subject(label_path, stage_code_map, events_config, out_dir, eeg_dir):
    subject_id = os.path.basename(label_path)[: -len(".csv")]
    target_length = get_eeg_epoch_count(subject_id, eeg_dir)
    stages, n_out_of_range = build_stage_array_by_time(label_path, stage_code_map, target_length)
    targets = build_targets_for_stages_v4(stages, events_config)

    out_path = os.path.join(out_dir, f"{subject_id}.npz")
    arrays = {"stage": stages}
    for event_name, fields in targets.items():
        for field_name, arr in fields.items():
            arrays[f"{event_name}__{field_name}"] = arr
    np.savez_compressed(out_path, **arrays)
    return subject_id, target_length, n_out_of_range


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["mesa"], default="mesa")
    parser.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "targets_v4.yaml"),
                         help="Same event config as v3 (targets_v4.yaml is an exact copy).")
    parser.add_argument("--labels_dir", default="/scratch/project_2019517/sleepfm-data/mesa/labels")
    parser.add_argument("--eeg_dir", default=EEG_CAUSAL_DIR)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    stage_code_map = MESA_STAGE_CODE_MAP
    config = load_config(args.config)
    events_config = config["events"]

    os.makedirs(args.out_dir, exist_ok=True)

    label_files = sorted(glob.glob(os.path.join(args.labels_dir, "*.csv")))
    if args.limit is not None:
        label_files = label_files[: args.limit]

    t0 = time.time()
    processed = []
    out_of_range_subjects = []
    for lp in label_files:
        subject_id, n_epochs, n_oor = process_subject(lp, stage_code_map, events_config, args.out_dir, args.eeg_dir)
        processed.append((subject_id, n_epochs))
        if n_oor:
            out_of_range_subjects.append((subject_id, n_oor))
    dt = time.time() - t0

    manifest = dict(
        config=config,
        config_path=os.path.relpath(args.config, REPO_ROOT),
        dataset=args.dataset,
        labels_dir=args.labels_dir,
        eeg_dir=args.eeg_dir,
        stage_code_map=stage_code_map,
        git_commit=get_git_commit(),
        subject_count=len(processed),
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
        elapsed_seconds=dt,
        stage_array_construction="same as v3: by time (epoch = round(Start/30)) against the causal EEG file's epoch count, Unscored(-1) fill",
        bout_censoring="v4: adds Unscored-adjacency censoring rules on top of v3's unchanged bout-finding -- see build_targets_v4.py docstring",
        note_v4_fix=NOTE_V4_FIX,
        out_of_range_label_rows=out_of_range_subjects,
        gate1_decision=(
            "StageNumber authoritative over StageName. MESA code 3 covers "
            "both 'Stage 3 sleep' (149577 rows) and 'Stage 4 sleep' (210 "
            "rows) -> both map to N3 (R&K Stage 3/4 merged into AASM N3)."
        ),
    )
    with open(os.path.join(args.out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, default=str)

    print(f"Processed {len(processed)} subjects in {dt:.1f}s -> {args.out_dir}")
    if out_of_range_subjects:
        print(f"WARNING: {len(out_of_range_subjects)} subjects had label rows "
              f"pointing past the causal EEG's epoch count: {out_of_range_subjects}")


if __name__ == "__main__":
    main()
