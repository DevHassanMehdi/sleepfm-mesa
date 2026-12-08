"""Runs one encoder over all MESA nights for one EEG channel, saving one
embedding per epoch (float16) per subject, plus a manifest.

TinySleepNet is deliberately NOT a valid --model choice here (Gate 2): it
has no pretrained weights, so a frozen-embedding pass would just be
random-init noise. It's trained end-to-end instead, via
forecast/train_head.py --train_encoder.

GPU only -- imports torch via the chosen encoder module. Never run this on
the login node.

Output: /scratch/project_2019517/forecast/embeddings/mesa/<model>_<channel>_v1/
  <subject_id>.npz  -- {"embedding": float16 [n_epochs, dim]}
  manifest.json
"""
import argparse
import glob
import json
import os
import sys
import time

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

EEG_CAUSAL_DIR = "/scratch/project_2019517/forecast/eeg_causal/mesa/v1"
OUT_ROOT = "/scratch/project_2019517/forecast/embeddings/mesa"
EPOCH_SEC = 30
MESA_HZ = 128
SAMPLES_PER_EPOCH = MESA_HZ * EPOCH_SEC  # 3840

ENCODERS = {
    "biot": "biot",
    "labram": "labram",
    "hypnos": "hypnos",
    "sleeplm": "sleeplm",
    "singlem": "singlem",
}


def load_channel_epochs(subject_id, channel):
    path = os.path.join(EEG_CAUSAL_DIR, f"{subject_id}.hdf5")
    with h5py.File(path, "r") as hdf:
        signal = hdf[channel][:].astype(np.float32)  # already uV, 128 Hz
    n_epochs = len(signal) // SAMPLES_PER_EPOCH
    signal = signal[: n_epochs * SAMPLES_PER_EPOCH]
    return signal.reshape(n_epochs, SAMPLES_PER_EPOCH)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=sorted(ENCODERS))
    parser.add_argument("--channel", default="EEG3", choices=["EEG1", "EEG2", "EEG3"],
                         help="EEG3 = C4(+)-M1(-), the channel mapped into every "
                              "encoder's forced single-channel slot per Gate 2.")
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch_size", type=int, default=64,
                         help="Epochs per encoder call -- a batching convenience only; "
                              "every encoder processes each epoch independently regardless.")
    parser.add_argument("--limit", type=int, default=None,
                         help="Process only the first N subjects (sorted by filename).")
    parser.add_argument("--skip_existing", action="store_true")
    args = parser.parse_args()

    out_dir = args.out_dir or os.path.join(OUT_ROOT, f"{args.model}_{args.channel}_v1")
    os.makedirs(out_dir, exist_ok=True)

    encoder_module = __import__(f"encoders.{ENCODERS[args.model]}", fromlist=["embed"])
    embed_fn = encoder_module.embed
    embed_dim = encoder_module.EMBED_DIM

    subject_files = sorted(glob.glob(os.path.join(EEG_CAUSAL_DIR, "*.hdf5")))
    subject_ids = [os.path.basename(f)[: -len(".hdf5")] for f in subject_files]
    if args.limit is not None:
        subject_ids = subject_ids[: args.limit]

    t0 = time.time()
    processed, failures = [], []
    for subject_id in subject_ids:
        out_path = os.path.join(out_dir, f"{subject_id}.npz")
        if args.skip_existing and os.path.exists(out_path):
            processed.append(subject_id)
            continue
        try:
            epochs = load_channel_epochs(subject_id, args.channel)
            chunks = []
            for i in range(0, len(epochs), args.batch_size):
                chunks.append(embed_fn(epochs[i:i + args.batch_size], device=args.device))
            embedding = np.concatenate(chunks, axis=0).astype(np.float16)
            assert embedding.shape == (len(epochs), embed_dim), embedding.shape
            np.savez_compressed(out_path, embedding=embedding)
            processed.append(subject_id)
        except Exception as e:
            failures.append((subject_id, str(e)))
            print(f"FAILED {subject_id}: {e}", file=sys.stderr)
    dt = time.time() - t0

    manifest = dict(
        model=args.model, channel=args.channel, embed_dim=embed_dim,
        eeg_causal_dir=EEG_CAUSAL_DIR, subject_count=len(processed),
        failure_count=len(failures), failures=failures,
        elapsed_seconds=dt, timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
    )
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, default=str)

    print(f"Processed {len(processed)} subjects ({len(failures)} failures) "
          f"in {dt:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
