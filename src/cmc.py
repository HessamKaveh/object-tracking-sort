"""Cache camera-motion transforms for the MOT17 studies (the estimator lives in slowtrack/cmc.py).

    python src/cmc.py --rates 30 15 10 6 3 2      # cache transforms for every stride the study needs
"""
import argparse
import os
import pickle

import cv2
import numpy as np

import mot
from slowtrack.cmc import IDENTITY, _grey, estimate  # noqa: F401

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cache_path(seq):
    return os.path.join(ROOT, "cache", f"cmc_{seq}.pkl")


def load(seq):
    """{(frame, stride): 2x3 transform from frame-stride to frame}; empty dict if not cached."""
    p = cache_path(seq)
    if not os.path.exists(p):
        return {}
    with open(p, "rb") as f:
        return pickle.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rates", type=float, nargs="+", default=[30, 15, 10, 6, 3, 2])
    ap.add_argument("--half", default="val")
    ap.add_argument("--dets", default="public_frcnn", help="detections used to mask people")
    args = ap.parse_args()
    from run_benchmark import load_dets
    dets = load_dets(args.dets)
    os.makedirs(os.path.join(ROOT, "cache"), exist_ok=True)
    for seq in mot.SEQS:
        fps = mot.seq_info(seq)["fps"]
        strides = sorted({max(1, round(fps / hz)) for hz in args.rates})
        frames = list(mot.half_frames(seq, args.half))
        out = load(seq)
        imgs = {}
        for f in frames:
            imgs[f] = _grey(cv2.imread(mot.frame_path(seq, f)), 0.5)
        for k in strides:
            for f in frames:
                if (f, k) in out or f - k not in imgs:
                    continue
                boxes = dets[seq].get(f - k, (np.zeros((0, 4)), None))[0]
                A = estimate(imgs[f - k], imgs[f], boxes * 0.5, scale=1.0)
                A[:, 2] *= 2.0                                     # images were pre-scaled by 0.5
                out[(f, k)] = A
            print(seq, "stride", k, "done", flush=True)
        with open(cache_path(seq), "wb") as fh:
            pickle.dump(out, fh)


if __name__ == "__main__":
    main()
