"""Where is the person *now*? Latency-aware forecasting with conformal safety margins.

The rate study (framerate_study.py) asks how often the tracker sees people. On a robot there is a second
delay: a detection of frame f only reaches the controller L seconds later (inference, transport, queueing),
and the controller keeps acting until the next one arrives. Whatever it uses is stale by

    staleness = latency + time since the last processed frame   (between L and L + 1/rate).

For every ground-truth person that the tracker knows (an output track matched to it at the last processed
frame), the person's box at query time q is compared with three predictions from that track:

* ``hold last``   the box at the last processed frame (what a naive pipeline publishes);
* ``Kalman``      the constant-velocity forecast to time q;
* ``Kalman + ego`` the same, then moved into frame q's image coordinates with the camera motion between the
                  last processed frame and q (composed frame-to-frame CMC; on a robot this would come from
                  odometry, and the camera image itself arrives without the detector's latency).

The nonconformity score is the margin, in units of the predicted box height, by which the prediction must be
grown on every side to contain the true box. Split conformal prediction with a **Mondrian split by staleness**
(optionally also by camera moving / static) turns it into a margin schedule m(staleness) with 1 - alpha
coverage. Calibration is leave-one-sequence-out, so the reported coverage is measured on a scene the margins
never saw. Samples within a sequence are correlated, so this is a test of the guarantee under a scene shift
rather than an i.i.d. claim.

    python src/latency_study.py collect --dets yolo11s_mot17
    python src/latency_study.py conformal
    python src/latency_study.py plot
"""
import argparse
import json
import math
import os

import numpy as np
from scipy.optimize import linear_sum_assignment

import cmc
import mot
from framerate_study import MAX_AGE, MIN_HITS, oracle_dets, stride
from run_benchmark import ROOT, load_dets
from sort import Tracker, iou_matrix, x_to_box

OUT = os.path.join(ROOT, "results", "latency")
RATES = [30, 10, 3]
LATENCIES = [0.0, 0.1, 0.2, 0.5]                 # seconds
PREDICTORS = ["hold last", "Kalman", "Kalman + ego"]
BINS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.45, 0.65, 1.0]   # staleness bins (s) for the Mondrian split
MOVING = {"MOT17-05", "MOT17-10", "MOT17-11", "MOT17-13"}
PERSON_M = 1.7                                    # nominal body height, only to express margins in metres


# --------------------------------------------------------------------------------------------- geometry
def cumulative_cmc(seq, frames):
    """3x3 maps M[f] from the first val frame's image coordinates to frame f's, from stride-1 CMC."""
    w = cmc.load(seq)
    M, cur = {}, np.eye(3)
    for i, f in enumerate(frames):
        if i:
            A = w.get((f, 1))
            if A is not None:
                cur = np.vstack([A, [0, 0, 1]]) @ cur
        M[f] = cur.copy()
    return M


def warp_box(b, A):
    """Apply a 2x3 similarity to an xyxy box (corners; exact for scale + translation, tiny rotations)."""
    p = np.array([[b[0], b[1]], [b[2], b[3]]]) @ A[:, :2].T + A[:, 2]
    return np.r_[p.min(0), p.max(0)]


def margin_score(pred, gt):
    """Smallest inflation (in predicted-box heights) on every side so that pred contains gt."""
    h = max(pred[3] - pred[1], 1.0)
    return max(0.0, pred[0] - gt[0], gt[2] - pred[2], pred[1] - gt[1], gt[3] - pred[3]) / h


def forecast(x, steps):
    """Constant-velocity forecast of a Kalman state [u, v, s, r, u', v', s'] by `steps` tracker steps."""
    y = x.copy()
    y[:3] += steps * x[4:7]
    y[2] = max(y[2], 1.0)
    return x_to_box(y)


# ---------------------------------------------------------------------------------------------- collect
def collect(det_name):
    dets = oracle_dets() if det_name == "oracle_gt" else load_dets(det_name)
    rows = []   # seq, rate, latency, staleness, predictor scores..., box height, query frame, phase offset
    for seq in mot.SEQS:
        info = mot.seq_info(seq)
        fps, frames = info["fps"], list(mot.half_frames(seq, "val"))
        M = cumulative_cmc(seq, frames)
        g = mot.load_gt(seq)
        g = g[(g[:, 7] == mot.PEDESTRIAN) & (g[:, 6] != 0)]
        gt = {}
        for f in frames:
            r = g[g[:, 0] == f]
            b = r[:, 2:6].copy(); b[:, 2:] += b[:, :2]
            gt[f] = (r[:, 1].astype(int), b)
        warps = cmc.load(seq)
        for hz in RATES:
            k = stride(seq, hz)
            eff = fps / k
            for off in sorted(set(range(0, k, max(1, k // 3)))):
                sub = frames[off::k]
                trk = Tracker(max_age=max(1, math.ceil(MAX_AGE / 30 * eff)), min_hits=max(1, math.ceil(MIN_HITS / 30 * eff)),
                              iou_thr=0.3, det_thr=0.5, low_thr=0.1, new_track_thr=0.6, byte=True)
                # snapshot after each processed frame: GT id -> (Kalman state, box) of the track matched to it
                snap = {}
                for i, f in enumerate(sub):
                    b, s = dets[seq].get(f, (np.zeros((0, 4)), np.zeros(0)))
                    out = trk.update(b, s, warp=warps[(f, k)] if i else None)
                    known = {}
                    gid, gb = gt[f]
                    if len(out) and len(gid):
                        iou = iou_matrix(out[:, :4], gb)
                        r_, c_ = linear_sum_assignment(-iou)
                        states = {t.id: t.x.copy() for t in trk.tracks if t.time_since_update == 0}
                        for a, c in zip(r_, c_):
                            if iou[a, c] >= 0.5:
                                known[gid[c]] = (states[int(out[a, 4])], out[a, :4].copy())
                    snap[f] = known
                proc = np.array(sub)
                for lat in LATENCIES:
                    lf = int(round(lat * fps))
                    for q in frames:
                        avail = proc[proc + lf <= q]
                        if not len(avail):
                            continue
                        fs = int(avail[-1])
                        known = snap[fs]
                        if not known:
                            continue
                        dt = (q - fs) / fps
                        A = (M[q] @ np.linalg.inv(M[fs]))[:2]
                        for p, gbox in zip(*gt[q]):
                            if p not in known:
                                continue
                            x, last = known[p]
                            kf = forecast(x, (q - fs) / k)
                            preds = (last, kf, warp_box(kf, A))
                            rows.append([mot.SEQS.index(seq), hz, lat, dt, *[margin_score(pr, gbox) for pr in preds],
                                         gbox[3] - gbox[1], q, off])
            print(det_name, seq, hz, "Hz", len(rows), flush=True)
    os.makedirs(OUT, exist_ok=True)
    np.save(os.path.join(ROOT, "cache", f"latency_scores_{det_name}.npy"), np.array(rows, np.float32))


# -------------------------------------------------------------------------------------------- conformal
def conformal_quantile(s, alpha):
    n = len(s)
    if n == 0:
        return float("nan")
    qlev = min(1.0, math.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(s, qlev, method="higher"))


def conformal(det_name="yolo11s_mot17", alphas=(0.1, 0.05)):
    """Leave-one-sequence-out split conformal: margins for sequence s are calibrated on the other six.
    Two Mondrian partitions: by staleness only, and by staleness x camera moving/static (a robot knows
    whether it is moving from its odometry)."""
    R = np.load(os.path.join(ROOT, "cache", f"latency_scores_{det_name}.npy"))
    seq_idx = R[:, 0].astype(int)
    moving = np.array([mot.SEQS[i] in MOVING for i in seq_idx])
    stale_bin = np.clip(np.digitize(R[:, 3], BINS) - 1, 0, len(BINS) - 2)
    keys = [f"{BINS[b]:g}-{BINS[b + 1]:g}" for b in range(len(BINS) - 1)]
    out = {"bins_s": BINS, "alphas": list(alphas), "n": int(len(R)), "calibration": "leave-one-sequence-out",
           "raw": {}, "test": {}}

    # 1) raw score quantiles by staleness (all sequences pooled), per predictor and camera type
    for j, pname in enumerate(PREDICTORS):
        out["raw"][pname] = {}
        for cam, m in (("static", ~moving), ("moving", moving)):
            out["raw"][pname][cam] = {}
            for b, key in enumerate(keys):
                v = R[m & (stale_bin == b), 4 + j]
                out["raw"][pname][cam][key] = {"median": float(np.median(v)) if len(v) else None,
                                               "q90": float(np.quantile(v, 0.9)) if len(v) else None, "n": int(len(v))}

    groups = {"staleness": np.zeros(len(R), int), "staleness x camera": moving.astype(int)}
    for alpha in alphas:
        out["test"][str(alpha)] = {}
        for gname, grp in groups.items():
            out["test"][str(alpha)][gname] = {}
            for j, pname in enumerate(PREDICTORS):
                covered = np.zeros(len(R), bool); margin = np.full(len(R), np.nan)
                for si in np.unique(seq_idx):
                    test_s, cal = seq_idx == si, seq_idx != si
                    for g in np.unique(grp):
                        for b in range(len(BINS) - 1):
                            t = test_s & (grp == g) & (stale_bin == b)
                            if not t.any():
                                continue
                            qhat = conformal_quantile(R[cal & (grp == g) & (stale_bin == b), 4 + j], alpha)
                            covered[t] = R[t, 4 + j] <= qhat; margin[t] = qhat
                res = {}
                for b, key in enumerate(keys):
                    t = stale_bin == b
                    res[key] = {"coverage_%": 100 * float(covered[t].mean()),
                                "coverage_static_%": 100 * float(covered[t & ~moving].mean()),
                                "coverage_moving_%": 100 * float(covered[t & moving].mean()),
                                "margin_static_h": float(np.nanmean(margin[t & ~moving])),
                                "margin_moving_h": float(np.nanmean(margin[t & moving])),
                                "mean_margin_h": float(np.nanmean(margin[t])), "n": int(t.sum())}
                res["overall"] = {"coverage_%": 100 * float(covered.mean()),
                                  "coverage_static_%": 100 * float(covered[~moving].mean()),
                                  "coverage_moving_%": 100 * float(covered[moving].mean()),
                                  "worst_sequence_coverage_%": 100 * float(min(covered[seq_idx == si].mean()
                                                                               for si in np.unique(seq_idx))),
                                  "mean_margin_h": float(np.nanmean(margin)),
                                  "mean_margin_m": PERSON_M * float(np.nanmean(margin)),
                                  "per_sequence_coverage_%": {mot.SEQS[si]: 100 * float(covered[seq_idx == si].mean())
                                                              for si in np.unique(seq_idx)}}
                cells = {}
                for hz in RATES:
                    for lat in LATENCIES:
                        for cam, mm in (("static", ~moving), ("moving", moving)):
                            m = (R[:, 1] == hz) & np.isclose(R[:, 2], lat) & mm
                            if m.any():
                                cells[f"{hz}Hz_{int(lat * 1000)}ms_{cam}"] = {
                                    "coverage_%": 100 * float(covered[m].mean()),
                                    "mean_margin_h": float(np.nanmean(margin[m])),
                                    "mean_margin_m": PERSON_M * float(np.nanmean(margin[m]))}
                res["cells"] = cells
                out["test"][str(alpha)][gname][pname] = res
                print(alpha, gname, "|", pname, {k: (round(v, 1) if isinstance(v, float) else
                                                     {a: round(b, 1) for a, b in v.items()})
                                                 for k, v in res["overall"].items()}, flush=True)
    with open(os.path.join(OUT, f"conformal_{det_name}.json"), "w") as fh:
        json.dump(out, fh, indent=2)


# ------------------------------------------------------------------------------------------------- plot
def plot(det_name="yolo11s_mot17", alpha="0.1", group="staleness"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = json.load(open(os.path.join(OUT, f"conformal_{det_name}.json")))
    keys = [f"{BINS[b]:g}-{BINS[b + 1]:g}" for b in range(len(BINS) - 1)]
    mid = [(BINS[b] + BINS[b + 1]) / 2 for b in range(len(BINS) - 1)]
    col = {"hold last": "#9aa0a6", "Kalman": "#e8a33d", "Kalman + ego": "#d1495b"}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.0), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    for pname in PREDICTORS:
        for cam, ls in (("static", ":"), ("moving", "-")):
            ax[0].plot(mid, [d["raw"][pname][cam][k]["q90"] for k in keys], marker="o", ms=3, c=col[pname], ls=ls,
                       label=f"{pname}, {cam} camera")
        t = d["test"][alpha][group][pname]
        ax[1].plot(mid, [t[k]["mean_margin_h"] for k in keys], marker="o", ms=3, c=col[pname], label=pname)
    ax[0].set_title("(a) 90th-percentile margin needed\n(pooled, by camera type)", fontsize=10)
    ax[0].set_ylabel("margin (× box height)"); ax[0].legend(fontsize=7)
    ax[1].set_title(f"(b) conformal margin schedule, {100 * (1 - float(alpha)):.0f}% target\n"
                    "(leave-one-sequence-out)", fontsize=10)
    ax[1].set_ylabel("margin (× box height)"); ax[1].legend(fontsize=8)
    sec = ax[1].secondary_yaxis("right", functions=(lambda h: h * PERSON_M, lambda m: m / PERSON_M))
    sec.set_ylabel("≈ metres (1.7 m person)")
    for a in ax[:2]:
        a.set_xlabel("staleness: latency + time since last update (s)"); a.grid(alpha=.3)
    a = ax[2]
    seqs = mot.SEQS
    w = 0.27
    for i, pname in enumerate(PREDICTORS):
        cov = d["test"][alpha][group][pname]["overall"]["per_sequence_coverage_%"]
        a.bar(np.arange(len(seqs)) + (i - 1) * w, [cov[s_] for s_ in seqs], w, color=col[pname], label=pname)
    a.axhline(100 * (1 - float(alpha)), c="k", lw=0.8, ls="--")
    a.set_xticks(range(len(seqs)))
    a.set_xticklabels([s_[-2:] + ("*" if s_ in MOVING else "") for s_ in seqs])
    a.set_xlabel("MOT17 sequence (* moving camera), held out"); a.set_ylabel("% of people inside the margin")
    a.set_title("(c) coverage on each held-out sequence", fontsize=10); a.legend(fontsize=8, loc="lower left")
    a.set_ylim(0, 102); a.grid(alpha=.3, axis="y")
    fig.tight_layout()
    p = os.path.join(OUT, "latency_margins.png")
    fig.savefig(p, dpi=130)
    print("saved", p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "conformal", "plot"])
    ap.add_argument("--dets", nargs="+", default=["yolo11s_mot17"])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for d in a.dets:
        {"collect": collect, "conformal": conformal, "plot": plot}[a.cmd](d)


if __name__ == "__main__":
    main()
