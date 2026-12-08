"""Can the margins repair themselves online? Adaptive conformal inference with delayed feedback.

The latency study (latency_study.py) calibrates margins offline, leave-one-sequence-out, and finds that a
90 % margin holds on average but covers only 32 % of people on MOT17-13 (camera on a turning bus) unless the
camera's own motion is compensated. A robot, however, gets free feedback: the next detection of the same
person shows whether the earlier forecast + margin contained them. Adaptive conformal inference (ACI,
Gibbs & Candes, NeurIPS 2021) uses exactly that feedback to steer its miss level online:

    alpha_{t+1} = alpha_t + gamma * (alpha - miss_t)          margin_t = Q_cal(1 - alpha_t | staleness bin)

and guarantees long-run coverage on *any* sequence, with no exchangeability assumption, at the price of
larger margins where the scene is hard. Here every (sequence, rate, latency, phase) stream of the latency
study is replayed in time order; the offline quantiles Q_cal come from the other six sequences (LOSO), and a
query's outcome is revealed only `latency + 1 / rate` seconds after it was made, as on a robot that has to
wait for the next detection. Ground-truth boxes stand in for that later observation.

    python src/online_study.py            # -> results/online/online_aci_*.json, online_aci.png
    python src/online_study.py export     # shipped margin schedule -> slowtrack/data/margins_yolo11s_mot17.json
"""
import json
import os
from collections import deque

import numpy as np

import mot
from latency_study import BINS, MOVING, PERSON_M, PREDICTORS
from run_benchmark import ROOT

OUT = os.path.join(ROOT, "results", "online")
GAMMAS = [0.0, 0.002, 0.005, 0.02]          # ACI step sizes (0 = offline LOSO conformal)
ETAS = [0.01, 0.03, 0.1, 0.3]                  # quantile-tracking relative step sizes
ALPHA = 0.1
WINDOW_S = 10.0


def streams(R):
    """Row ranges of each time-ordered stream: one (sequence, rate, phase, latency) replay of a val half."""
    change = (np.diff(R[:, [0, 1, 2, 9]], axis=0) != 0).any(1)
    cut = np.r_[0, np.nonzero(change)[0] + 1, len(R)]
    return list(zip(cut[:-1], cut[1:]))


class ACIQuantile:
    """Offline conformal scores per staleness bin + an online miss level alpha_t (shared over bins)."""

    def __init__(self, cal_scores, cal_bins, alpha, gamma):
        self.sorted = [np.sort(cal_scores[cal_bins == b]) for b in range(len(BINS) - 1)]
        self.alpha, self.gamma, self.a = alpha, gamma, alpha

    def margin(self, b):
        s = self.sorted[b]
        n = len(s)
        if self.a <= 0:
            return np.inf
        k = int(np.ceil((n + 1) * (1 - self.a)))
        return s[min(max(k, 1), n) - 1] if k <= n else np.inf

    def feedback(self, miss):
        self.a += self.gamma * (self.alpha - miss)


class QuantileTracker:
    """Online quantile tracking (Angelopoulos, Barber & Bates, "Conformal PID control", NeurIPS 2023), one per
    staleness bin: margin_b <- margin_b + eta * scale_b * (miss - alpha). Starts at the offline conformal
    quantile; scale_b is that quantile, so eta is a relative step. Margins stay finite, and the long-run miss
    rate in every bin converges to alpha for bounded scores, whatever the sequence."""

    def __init__(self, cal_scores, cal_bins, alpha, eta):
        self.q = []
        for b in range(len(BINS) - 1):
            s = np.sort(cal_scores[cal_bins == b]); n = len(s)
            self.q.append(s[min(int(np.ceil((n + 1) * (1 - alpha))), n) - 1])
        self.scale = list(self.q)
        self.alpha, self.eta = alpha, eta
        self.pending_bin = None

    def margin(self, b):
        return self.q[b]

    def feedback(self, miss, b):
        self.q[b] = max(0.0, self.q[b] + self.eta * self.scale[b] * (miss - self.alpha))


def run(R, j, gamma, alpha=ALPHA, method="aci"):
    seq_idx = R[:, 0].astype(int)
    sb = np.clip(np.digitize(R[:, 3], BINS) - 1, 0, len(BINS) - 2)
    covered = np.zeros(len(R), bool); margin = np.zeros(len(R))
    win_cov = {}
    for a, b in streams(R):
        si, hz, lat = seq_idx[a], R[a, 1], R[a, 2]
        fps = mot.seq_info(mot.SEQS[si])["fps"]
        cal = seq_idx != si
        aci = (ACIQuantile if method == "aci" else QuantileTracker)(R[cal, 4 + j], sb[cal], alpha, gamma)
        q = R[a:b, 8].astype(int)
        assert (np.diff(q) >= 0).all(), "stream rows must be in time order"
        qf = q - q[0]
        delay = int(round((lat + 1.0 / hz) * fps))          # frames until the outcome is observed
        pending = deque()                                     # (release frame, misses)
        for f in range(qf[-1] + 1):
            while pending and pending[0][0] <= f:
                _, ms, bs = pending.popleft()
                for m, bb in zip(ms, bs):
                    aci.feedback(m) if method == "aci" else aci.feedback(m, bb)
            rows = np.arange(a, b)[qf == f]
            if not len(rows):
                continue
            m = np.array([aci.margin(sb[r]) for r in rows])
            c = R[rows, 4 + j] <= m
            covered[rows], margin[rows] = c, m
            pending.append((f + max(delay, 1), (~c).astype(float), sb[rows]))
        # worst rolling-window coverage inside this stream
        w = max(1, int(WINDOW_S * fps))
        cov_f = np.bincount(qf, covered[a:b]) / np.maximum(np.bincount(qf), 1)
        cnt = np.bincount(qf)
        if len(cnt) >= w:
            cs = np.convolve(cov_f * cnt, np.ones(w), "valid") / np.maximum(np.convolve(cnt, np.ones(w), "valid"), 1)
            win_cov.setdefault(si, []).append(float(cs.min()))
    return covered, margin, win_cov


def summarise(R, covered, margin, win_cov):
    seq_idx = R[:, 0].astype(int)
    moving = np.array([mot.SEQS[i] in MOVING for i in seq_idx])
    fin = np.isfinite(margin)
    per = {mot.SEQS[s]: 100 * float(covered[seq_idx == s].mean()) for s in np.unique(seq_idx)}
    per_m = {mot.SEQS[s]: PERSON_M * float(np.median(margin[(seq_idx == s) & fin])) for s in np.unique(seq_idx)}
    return {"coverage_%": 100 * float(covered.mean()),
            "worst_sequence_coverage_%": min(per.values()),
            "coverage_moving_%": 100 * float(covered[moving].mean()),
            "coverage_static_%": 100 * float(covered[~moving].mean()),
            "median_margin_m": PERSON_M * float(np.median(margin[fin])),
            "mean_margin_m_capped": PERSON_M * float(np.mean(np.minimum(margin, 2.0))),
            "infinite_margin_%": 100 * float((~fin).mean()),
            "worst_10s_window_coverage_%": 100 * float(min(min(v) for v in win_cov.values())),
            "per_sequence_coverage_%": per,
            "per_sequence_infinite_%": {mot.SEQS[s]: 100 * float((~fin)[seq_idx == s].mean()) for s in np.unique(seq_idx)}, "per_sequence_median_margin_m": per_m,
            "per_sequence_worst_10s_%": {mot.SEQS[s]: 100 * min(v) for s, v in win_cov.items()}}


def main(det_name="yolo11s_mot17"):
    R = np.load(os.path.join(ROOT, "cache", f"latency_scores_{det_name}.npy"))
    assert R.shape[1] >= 10, "re-run `latency_study.py collect`: rows need the query frame and phase columns"
    os.makedirs(OUT, exist_ok=True)
    res = {"alpha": ALPHA, "gammas": GAMMAS, "etas": ETAS, "window_s": WINDOW_S, "det": det_name, "n": int(len(R)), "results": {}}
    for j, pname in enumerate(PREDICTORS):
        res["results"][pname] = {}
        runs = [("aci", g) for g in GAMMAS] + [("qt", e) for e in ETAS]
        for method, g in runs:
            s = summarise(R, *run(R, j, g, method=method))
            key = str(g) if method == "aci" else f"qt{g}"
            res["results"][pname][key] = s
            print(f"{pname:13s} {key:<8} cov {s['coverage_%']:.1f} worst seq {s['worst_sequence_coverage_%']:.1f} "
                  f"worst10s {s['worst_10s_window_coverage_%']:.1f} median {s['median_margin_m']:.2f} m "
                  f"inf {s['infinite_margin_%']:.2f}%  13: {s['per_sequence_coverage_%']['MOT17-13']:.1f} "
                  f"@ {s['per_sequence_median_margin_m']['MOT17-13']:.2f} m", flush=True)
    with open(os.path.join(OUT, f"online_aci_{det_name}.json"), "w") as f:
        json.dump(res, f, indent=1)
    plot(res, det_name)


def plot(res, det_name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"hold last": "#9aa0a6", "Kalman": "#e8a33d", "Kalman + ego": "#d1495b"}
    seqs = mot.SEQS
    show = [("0.0", "offline LOSO", ""), ("0.005", "online ACI γ=0.005", "//"), ("qt0.03", "online QT η=0.03", "..")]
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1.3, 1]})
    w = 0.09
    for i, pname in enumerate(["hold last", "Kalman + ego"]):
        for k, (key, lab, hatch) in enumerate(show):
            cov = res["results"][pname][key]["per_sequence_coverage_%"]
            ax[0].bar(np.arange(len(seqs)) + (3 * i + k - 2.5) * w, [cov[s] for s in seqs], w, color=col[pname],
                      hatch=hatch, edgecolor="white", label=f"{pname}, {lab}")
    ax[0].axhline(90, c="k", ls="--", lw=0.8)
    ax[0].set_xticks(range(len(seqs))); ax[0].set_xticklabels([s[-2:] + ("*" if s in MOVING else "") for s in seqs])
    ax[0].set_ylabel("% of people inside the margin"); ax[0].set_ylim(0, 135); ax[0].set_yticks(range(0, 101, 20))
    ax[0].set_xlabel("held-out MOT17 sequence (* moving camera)")
    ax[0].set_title("(a) coverage on each held-out scene, 90 % target", fontsize=10)
    ax[0].legend(fontsize=7, ncol=2, loc="upper center")
    for pname in ["hold last", "Kalman + ego"]:
        for keys, mk, lab in ((["0.0"] + [str(g) for g in res["gammas"][1:]], "o-", "ACI"),
                              (["0.0"] + [f"qt{e}" for e in res["etas"]], "s--", "QT")):
            xs = [res["results"][pname][k]["mean_margin_m_capped"] for k in keys]
            ys = [res["results"][pname][k]["worst_sequence_coverage_%"] for k in keys]
            ax[1].plot(xs, ys, mk, c=col[pname], label=f"{pname}, {lab}", ms=4)
    ax[1].axhline(90, c="k", ls="--", lw=0.8)
    ax[1].set_xlabel("mean margin (m; an infinite margin = 'stop' counts as 3.4 m)")
    ax[1].set_ylabel("worst held-out sequence coverage (%)")
    ax[1].set_title("(b) the price of repairing the worst scene\n(points: step size 0 → largest)", fontsize=10)
    ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "online_aci.png"), dpi=130)


def export_schedule(det_name="yolo11s_mot17"):
    """Offline conformal margin per staleness bin from all 7 val-half sequences -> slowtrack/data (shipped)."""
    from latency_study import conformal_quantile
    R = np.load(os.path.join(ROOT, "cache", f"latency_scores_{det_name}.npy"))
    sb = np.clip(np.digitize(R[:, 3], BINS) - 1, 0, len(BINS) - 2)
    out = {"bins_s": BINS, "unit": "margin in forecast-box heights",
           "meta": {"detector": "YOLO11s fine-tuned on MOT17 train halves", "data": "MOT17 val halves, 7 sequences",
                    "rates_hz": [30, 10, 3], "latencies_s": [0.0, 0.1, 0.2, 0.5], "n": int(len(R))},
           "schedules": {}}
    for j, pname in enumerate(PREDICTORS):
        out["schedules"][pname] = {str(a): [conformal_quantile(R[sb == b, 4 + j], a) for b in range(len(BINS) - 1)]
                                   for a in (0.2, 0.1, 0.05)}
    path = os.path.join(ROOT, "slowtrack", "data", f"margins_{det_name}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(path, {p: [round(v, 3) for v in out["schedules"][p]["0.1"]] for p in PREDICTORS})


if __name__ == "__main__":
    import sys
    export_schedule() if sys.argv[1:] == ["export"] else main()
