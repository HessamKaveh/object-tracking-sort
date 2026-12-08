"""`slowtrack demo`: simulate a slow, delayed perception loop on any video and draw where people are *now*.

The detector runs on every k-th frame (rate) and its result is delivered `latency` seconds later; at every
camera frame the tracker forecasts all people to the current time and draws their safety region.
Left/top label shows the staleness. The "hold last" box (what a naive pipeline would publish) is drawn thin.
"""
import argparse
import colorsys

import cv2
import numpy as np

from .tracker import SlowTracker


def color(tid):
    r, g, b = colorsys.hsv_to_rgb((tid * 0.61803) % 1.0, 0.85, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def frames(src):
    import glob
    import os
    if os.path.isdir(src):
        for f in sorted(glob.glob(os.path.join(src, "*.jpg")) + glob.glob(os.path.join(src, "*.png"))):
            yield cv2.imread(f)
        return
    cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        yield fr


def run(source, weights="yolo11s.pt", rate=3.0, latency=0.2, fps=30.0, max_frames=10**9, imgsz=1088,
        person_class=0, draw_hold=True):
    """Yields (annotated frame, staleness, tracker) for every camera frame."""
    from ultralytics import YOLO
    model = YOLO(weights)
    k = max(1, round(fps / rate))
    lag = int(round(latency * fps))
    trk = SlowTracker(rate_hz=fps / k)
    inbox = []                                  # (deliver frame index, capture time, image, boxes, scores)
    hold = {}
    for i, frame in enumerate(frames(source)):
        if i >= max_frames:
            break
        t = i / fps
        if i % k == 0:
            r = model.predict(frame, imgsz=imgsz, conf=0.05, classes=[person_class], verbose=False)[0]
            inbox.append((i + lag, t, frame.copy(), r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()))
        while inbox and inbox[0][0] <= i:
            _, tc, img, b, s = inbox.pop(0)
            hold = {tr.id: tr.box for tr in trk.update(img, b, s, t=tc)}
        vis = frame.copy()
        now = trk.where_now(t, frame=frame)
        for p in now:
            c = color(p.id)
            if np.isfinite(p.margin_px):
                x1, y1, x2, y2 = p.region.astype(int)
                ov = vis.copy(); cv2.rectangle(ov, (x1, y1), (x2, y2), c, -1)
                vis = cv2.addWeighted(ov, 0.18, vis, 0.82, 0)
                cv2.rectangle(vis, (x1, y1), (x2, y2), c, 2)
            if draw_hold and p.id in hold:
                hx1, hy1, hx2, hy2 = hold[p.id].astype(int)
                cv2.rectangle(vis, (hx1, hy1), (hx2, hy2), (200, 200, 200), 1)
        stale = now[0].staleness if now else float("nan")
        yield vis, stale, trk


def main(argv=None):
    ap = argparse.ArgumentParser(prog="slowtrack")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="simulate a slow, delayed detector on a video and draw safety regions")
    d.add_argument("--source", required=True, help="video file, image folder or webcam index")
    d.add_argument("--weights", default="yolo11s.pt")
    d.add_argument("--rate", type=float, default=3.0, help="detector rate (Hz)")
    d.add_argument("--latency", type=float, default=0.2, help="detector latency (s)")
    d.add_argument("--fps", type=float, default=30.0, help="camera frame rate")
    d.add_argument("--out", default="slowtrack_demo.mp4")
    d.add_argument("--max-frames", type=int, default=10**9)
    a = ap.parse_args(argv)
    writer = None
    trk = None
    for vis, stale, trk in run(a.source, a.weights, a.rate, a.latency, a.fps, a.max_frames):
        cv2.putText(vis, f"detector {a.rate:g} Hz, latency {a.latency * 1000:.0f} ms, staleness {stale:.2f} s",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        if writer is None:
            writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, vis.shape[1::-1])
        writer.write(vis)
    if writer is not None:
        writer.release()
        s = trk.schedules["Kalman + ego"]
        print(f"wrote {a.out}; self-checked coverage of the margins: {s.observed_coverage:.1%} "
              f"over {s.n_feedback.sum()} forecasts")


if __name__ == "__main__":
    main()
