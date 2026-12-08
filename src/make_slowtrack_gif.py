"""README GIF: slowtrack on MOT17-13 (camera on a turning bus), detector at 3 Hz with 200 ms latency.

    python src/make_slowtrack_gif.py /path/to/MOT17-13 val-half frames  results/slowtrack_MOT17-13.gif
"""
import sys

import cv2
from PIL import Image

from slowtrack.cli import run


def main(src, out, weights="runs/mot17_yolo11s/weights/best.pt", n=150, every=2, width=640):
    ims = []
    for i, (vis, stale, trk) in enumerate(run(src, weights, rate=3.0, latency=0.2, fps=25.0, max_frames=n)):
        if i % every:
            continue
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 44), (0, 0, 0), -1)
        cv2.putText(vis, f"detector 3 Hz + 200 ms latency | info is {stale:.2f} s old | shaded = where people are now",
                    (10, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2, cv2.LINE_AA)
        small = cv2.resize(vis, (width, int(width * vis.shape[0] / vis.shape[1])), interpolation=cv2.INTER_AREA)
        ims.append(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)).quantize(colors=128))
    ims[0].save(out, save_all=True, append_images=ims[1:], duration=80, loop=0, optimize=True)
    s = trk.schedules["Kalman + ego"]
    print(out, len(ims), "frames; self-checked coverage", s.observed_coverage, "n", s.n_feedback.sum())


if __name__ == "__main__":
    main(*sys.argv[1:3])
