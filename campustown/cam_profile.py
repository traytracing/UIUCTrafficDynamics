"""Daily pedestrian-activity profile from campus webcam DVR fragments (YOLOv8 person detection).

For each 5-second fragment we sample 5 frames (1 per second), count people, and average.
Only counts are kept; no images or identities are stored.

  python3 cam_profile.py <frags_dir> <label> <out_json>

Output: per-fragment counts, a 5-minute profile, and the class-change surge ratio
(mean activity in [change - 5 min, change + 10 min] / mean activity in the middle of class periods).
"""
import glob
import json
import os
import sys

import cv2
import numpy as np
from ultralytics import YOLO

# Tuesday/Thursday class periods at UIUC (80 min + 10 min passing time): changes at these clock times
TR_CHANGES = ["09:20", "10:50", "12:20", "13:50", "15:20", "16:50"]


def hm(s):
    h, m = map(int, s.split(":"))
    return h * 3600 + m * 60


def main(frag_dir, label, out):
    meta = json.load(open(os.path.join(frag_dir, "meta.json")))
    files = sorted(glob.glob(os.path.join(frag_dir, "*.mp4")), key=lambda p: int(os.path.basename(p)[:-4]))
    try:
        import torch
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    except Exception:
        device = "cpu"
    model = YOLO("yolov8n.pt")
    rows = []
    for k, p in enumerate(files):
        sq = int(os.path.basename(p)[:-4])
        t_ct = meta["ct_now"] - (meta["head_sq"] - sq) * 5
        cap = cv2.VideoCapture(p)
        frames, idx = [], 0
        while len(frames) < 5:
            ok = cap.grab()
            if not ok:
                break
            if idx % 30 == 0:
                ok, fr = cap.retrieve()
                if ok:
                    frames.append(fr)
            idx += 1
        cap.release()
        if not frames:
            continue
        res = model.predict(frames, classes=[0, 2, 3, 5, 7], conf=0.25, imgsz=960, device=device, verbose=False)
        people = [int((r.boxes.cls == 0).sum()) for r in res]
        veh = [int((r.boxes.cls != 0).sum()) for r in res]
        bright = float(np.mean([f.mean() for f in frames]))
        rows.append({"t": round(t_ct, 1), "people": float(np.mean(people)), "vehicles": float(np.mean(veh)), "bright": round(bright, 1)})
        if k % 200 == 0:
            print(f"{label}: {k}/{len(files)}  {int(t_ct // 3600)}:{int(t_ct % 3600 // 60):02d}  people={np.mean(people):.1f}", flush=True)
    # 5-minute profile (skip dark frames)
    prof = {}
    for r in rows:
        if r["bright"] < 45:
            continue
        b = int(r["t"] // 300) * 300
        prof.setdefault(b, []).append(r["people"])
    profile = [{"t": b, "clock": f"{b // 3600}:{b % 3600 // 60:02d}", "people": round(float(np.mean(v)), 2), "n": len(v)}
               for b, v in sorted(prof.items())]
    # surge ratio around each class change
    def mean_in(a, b):
        v = [r["people"] for r in rows if a <= r["t"] < b and r["bright"] >= 45]
        return float(np.mean(v)) if v else None
    surges = []
    for c in TR_CHANGES:
        tc = hm(c)
        peak = mean_in(tc - 300, tc + 600)
        base = mean_in(tc - 3000, tc - 1200)   # middle of the preceding class period
        if peak is not None and base:
            surges.append({"change": c, "peak": round(peak, 2), "base": round(base, 2), "ratio": round(peak / base, 2)})
    json.dump({"label": label, "rows": rows, "profile": profile, "surges": surges}, open(out, "w"))
    print(label, "surges:", surges)


if __name__ == "__main__":
    main(*sys.argv[1:4])
