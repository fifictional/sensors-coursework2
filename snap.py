#!/usr/bin/env python3
"""snap.py - text-only camera check for aligning over a plain shell (no browser needed).
Every second: which AprilTags are seen (id, centre x,y, size px), image brightness, and the
pendulum line angle if tags 4 and 3 are both there. Saves the latest frame to runs/snap.jpg.
    python3 snap.py                  (rig exposure 4000 us, gain 8, like rig.sh)
    python3 snap.py --auto           (camera's auto exposure - if the image is too dark)
Ctrl+C to stop.
"""
import argparse
import os
import time

import cv2
import numpy as np

import apriltag_detect as ad

ap = argparse.ArgumentParser()
ap.add_argument("--auto", action="store_true", help="auto exposure instead of 4000 us / gain 8")
ap.add_argument("--exposure-us", type=int, default=4000)
ap.add_argument("--gain", type=float, default=8.0)
a = ap.parse_args()
args = argparse.Namespace(video=None, width=640, height=480,
                          exposure_us=None if a.auto else a.exposure_us, gain=a.gain)
src = ad.Source(args)
detect = ad.make_detector("36h11")
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "snap.jpg")
os.makedirs(os.path.dirname(out), exist_ok=True)
last = 0.0
try:
    while True:
        t, frame, _ = src.read()
        if time.monotonic() - last < 1.0:
            continue
        last = time.monotonic()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids = detect(gray)
        tags = {}
        if ids is not None:
            for c, i in zip(corners, ids.ravel()):
                c = c.reshape(4, 2)
                tags[int(i)] = (c.mean(axis=0), float(np.mean([np.linalg.norm(c[k] - c[(k + 1) % 4]) for k in range(4)])))
        sat = 100 * float((gray >= 250).mean())
        msg = (f"brightness mean {gray.mean():.0f}/255 (dark<40, saturated {sat:.0f}%)  tags: "
               + (", ".join(f"id{i} at ({p[0]:.0f},{p[1]:.0f}) {s:.0f}px" for i, (p, s) in sorted(tags.items()))
                  or "NONE"))
        if 4 in tags and 3 in tags:
            msg += f"  | line angle {ad.pendulum_angle(tags[4][0], tags[3][0]):+.2f} deg"
        print(msg, flush=True)
        cv2.imwrite(out, frame)
except KeyboardInterrupt:
    pass
finally:
    src.close()
