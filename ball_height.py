#!/usr/bin/env python3
"""
Measure how high the yellow ball rises in the air jet, above a base position.

The ball sits at the bottom of the hose with the fan off; when the jet lifts it,
its y (downward) decreases. Height = base_y - ball_y, in pixels (and mm if you
give --px-per-mm). No wind-speed calculation yet - just the height.

Usage:
    python3 ball_height.py                        # Pi camera, live preview
    python3 ball_height.py --base-y 400           # skip pressing b (from a previous run)
    python3 ball_height.py --px-per-mm 2.5        # also show height in mm
    python3 ball_height.py --video clip.mp4       # recorded video (laptop)
    python3 ball_height.py --csv height.csv       # log t, ball pos, height per frame

Keys:
    b -> set the ball's current y as the base (fan off, ball resting)
    r -> reset the peak-height readout
    s -> snapshot,  q -> quit
"""
import argparse
import csv
import time

import cv2
import numpy as np

import apriltag_detect as ad

# Yellow ball HSV range (same as ball_detect.py). H 0-179, S 0-255, V 0-255.
YELLOW_RANGES = [((22, 100, 100), (35, 255, 255))]


def yellow_mask(hsv):
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in YELLOW_RANGES:
        mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return mask


def find_ball(mask, min_r, min_circ):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(contours, key=cv2.contourArea, reverse=True):
        (x, y), r = cv2.minEnclosingCircle(c)
        if r < min_r:
            break
        circ = cv2.contourArea(c) / (np.pi * r * r)
        if circ >= min_circ:
            return int(x), int(y), int(r), circ
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", help="process a video file instead of the camera")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--headless", action="store_true", help="no preview window")
    ap.add_argument("--exposure-us", type=int, help="fixed exposure time in microseconds")
    ap.add_argument("--gain", type=float, default=4.0, help="analogue gain with --exposure-us")
    ap.add_argument("--base-y", type=float, help="ball's resting y in px (press b to set it live)")
    ap.add_argument("--px-per-mm", type=float, help="optional pixel scale, to report height in mm")
    ap.add_argument("--min-radius", type=float, default=8, help="ignore yellow blobs smaller than this (px)")
    ap.add_argument("--min-circularity", type=float, default=0.6, help="how round the ball must be (0-1)")
    ap.add_argument("--csv", help="log t, x, y, r, height_px, height_mm per frame")
    args = ap.parse_args()

    src = ad.Source(args)

    log = None
    if args.csv:
        log_f = open(args.csv, "w", newline="")
        log = csv.writer(log_f)
        log.writerow(["t", "x", "y", "r", "height_px", "height_mm"])

    base_y = args.base_y
    peak = None
    t_prev_wall = time.time()
    try:
        while True:
            t, frame, _epoch = src.read()
            if frame is None:
                break

            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            ball = find_ball(yellow_mask(hsv), args.min_radius, args.min_circularity)

            height_px = (base_y - ball[1]) if (ball is not None and base_y is not None) else None
            height_mm = (height_px / args.px_per_mm) if (height_px is not None and args.px_per_mm) else None
            if height_px is not None:
                peak = height_px if peak is None else max(peak, height_px)

            now = time.time()
            fps = 1.0 / max(now - t_prev_wall, 1e-6)
            t_prev_wall = now

            b_s = f"ball=({ball[0]},{ball[1]}) r={ball[2]}" if ball else "ball=--"
            if height_px is not None:
                mm = f" {height_mm:+.1f}mm" if height_mm is not None else ""
                h_s = f"height={height_px:+.1f}px{mm}"
            else:
                h_s = "height=--"
            peak_s = f" peak={peak:+.1f}px" if peak is not None else ""
            base_s = f" base={base_y:.0f}" if base_y is not None else " base=--(press b)"
            msg = f"t={t:.3f}s {b_s}  {h_s}{peak_s}{base_s}  fps={fps:.1f}"

            if log and ball is not None:
                log.writerow([f"{t:.4f}", ball[0], ball[1], ball[2],
                              f"{height_px:.1f}" if height_px is not None else "",
                              f"{height_mm:.1f}" if height_mm is not None else ""])

            if args.headless:
                print(msg)
                continue

            view = frame.copy()
            if ball is not None:
                cv2.circle(view, (ball[0], ball[1]), ball[2], (0, 200, 255), 2)
                cv2.circle(view, (ball[0], ball[1]), 3, (0, 0, 255), -1)
            if base_y is not None:
                cv2.line(view, (0, int(base_y)), (view.shape[1], int(base_y)), (0, 255, 0), 1)
                cv2.putText(view, "base", (5, int(base_y) - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            if ball is not None and base_y is not None:
                cv2.line(view, (ball[0], int(base_y)), (ball[0], ball[1]), (255, 255, 0), 2)
            cv2.putText(view, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.imshow("ball height", view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("b") and ball is not None:
                base_y = ball[1]
                peak = None
                print(f"base set to y={base_y:.1f} - reuse next time with:  --base-y {base_y:.1f}")
            if key == ord("r"):
                peak = height_px
                print("peak reset")
            if key == ord("s"):
                fn = f"snapshot_{int(now)}.jpg"
                cv2.imwrite(fn, view)
                print("saved", fn)
    except KeyboardInterrupt:
        pass
    finally:
        src.close()
        if log:
            log_f.close()
            print("wrote", args.csv)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
