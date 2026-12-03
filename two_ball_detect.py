#!/usr/bin/env python3
"""
Two-ball detection (pendulum ball + ball lifted by the hose air jet).

Standalone; uses the same approach as ball_detect.py (HSV threshold -> mask -> round-blob pipeline),
but finds TWO balls per frame, keeps their identities stable (ball 1 / ball 2)
and can log positions with timestamps to CSV for the later speed calculation.

Two modes:
  * Different colours (recommended - identities can never swap):
        python3 two_ball_detect.py --colour1 red --colour2 blue
  * Same colour: give only --colour1; the two largest round blobs are used and
    tracked frame-to-frame by nearest position (ball 1 starts as the left one).
        python3 two_ball_detect.py --colour1 white

Other options:
    --video file.mp4     run on a recorded video instead of the Pi camera (works on a laptop)
    --csv out.csv        log  t, x1, y1, r1, x2, y2, r2  per frame (blank if a ball is missing)
    --headless           no window, just print / log
    --roi x,y,w,h        only search inside this rectangle (press r in the window to pick one)
    --min-radius / --max-radius / --min-circularity   reject blobs of the wrong size/shape

In the preview window:
    left click   -> re-tune ball 1's colour to the clicked pixel
    right click  -> re-tune ball 2's colour (switches to two-colour mode)
    r            -> drag a box around the area the balls move in (ENTER to confirm, c to cancel)
    m            -> toggle mask view
    s            -> save snapshot
    q            -> quit
"""
import argparse
import csv
import time

import cv2
import numpy as np

# HSV ranges in OpenCV units: H 0-179, S 0-255, V 0-255.
# Red wraps around hue 0, so it needs two ranges.
PRESETS = {
    "red":    [((0, 120, 70), (10, 255, 255)), ((170, 120, 70), (179, 255, 255))],
    "orange": [((10, 120, 100), (25, 255, 255))],
    "yellow": [((22, 100, 100), (35, 255, 255))],
    "green":  [((40, 70, 50), (85, 255, 255))],
    "blue":   [((95, 120, 50), (130, 255, 255))],
    "pink":   [((140, 80, 80), (170, 255, 255))],
    # White = any hue, low saturation, high brightness
    "white":  [((0, 0, 180), (179, 50, 255))],
    # Black = any hue, any saturation, low brightness
    "black":  [((0, 0, 0), (179, 255, 60))],
}



def build_mask(hsv, ranges):
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in ranges:
        mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)   # remove speckles
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)  # fill holes
    return mask


def ranges_from_pixel(hsv, x, y, h_tol=10, s_tol=60, v_tol=60):
    """Sample a small patch around (x, y) and build an HSV range around it."""
    patch = hsv[max(y - 3, 0):y + 4, max(x - 3, 0):x + 4].reshape(-1, 3)
    h, s, v = np.median(patch, axis=0).astype(int)
    if v < 70:  # black / dark object: hue and saturation are noise, match on low brightness
        return [((0, 0, 0), (179, 255, min(v + v_tol // 2, 255)))]
    if s < 50:  # white / grey object: hue is meaningless, match on low saturation + brightness
        return [((0, 0, max(v - v_tol, 0)), (179, min(s + 40, 255), 255))]
    s_lo, s_hi = max(s - s_tol, 50), 255
    v_lo, v_hi = max(v - v_tol, 40), 255
    lo_h, hi_h = h - h_tol, h + h_tol
    if lo_h < 0:      # wrap around (reds)
        return [((0, s_lo, v_lo), (hi_h, s_hi, v_hi)), ((180 + lo_h, s_lo, v_lo), (179, s_hi, v_hi))]
    if hi_h > 179:
        return [((lo_h, s_lo, v_lo), (179, s_hi, v_hi)), ((0, s_lo, v_lo), (hi_h - 180, s_hi, v_hi))]
    return [((lo_h, s_lo, v_lo), (hi_h, s_hi, v_hi))]

COLOURS_BGR = [(0, 255, 0), (255, 0, 255)]  # drawing colour for ball 1, ball 2


def find_balls(mask, n, min_r, max_r, min_circ):
    """Return up to n round blobs as (x, y, r, circularity), largest first."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for c in sorted(contours, key=cv2.contourArea, reverse=True):
        (x, y), r = cv2.minEnclosingCircle(c)
        if r > max_r:
            continue  # too big (background, person, ...)
        if r < min_r:
            break  # sorted by area, the rest are smaller
        circularity = cv2.contourArea(c) / (np.pi * r * r)
        if circularity >= min_circ:
            found.append((float(x), float(y), float(r), circularity))
            if len(found) == n:
                break
    return found


def assign_identities(candidates, prev):
    """Same-colour mode: decide which candidate is ball 1 and which is ball 2.

    Uses the previous positions (nearest match) when available, otherwise
    left-most = ball 1. Returns [ball1_or_None, ball2_or_None].
    """
    if not candidates:
        return [None, None]

    if prev[0] is None and prev[1] is None:
        ordered = sorted(candidates, key=lambda b: b[0])
        return ordered + [None] * (2 - len(ordered))

    def d(a, b):
        return np.hypot(a[0] - b[0], a[1] - b[1]) if a is not None and b is not None else np.inf

    if len(candidates) == 2:
        a, b = candidates
        keep = d(a, prev[0]) + d(b, prev[1])
        swap = d(b, prev[0]) + d(a, prev[1])
        if np.isinf(keep) and np.isinf(swap):  # only one previous known
            known = 0 if prev[0] is not None else 1
            first = a if d(a, prev[known]) <= d(b, prev[known]) else b
            other = b if first is a else a
            return [first, other] if known == 0 else [other, first]
        return [a, b] if keep <= swap else [b, a]

    # one candidate: give it to whichever previous ball it's closest to
    c = candidates[0]
    return [c, None] if d(c, prev[0]) <= d(c, prev[1]) else [None, c]


class Source:
    """Pi camera or a video file, yielding (timestamp_s, BGR frame)."""

    def __init__(self, args):
        self.cap = self.cam = None
        if args.video:
            self.cap = cv2.VideoCapture(args.video)
            if not self.cap.isOpened():
                raise SystemExit(f"can't open {args.video}")
            self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
            self.i = 0
        else:
            from picamera2 import Picamera2
            self.cam = Picamera2()
            # "RGB888" in picamera2 is BGR byte order -> directly usable by OpenCV
            self.cam.configure(self.cam.create_preview_configuration(
                main={"size": (args.width, args.height), "format": "RGB888"}))
            self.cam.start()
            time.sleep(1)  # let auto-exposure / white balance settle
            self.t0 = None

    def read(self):
        if self.cap is not None:
            ok, frame = self.cap.read()
            if not ok:
                return None, None
            t = self.i / self.fps  # video time, not wall-clock
            self.i += 1
            return t, frame
        req = self.cam.capture_request()
        frame = req.make_array("main")
        ts_ns = req.get_metadata().get("SensorTimestamp")  # time the frame was exposed
        req.release()
        t = ts_ns / 1e9 if ts_ns else time.monotonic()
        if self.t0 is None:
            self.t0 = t
        return t - self.t0, frame

    def close(self):
        if self.cam is not None:
            self.cam.stop()
        if self.cap is not None:
            self.cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--colour1", default="red", choices=PRESETS.keys())
    ap.add_argument("--colour2", default=None, choices=PRESETS.keys(),
                    help="colour of ball 2; omit if both balls are the same colour")
    ap.add_argument("--video", help="process a video file instead of the camera")
    ap.add_argument("--csv", help="write per-frame positions to this CSV file")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--headless", action="store_true", help="no preview window")
    ap.add_argument("--roi", help="search region x,y,w,h in pixels (press r in the window to pick)")
    ap.add_argument("--min-radius", type=float, default=10, help="ignore blobs smaller than this (px)")
    ap.add_argument("--max-radius", type=float, default=200, help="ignore blobs bigger than this (px)")
    ap.add_argument("--min-circularity", type=float, default=0.75,
                    help="0-1, how round a blob must be (1 = perfect circle)")
    args = ap.parse_args()

    # ranges[1] is None in same-colour mode
    state = {"ranges": [PRESETS[args.colour1], PRESETS[args.colour2] if args.colour2 else None],
             "hsv": None,
             "roi": tuple(int(v) for v in args.roi.split(",")) if args.roi else None}
    blob = dict(min_r=args.min_radius, max_r=args.max_radius, min_circ=args.min_circularity)

    src = Source(args)
    log = None
    if args.csv:
        log_f = open(args.csv, "w", newline="")
        log = csv.writer(log_f)
        log.writerow(["t", "x1", "y1", "r1", "x2", "y2", "r2"])

    if not args.headless:
        win = "two ball detect"
        cv2.namedWindow(win)

        def on_click(event, x, y, *_):
            if state["hsv"] is None:
                return
            if event == cv2.EVENT_LBUTTONDOWN:
                state["ranges"][0] = ranges_from_pixel(state["hsv"], x, y)
                print("Ball 1 HSV ranges:", state["ranges"][0])
            elif event == cv2.EVENT_RBUTTONDOWN:
                state["ranges"][1] = ranges_from_pixel(state["hsv"], x, y)
                print("Ball 2 HSV ranges:", state["ranges"][1])

        cv2.setMouseCallback(win, on_click)

    prev = [None, None]
    show_mask = False
    t_prev_wall = time.time()
    try:
        while True:
            t, frame = src.read()
            if frame is None:
                break
            blurred = cv2.GaussianBlur(frame, (7, 7), 0)
            hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
            state["hsv"] = hsv

            roi_mask = None
            if state["roi"]:
                x, y, w, h = state["roi"]
                roi_mask = np.zeros(hsv.shape[:2], np.uint8)
                roi_mask[y:y + h, x:x + w] = 255

            r1, r2 = state["ranges"]
            mask1 = build_mask(hsv, r1)
            if roi_mask is not None:
                mask1 &= roi_mask
            if r2 is None:  # same colour: two blobs from one mask
                mask = mask1
                balls = assign_identities(find_balls(mask1, 2, **blob), prev)
            else:           # different colours: one blob per mask
                mask2 = build_mask(hsv, r2)
                if roi_mask is not None:
                    mask2 &= roi_mask
                mask = mask1 | mask2
                balls = [(find_balls(mask1, 1, **blob) or [None])[0],
                         (find_balls(mask2, 1, **blob) or [None])[0]]
            # remember last known position (keeps identity through a missed frame)
            prev = [b if b is not None else p for b, p in zip(balls, prev)]

            now = time.time()
            fps = 1.0 / max(now - t_prev_wall, 1e-6)
            t_prev_wall = now

            parts = []
            for i, b in enumerate(balls):
                parts.append(f"B{i+1}=({b[0]:.0f},{b[1]:.0f}) r={b[2]:.0f}" if b else f"B{i+1}=--")
            msg = f"t={t:.3f}s  " + "  ".join(parts) + f"  fps={fps:.1f}"

            if log:
                row = [f"{t:.4f}"]
                for b in balls:
                    row += [f"{b[0]:.1f}", f"{b[1]:.1f}", f"{b[2]:.1f}"] if b else ["", "", ""]
                log.writerow(row)

            if args.headless:
                print(msg)
                continue

            view = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) if show_mask else frame.copy()
            for i, b in enumerate(balls):
                if b is None:
                    continue
                c = (int(b[0]), int(b[1]))
                cv2.circle(view, c, int(b[2]), COLOURS_BGR[i], 2)
                cv2.circle(view, c, 3, (0, 0, 255), -1)
                cv2.putText(view, str(i + 1), (c[0] + int(b[2]) + 5, c[1]),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, COLOURS_BGR[i], 2)
            if balls[0] is not None and balls[1] is not None:
                cv2.line(view, (int(balls[0][0]), int(balls[0][1])),
                         (int(balls[1][0]), int(balls[1][1])), (255, 255, 0), 1)
            if state["roi"]:
                x, y, w, h = state["roi"]
                cv2.rectangle(view, (x, y), (x + w, y + h), (255, 255, 255), 1)
            cv2.putText(view, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow(win, view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                x, y, w, h = cv2.selectROI(win, frame, showCrosshair=False)
                if w and h:
                    state["roi"] = (x, y, w, h)
                    print(f"ROI set - reuse it next time with:  --roi {x},{y},{w},{h}")
                prev = [None, None]
            if key == ord("m"):
                show_mask = not show_mask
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
