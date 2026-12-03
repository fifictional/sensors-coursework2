#!/usr/bin/env python3
"""
Test detection of the two pendulum AprilTags + a yellow ball, in one window.

Reports per frame:
  * the two tags' centres and IDs (top = pivot, bottom = bob)
  * the pendulum angle from the top->bottom line (or one tag's rotation as a fallback)
  * the yellow ball's centre and radius

No CSV, no speed/distance calculations - just detection, so you can check the rig.

Usage:
    python3 tag_ball_detect.py                          # Pi camera, live preview
    python3 tag_ball_detect.py --top-id 0 --bottom-id 1 # fix which tag is which
    python3 tag_ball_detect.py --video clip.mp4         # recorded video (works on a laptop)
    python3 tag_ball_detect.py --headless               # no window, just print
    python3 tag_ball_detect.py --stream 8000            # view the annotated feed in a browser

Keys:  z -> zero the angle (pendulum at rest),  q -> quit
"""
import argparse
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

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
    ap.add_argument("--family", default="36h11", choices=ad.FAMILIES.keys())
    ap.add_argument("--top-id", type=int, help="ID of the tag at the pivot")
    ap.add_argument("--bottom-id", type=int, help="ID of the tag at the bottom of the pendulum")
    ap.add_argument("--video", help="process a video file instead of the camera")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--headless", action="store_true", help="no preview window")
    ap.add_argument("--stream", type=int, help="serve the annotated feed as MJPEG on this port (open in a browser)")
    ap.add_argument("--exposure-us", type=int, help="fixed exposure time in microseconds")
    ap.add_argument("--gain", type=float, default=4.0, help="analogue gain with --exposure-us")
    ap.add_argument("--zero-angle", type=float, default=0.0, help="line angle (deg) at rest")
    ap.add_argument("--min-radius", type=float, default=8, help="ignore yellow blobs smaller than this (px)")
    ap.add_argument("--min-circularity", type=float, default=0.6, help="how round the ball must be (0-1)")
    args = ap.parse_args()

    detect = ad.make_detector(args.family)
    src = ad.Source(args)

    zero_line = args.zero_angle
    zero_rot = {}                       # tag id -> rotation at rest (single-tag fallback)

    stream = {"jpg": None, "lock": threading.Lock()}
    server = None
    if args.stream:
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path not in ("/", "/stream"):
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                try:
                    while True:
                        with stream["lock"]:
                            jpg = stream["jpg"]
                        if jpg is None:
                            time.sleep(0.05)
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n")
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, *a):
                pass

        server = ThreadingHTTPServer(("0.0.0.0", args.stream), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        ip = socket.gethostbyname(socket.gethostname())
        print(f"video stream: http://{ip}:{args.stream}/   (or http://raspberrypi.local:{args.stream}/)")

    t_prev_wall = time.time()
    try:
        while True:
            t, frame, _epoch = src.read()
            if frame is None:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners, ids = detect(gray)

            tags = {}
            if ids is not None:
                for c, i in zip(corners, ids.ravel()):
                    c = c.reshape(4, 2)
                    centre, rot = ad.tag_info(c)
                    tags[int(i)] = {"id": int(i), "c": c, "centre": centre, "rot": rot}

            if args.top_id is not None or args.bottom_id is not None:
                top = tags.get(args.top_id)
                bot = tags.get(args.bottom_id)
            else:
                by_y = sorted(tags.values(), key=lambda g: g["centre"][1])
                top = by_y[0] if len(by_y) >= 2 else None
                bot = by_y[-1] if len(by_y) >= 2 else (by_y[0] if by_y else None)

            raw_line = ad.pendulum_angle(top["centre"], bot["centre"]) if top and bot else None
            if raw_line is not None:
                angle, src_name = raw_line - zero_line, "line"
            else:
                g = bot or top
                if g is not None:
                    angle, src_name = g["rot"] - zero_rot.get(g["id"], 0.0), f"tag{g['id']}"
                else:
                    angle, src_name = None, ""

            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            ball = find_ball(yellow_mask(hsv), args.min_radius, args.min_circularity)

            now = time.time()
            fps = 1.0 / max(now - t_prev_wall, 1e-6)
            t_prev_wall = now

            def tdesc(name, g):
                if g is None:
                    return f"{name}=--"
                return f"{name}#{g['id']}=({g['centre'][0]:.0f},{g['centre'][1]:.0f}) rot={g['rot']:+.1f}"

            ang_s = f"angle={angle:+.2f}deg({src_name})" if angle is not None else "angle=--"
            b_s = f"ball=({ball[0]},{ball[1]}) r={ball[2]}" if ball else "ball=--"
            msg = f"t={t:.3f}s {ang_s}  {tdesc('top', top)}  {tdesc('bot', bot)}  {b_s}  fps={fps:.1f}"

            if args.headless:
                print(msg)
                if not args.stream:
                    continue

            view = frame.copy()
            for g in tags.values():
                c = g["c"].astype(int)
                cv2.polylines(view, [c], True, (0, 255, 0), 2)
                cx, cy = g["centre"].astype(int)
                cv2.circle(view, (cx, cy), 4, (0, 0, 255), -1)
                cv2.putText(view, f"id{g['id']}", (cx + 10, cy - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            if top and bot:
                cv2.line(view, tuple(top["centre"].astype(int)), tuple(bot["centre"].astype(int)),
                         (255, 255, 0), 2)
            if ball:
                cv2.circle(view, (ball[0], ball[1]), ball[2], (0, 200, 255), 2)
                cv2.circle(view, (ball[0], ball[1]), 3, (0, 0, 255), -1)
                cv2.putText(view, "ball", (ball[0] + ball[2] + 5, ball[1]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
            cv2.putText(view, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

            if args.stream:
                out = view
                if view.shape[1] > 640:
                    out = cv2.resize(view, (640, int(view.shape[0] * 640 / view.shape[1])))
                ok, jpg = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 70])
                if ok:
                    with stream["lock"]:
                        stream["jpg"] = jpg.tobytes()
                if args.headless:
                    continue

            cv2.imshow("tags + ball", view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("z"):
                if raw_line is not None:
                    zero_line = raw_line
                    print(f"zeroed - reuse next time with:  --zero-angle {raw_line:.3f}")
                zero_rot = {g["id"]: g["rot"] for g in tags.values()}
    except KeyboardInterrupt:
        pass
    finally:
        if server is not None:
            server.shutdown()
        src.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
