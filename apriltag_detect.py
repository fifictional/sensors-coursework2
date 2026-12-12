#!/usr/bin/env python3
"""
AprilTag detection for the pendulum: one tag at the top (pivot), one at the bottom (bob).

For every frame it reports:
  * each tag's centre (px) and in-plane rotation (deg) - both tags rotate with the pendulum
  * the pendulum angle from the line top-tag -> bottom-tag (0 deg = hanging straight down,
    positive = bob swung to the right in the image)
  * optionally, each tag's distance from the camera (needs calibration.npz + --tag-size-mm)

Usage:
    python3 apriltag_detect.py                          # live preview, tag family 36h11
    python3 apriltag_detect.py --top-id 0 --bottom-id 1 # fix which tag is which
    python3 apriltag_detect.py --csv swing.csv          # log  t, angle, per-tag data
    python3 apriltag_detect.py --exposure-us 2000       # short exposure = less motion blur
    python3 apriltag_detect.py --video clip.mp4         # recorded video (works on a laptop)
    python3 apriltag_detect.py --calib calibration.npz --tag-size-mm 40   # add distance

Without --top-id/--bottom-id the higher tag in the image is "top".

Tags: print tag36h11 IDs 0 and 1 (e.g. from github.com/AprilRobotics/apriltag-imgs),
keep the white border around the black square, glue flat. --tag-size-mm is the
black square's edge length.

Pendulum angle:
  * both tags visible -> angle of the top->bottom line (most accurate)
  * only one visible  -> that tag's own rotation (both tags turn with the pendulum)
  Press z while the pendulum hangs still to zero out camera/tag tilt; the line offset is
  printed so you can pass it next time with --zero-angle.

Wind speed: the angle is averaged over --avg-s seconds (the pendulum oscillates around its
steady angle) and converted with wind_model.py. K_CALIBRATED in wind_model.py is used unless --k K is given.

In the preview window:  z -> zero (pendulum at rest),  s -> snapshot,  q -> quit

Install on the Pi:  sudo apt install -y python3-picamera2 python3-opencv
"""
import argparse
import collections
import csv
import math
import threading
import time

import cv2
import numpy as np

import wind_model

FAMILIES = {
    "36h11": cv2.aruco.DICT_APRILTAG_36h11,
    "36h10": cv2.aruco.DICT_APRILTAG_36h10,
    "25h9":  cv2.aruco.DICT_APRILTAG_25h9,
    "16h5":  cv2.aruco.DICT_APRILTAG_16h5,
}


def make_detector(family):
    """Return detect(gray) -> (corners, ids), for both old (<4.7) and new OpenCV aruco APIs."""
    dictionary = cv2.aruco.getPredefinedDictionary(FAMILIES[family])
    if hasattr(cv2.aruco, "ArucoDetector"):  # OpenCV >= 4.7
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        det = cv2.aruco.ArucoDetector(dictionary, params)
        return lambda gray: det.detectMarkers(gray)[:2]
    params = cv2.aruco.DetectorParameters_create()  # OpenCV 4.6 (Raspberry Pi OS Bookworm)
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return lambda gray: cv2.aruco.detectMarkers(gray, dictionary, parameters=params)[:2]


def tag_info(c):
    """c: 4x2 corners (TL, TR, BR, BL in the tag's own frame). Returns centre and rotation."""
    centre = c.mean(axis=0)
    dx, dy = c[1] - c[0]                       # tag's top edge, left -> right
    # 0 = upright, + = anticlockwise on screen (same sign as pendulum_angle: bob swinging right)
    rotation = math.degrees(math.atan2(-dy, dx))
    return centre, rotation


def tag_aspect(c):
    """Horizontal / vertical image scale of a square tag = cos(yaw) / cos(pitch) of the camera
    relative to the tag's plane (1 = square-on). Independent of how the tag is rotated in the image:
    with edge vectors e1, e2 (side s) the image map is M = [e1 e2]/s = diag(a, b) R, so
    M M^T = diag(a^2, b^2) and a/b = |(e1x, e2x)| / |(e1y, e2y)|.
    The pendulum line obeys tan(theta_image) = tan(theta) * aspect, so v_image = v * sqrt(aspect)."""
    e1 = (c[1] - c[0] + c[2] - c[3]) / 2       # tag x edge (TL->TR, BL->BR)
    e2 = (c[3] - c[0] + c[2] - c[1]) / 2       # tag y edge (TL->BL, TR->BR)
    h, v = math.hypot(e1[0], e2[0]), math.hypot(e1[1], e2[1])
    return h / v if v > 0 else float("nan")


def tag_distance_mm(c, size_mm, K, dist):
    h = size_mm / 2
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float32)
    ok, _, tvec = cv2.solvePnP(obj, c.astype(np.float32), K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    return float(np.linalg.norm(tvec)) if ok else None


def frame_epoch(sensor_timestamp_ns):
    """Wall-clock epoch (s) for a frame exposed at sensor_timestamp_ns (monotonic clock).

    time.time() and time.monotonic_ns() are read together, so their difference is the
    monotonic -> wall-clock offset. If the sensor timestamp isn't on that same clock
    (or is missing) the offset looks wrong, so fall back to time.time().
    """
    if sensor_timestamp_ns is None:
        return time.time()
    offset = (time.monotonic_ns() - sensor_timestamp_ns) / 1e9
    if not (0.0 <= offset <= 60.0):  # a frame's exposure is always in the recent past
        return time.time()
    return time.time() - offset


def pendulum_angle(top, bottom):
    """Angle of the top->bottom line from vertical, deg. 0 = straight down, + = bob to the right."""
    dx, dy = bottom - top
    return math.degrees(math.atan2(dx, dy))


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
            if args.exposure_us:
                # fixed short exposure freezes the swinging tag; raise gain to keep brightness
                self.cam.set_controls({"AeEnable": False, "ExposureTime": args.exposure_us,
                                       "AnalogueGain": args.gain})
            self.cam.start()
            time.sleep(1)  # let auto-exposure / white balance settle
            self.t0 = None

    def read(self):
        if self.cap is not None:
            ok, frame = self.cap.read()
            if not ok:
                return None, None, None
            t = self.i / self.fps
            self.i += 1
            return t, frame, None  # video: no absolute clock
        req = self.cam.capture_request()
        frame = req.make_array("main")
        ts_ns = req.get_metadata().get("SensorTimestamp")  # time the frame was exposed
        req.release()
        t = ts_ns / 1e9 if ts_ns else time.monotonic()
        if self.t0 is None:
            self.t0 = t
        return t - self.t0, frame, frame_epoch(ts_ns)

    def close(self):
        if self.cam is not None:
            self.cam.stop()
        if self.cap is not None:
            self.cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="36h11", choices=FAMILIES.keys())
    ap.add_argument("--top-id", type=int, help="ID of the tag at the pivot")
    ap.add_argument("--bottom-id", type=int, help="ID of the tag at the bottom of the pendulum")
    ap.add_argument("--video", help="process a video file instead of the camera")
    ap.add_argument("--csv", help="write per-frame data to this CSV file")
    ap.add_argument("--calib", help="calibration.npz from calibrate_camera.py (for distance)")
    ap.add_argument("--tag-size-mm", type=float, help="edge of the black square, mm")
    ap.add_argument("--exposure-us", type=int, help="fixed exposure time in microseconds")
    ap.add_argument("--gain", type=float, default=4.0, help="analogue gain with --exposure-us")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--headless", action="store_true", help="no preview window")
    ap.add_argument("--avg-s", type=float, default=3.0,
                    help="seconds of angle to average for the wind speed")
    ap.add_argument("--k", type=float, help="calibrated K for v = K*sqrt(tan(angle))")
    ap.add_argument("--serial", help="stream the wind speed (m/s) to this serial port at 200 Hz")
    ap.add_argument("--serial-uncertainty", action="store_true",
                    help="also send the uncertainty on each line (needs Wind Tunnel Logger 1.1.0+)")
    ap.add_argument("--serial-baud", type=int, default=115200)
    ap.add_argument("--zero-angle", type=float, default=0.0,
                    help="raw line angle (deg) when hanging still, as printed by pressing z")
    args = ap.parse_args()

    K = dist = None
    if args.calib:
        if not args.tag_size_mm:
            raise SystemExit("--calib needs --tag-size-mm too")
        cal = np.load(args.calib)
        K, dist = cal["camera_matrix"], cal["dist_coeffs"]

    detect = make_detector(args.family)
    src = Source(args)

    ser = None
    stop = threading.Event()
    latest = [(0.0, 0.0)]  # newest (speed_mps, uncertainty_mps), shared with the sender thread
    if args.serial:
        import serial
        ser = serial.Serial(args.serial, args.serial_baud, timeout=1)

        def sender():
            start = time.monotonic()
            n = 0
            while not stop.is_set():
                speed, unc = latest[0]
                line = f"{speed:.3f},{unc:.3f}\n" if args.serial_uncertainty else f"{speed:.3f}\n"
                try:
                    ser.write(line.encode())
                except Exception:
                    break
                n += 1
                time.sleep(max(0.0, start + n / 200.0 - time.monotonic()))

        threading.Thread(target=sender, daemon=True).start()
        fmt = "speed,uncertainty" if args.serial_uncertainty else "speed"
        print(f"streaming '{fmt}' (m/s) to {args.serial} @ {args.serial_baud} baud at 200 Hz")

    log = None
    if args.csv:
        log_f = open(args.csv, "w", newline="")
        log = csv.writer(log_f)
        log.writerow(["t", "epoch", "angle_deg", "angle_src", "raw_line_deg", "angle_avg_deg", "wind_mps", "wind_unc_mps",
                      "top_id", "top_x", "top_y", "top_rot_deg", "top_dist_mm",
                      "bot_id", "bot_x", "bot_y", "bot_rot_deg", "bot_dist_mm"])

    zero = {"line": args.zero_angle, "rot": {}}  # rest-position offsets
    peak = {"min": None, "max": None}            # swing extremes since last zero
    history = collections.deque()                # (t, angle) for the rolling average
    if wind_model.active_k(args.k) is None:
        print(f"wind model: v ~ {wind_model.small_angle_k():.2f}*sqrt(tan(angle)) m/s "
              "(physical model, placeholders in wind_model.py)")
    else:
        print(f"wind: v = {wind_model.active_k(args.k):.3f}*sqrt(tan(angle)) m/s "
              f"({'--k' if args.k is not None else 'K_CALIBRATED in wind_model.py'})")
    t_prev_wall = time.time()
    try:
        while True:
            t, frame, epoch = src.read()
            if frame is None:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners, ids = detect(gray)

            tags = {}  # id -> dict
            if ids is not None:
                for c, i in zip(corners, ids.ravel()):
                    c = c.reshape(4, 2)
                    centre, rot = tag_info(c)
                    d = tag_distance_mm(c, args.tag_size_mm, K, dist) if K is not None else None
                    tags[int(i)] = {"id": int(i), "c": c, "centre": centre, "rot": rot, "dist": d}

            # decide which tag is top / bottom
            if args.top_id is not None or args.bottom_id is not None:
                top = tags.get(args.top_id)
                bot = tags.get(args.bottom_id)
            else:
                by_y = sorted(tags.values(), key=lambda g: g["centre"][1])
                top = by_y[0] if len(by_y) >= 2 else None
                bot = by_y[-1] if len(by_y) >= 2 else (by_y[0] if by_y else None)

            raw_line = pendulum_angle(top["centre"], bot["centre"]) if top and bot else None
            if raw_line is not None:
                angle, src_name = raw_line - zero["line"], "line"
            else:  # fallback: rotation of whichever tag we can see (prefer the bottom one)
                g = bot or top
                if g is not None:
                    angle, src_name = g["rot"] - zero["rot"].get(g["id"], 0.0), f"tag{g['id']}"
                else:
                    angle, src_name = None, ""
            if angle is not None:
                history.append((t, angle))
            while history and history[0][0] < t - args.avg_s:
                history.popleft()
            angle_avg = sum(a for _, a in history) / len(history) if history else None
            wind = wind_model.wind_speed(angle_avg, args.k) if angle_avg is not None else None

            # uncertainty = predicted error sd (wind_model.speed_uncertainty) from the spread of the
            # instantaneous wind over the same window
            wind_hist = [w for w in (wind_model.wind_speed(a, args.k) for _, a in history) if w is not None]
            wsd = float(np.std(wind_hist, ddof=1)) if len(wind_hist) >= 2 else 0.0
            uncertainty = wind_model.speed_uncertainty(wind, wsd) if wind is not None else 0.0
            if wind is not None:
                latest[0] = (wind, uncertainty)

            if angle is not None:
                peak["min"] = angle if peak["min"] is None else min(peak["min"], angle)
                peak["max"] = angle if peak["max"] is None else max(peak["max"], angle)

            now = time.time()
            fps = 1.0 / max(now - t_prev_wall, 1e-6)
            t_prev_wall = now

            def desc(name, g):
                if g is None:
                    return f"{name}=--"
                s = f"{name}#{g['id']}=({g['centre'][0]:.0f},{g['centre'][1]:.0f}) rot={g['rot']:+.1f}"
                return s + (f" d={g['dist']:.0f}mm" if g["dist"] else "")

            ang_s = f"angle={angle:+.2f}deg({src_name})" if angle is not None else "angle=--"
            if wind is not None:
                ang_s += f" avg={angle_avg:+.2f} wind={wind:.2f}±{uncertainty:.2f}m/s"
            msg = f"t={t:.3f}s {ang_s}  {desc('top', top)}  {desc('bot', bot)}  fps={fps:.1f}"

            if log:
                row = [f"{t:.4f}", f"{epoch:.6f}" if epoch is not None else "",
                       f"{angle:.3f}" if angle is not None else "", src_name,
                       f"{raw_line:.3f}" if raw_line is not None else "",
                       f"{angle_avg:.3f}" if angle_avg is not None else "",
                       f"{wind:.3f}" if wind is not None else "",
                       f"{uncertainty:.3f}" if wind is not None else ""]
                for g in (top, bot):
                    if g is None:
                        row += [""] * 5
                    else:
                        row += [g["id"], f"{g['centre'][0]:.2f}", f"{g['centre'][1]:.2f}",
                                f"{g['rot']:.3f}", f"{g['dist']:.1f}" if g["dist"] else ""]
                log.writerow(row)

            if args.headless:
                print(msg)
                continue

            view = frame.copy()
            for g in tags.values():
                c = g["c"].astype(int)
                cv2.polylines(view, [c], True, (0, 255, 0), 2)
                cv2.line(view, tuple(c[0]), tuple(c[1]), (0, 0, 255), 3)  # top edge -> shows rotation
                cx, cy = g["centre"].astype(int)
                cv2.circle(view, (cx, cy), 4, (0, 0, 255), -1)
                cv2.putText(view, f"id{g['id']} {g['rot']:+.0f}", (cx + 10, cy - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            if top and bot:
                p1, p2 = tuple(top["centre"].astype(int)), tuple(bot["centre"].astype(int))
                length = int(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
                # rest direction (vertical, corrected by the zero offset); cv2 angles: 90 = down
                rest_dir = 90 - zero["line"]
                rest_end = (int(p1[0] + length * math.cos(math.radians(rest_dir))),
                            int(p1[1] + length * math.sin(math.radians(rest_dir))))
                cv2.line(view, p1, rest_end, (160, 160, 160), 1)
                cv2.line(view, p1, p2, (255, 255, 0), 2)
                r = max(length // 3, 20)
                cv2.ellipse(view, p1, (r, r), 0, rest_dir, 90 - raw_line, (0, 200, 255), 3)

            # big angle readout
            big = f"{angle:+.1f} deg" if angle is not None else "-- deg"
            (tw, th), _ = cv2.getTextSize(big, cv2.FONT_HERSHEY_SIMPLEX, 2.0, 4)
            cv2.rectangle(view, (5, 45), (25 + tw, 70 + th), (0, 0, 0), -1)
            cv2.putText(view, big, (15, 55 + th), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 200, 255), 4)
            if peak["min"] is not None:
                cv2.putText(view, f"swing {peak['min']:+.1f} .. {peak['max']:+.1f} deg  [{src_name}]",
                            (15, 100 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
            # wind readout (from the averaged angle)
            if wind is not None:
                arrow = "->" if angle_avg > 0 else "<-" if angle_avg < 0 else ""
                wtxt = f"wind {wind:.1f} m/s {arrow}"
                (ww, wh), _ = cv2.getTextSize(wtxt, cv2.FONT_HERSHEY_SIMPLEX, 1.6, 4)
                y0 = 120 + th
                cv2.rectangle(view, (5, y0), (25 + ww, y0 + wh + 25), (0, 0, 0), -1)
                cv2.putText(view, wtxt, (15, y0 + wh + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.6,
                            (80, 255, 80), 4)
                cv2.putText(view, f"avg angle {angle_avg:+.2f} deg over {args.avg_s:g}s"
                            + ("" if wind_model.active_k(args.k) else "  (uncalibrated model)"),
                            (15, y0 + wh + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 255, 80), 2)
            cv2.putText(view, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            missing = [f"{n} id {i}" for n, i in (("top", args.top_id), ("bottom", args.bottom_id))
                       if i is not None and i not in tags]
            if missing and tags:
                warn = f"not seeing {', '.join(missing)} - visible ids: {sorted(tags)}"
                cv2.putText(view, warn, (10, view.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 0, 255), 2)
            cv2.imshow("apriltag detect", view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("z"):
                if raw_line is not None:
                    zero["line"] = raw_line
                    print(f"zeroed - reuse next time with:  --zero-angle {raw_line:.3f}")
                zero["rot"] = {g["id"]: g["rot"] for g in tags.values()}
                peak = {"min": None, "max": None}
                history.clear()
            if key == ord("s"):
                fn = f"snapshot_{int(now)}.jpg"
                cv2.imwrite(fn, view)
                print("saved", fn)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        src.close()
        if ser is not None:
            ser.close()
        if log:
            log_f.close()
            print("wrote", args.csv)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
