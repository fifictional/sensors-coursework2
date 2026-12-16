#!/usr/bin/env python3
"""
collect_data.py - run the WHOLE rig at once and record the raw data for calibration.

One camera sees both sensors:
  * the pendulum: two AprilTags (top = pivot, bottom = bob) -> pendulum angle
  * the ball in the tube (fed by the hose): coloured ball (--ball-colour, default green) -> height above its rest position

Every camera frame is written to a CSV with the RAW measurements (angle, tag positions,
ball position/height) and the Pi's wall-clock time ('epoch'), so whoever calibrates can fit
the angle and the ball height against the tunnel's ground truth later, offline. Nothing here
depends on the calibration: it records what the sensors see.

At the same time it streams 'speed,uncertainty' to the Wind Tunnel Logger (1.1.0+) at
200 Hz / 115200 baud on the Pi's GPIO serial port, exactly as the demo requires. The speed
is the pendulum's (K_CALIBRATED in wind_model.py, or --k), so you can check live that the rig
reacts, and the logger's <run>_student.csv records the same numbers on the laptop's clock,
which lets the calibrator line up the Pi's clock with the laptop's.

Usage (on the Pi, over SSH, fan OFF when it starts):
    python3 collect_data.py --top-id 0 --bottom-id 1 --serial /dev/ttyAMA0 --headless --stream 8000 --name cal1

    --name cal1        files: runs/cal1_<date>_<time>.csv  and  ..._meta.json
    --stream 8000      watch the annotated camera view at http://<pi>:8000/ (to aim the camera)
    --video clip.mp4   process a recorded video instead (laptop test; no epoch, no camera lock)
    --record           ALSO save every raw camera frame (unannotated) to runs/<name>_<date>_<time>.avi
                       (MJPG, --record-quality 95). The CSV's 'frame' column is the frame's index in that
                       video (blank if the frame was dropped because the SD card fell behind), so each
                       frame keeps its exact 't'/'epoch'. ~60 fps x ~60-90 kB = ~4-6 MB/s: ~1 GB per 3 min.

At the start it waits for  z  (window key, or z + Enter) so the camera can be adjusted first;
then the fan must be OFF: the script takes the median pendulum line angle and the
ball's resting y as the zero / base. It needs --zero-s seconds (default 3) in which BOTH pendulum
tags are seen (>= ZERO_MIN_FRAMES frames over >= 1 s) and the angle is still (sd <= --zero-max-sd); until
then it keeps zeroing and says why (tag not seen / pendulum moving). Raw values are logged too,
so this can be redone offline.

Calibration runs (recommended):
    python3 collect_data.py ... --protocol cal --stream-raw --name cal1
  --protocol cal|cal2|dyn|low  prints which fan speed to set and when (set the knob using the
                               logger's tunnel reading), and labels every row with the step.
                               It starts when you type  go  (after zeroing, vdas and Start Logging).
  --stream-raw                 sends 'angle_deg,ball_height_px' to the logger instead of a speed,
                               so the raw data is also in the logger's _student.csv on the laptop
                               (on the laptop's clock). Needs logger 1.1.0. Not for the assessment!
  Check the run right after Stop & Save:  python3 calibration/check_run.py <logger run>

While it runs, type in the terminal (then Enter):
    z            re-zero pendulum + ball base (fan OFF), over the next --zero-s seconds
    q            stop and save
    vdas 3.62    tunnel offset shown by the logger after it zeroed (fan off) -> the streamed speed is
                 shifted to this session's reference (wind_model.vdas_adjust); 'vdas none' turns it off
    any text     a note, written in the 'note' column of every row from now on
                 (e.g. type  max  /  3/4  /  off  as you change the fan)
In the preview window (if not --headless) the keys z and q work too.
"""
import argparse
import csv
import datetime
import json
import math
import os
import queue
import shutil
import socket
import statistics
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

import apriltag_detect as ad
import tag_ball_detect as tb
import wind_model

ZERO_MIN_FRAMES = 20        # pendulum frames (both tags seen) needed in the zeroing window...
ZERO_MIN_SPAN_S = 1.0       # ...spread over at least this long
STATUS_S = 5.0              # headless: status line every 5 s (leaves room to type commands)
VIEW_HZ = 20                # preview window / MJPEG redraw rate (every frame is still processed + logged)

HERE = os.path.dirname(os.path.abspath(__file__))

# Ball colour presets, HSV in OpenCV units (H 0-179, S 0-255, V 0-255), as in ball_detect.py
BALL_COLOURS = {
    "green":  [((40, 70, 50), (85, 255, 255))],
    "yellow": [((22, 100, 100), (35, 255, 255))],
    "orange": [((10, 120, 100), (25, 255, 255))],
    "red":    [((0, 120, 70), (10, 255, 255)), ((170, 120, 70), (179, 255, 255))],
    "blue":   [((95, 120, 50), (130, 255, 255))],
}

# Fan profiles for --protocol: (what to set, seconds). Labels go into the 'note' column.
PROTOCOLS = {
    "cal":  [("off", 20)] + [(f"{v} m/s", 30) for v in (2, 3, 4, 6, 8, 10, 8, 6, 4, 3, 2)] + [("off", 20)],
    "cal2": [("off", 20)] + [(f"{v} m/s", 30) for v in (6, 2, 10, 4, 8, 3)] + [("off", 20)],
    "dyn":  [("off", 10)] + [(f"{v} m/s", 10) for v in (2, 10, 4, 8, 2)] + [("off", 15)],
    "low":  [("off", 20)] + [(f"{v} m/s", 20) for v in (1.5, 2, 2.5, 3, 3.5, 4, 5)] + [("off", 20)],
}

HEADER = [
    "t", "epoch", "angle_deg", "angle_src", "raw_line_deg",
    "top_id", "top_x", "top_y", "top_rot_deg", "top_px",
    "bot_id", "bot_x", "bot_y", "bot_rot_deg", "bot_px",
    "ball_x", "ball_y", "ball_r", "ball_height_px", "ball_height_mm",
    "sent_1", "sent_2", "base_tag_x", "base_tag_y", "base_tag_px",
    "tube_top_x", "tube_top_y", "tube_top_px", "ball_pct", "note", "frame", "lag_ms",
    "speed_uncorrected", "vdas_off", "top_aspect", "bot_aspect", "rect_angle_deg", "still",
]
POSE_WARN = 0.03            # pendulum-tag aspect (w/h) more than 3 % from 1 -> camera ~14 deg off square-on


def rest_homography(pairs):
    """From (top tag corners, bottom tag centre) frames at rest: the homography mapping the image onto
    the swing plane (the top tag's median corners -> unit square), and the rest angle in that plane.
    Angles measured in the plane don't depend on the camera's yaw / pitch / roll / distance, perspective
    included, as long as the tags lie in the swing plane and the camera doesn't move after zeroing."""
    c = np.median(np.array([p[0] for p in pairs], np.float32), axis=0)
    H = cv2.getPerspectiveTransform(c, np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]))
    rest = statistics.median(rect_line(H, p[0].mean(axis=0), p[1]) for p in pairs)
    return H, rest


def rect_line(H, top_c, bot_c):
    p = cv2.perspectiveTransform(np.array([[top_c, bot_c]], np.float32), H)[0]
    return ad.pendulum_angle(p[0], p[1])


def pose_text(aspect):
    """'pose w/h 0.98 OK' / '... ~15deg off square-on'. The speed scales by sqrt(aspect)."""
    if aspect is None or not math.isfinite(aspect):
        return "pose --"
    off = math.degrees(math.acos(min(aspect, 1 / aspect)))
    bad = abs(aspect - 1) > POSE_WARN
    return f"pose w/h {aspect:.3f}" + (f" ~{off:.0f}deg OFF SQUARE-ON" if bad else " OK")


class FrameRecorder:
    """Saves raw frames in a background thread so the detection loop (and the 200 Hz stream) never
    waits on the SD card. Index i in the file = the i-th frame accepted by add(); add() returns that
    index, or None if the queue was full and the frame was dropped. MJPG .avi needs no ffmpeg; if
    OpenCV can't open it, falls back to one JPEG per frame in a folder (<base>_frames/000000.jpg)."""

    def __init__(self, base, fps, size, quality):
        self.path = base + ".avi"
        self.writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
        self.dir = None
        if self.writer.isOpened():
            self.writer.set(cv2.VIDEOWRITER_PROP_QUALITY, quality)
        else:
            self.writer = None
            self.dir = self.path = base + "_frames"
            os.makedirs(self.dir, exist_ok=True)
        self.quality = quality
        self.q = queue.Queue(maxsize=240)       # ~4 s of frames at 60 fps
        self.accepted = self.written = self.dropped = 0
        self.error = None
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    def _work(self):
        while True:
            item = self.q.get()
            if item is None:
                break
            i, frame = item
            try:
                if self.writer is not None:
                    self.writer.write(frame)
                else:
                    cv2.imwrite(os.path.join(self.dir, f"{i:06d}.jpg"), frame,
                                [cv2.IMWRITE_JPEG_QUALITY, self.quality])
                self.written += 1
            except Exception as e:              # disk full etc.: keep the run (CSV + stream) going
                self.error = str(e)

    def add(self, frame):
        if self.error:
            self.dropped += 1
            return None
        try:
            self.q.put_nowait((self.accepted, frame))
        except queue.Full:
            self.dropped += 1
            return None
        self.accepted += 1
        return self.accepted - 1

    def close(self):
        self.q.put(None)
        self.thread.join(timeout=60)
        if self.writer is not None:
            self.writer.release()


def guide(title, lines):
    """A short boxed instruction block in the terminal (printed once per stage, never repeated)."""
    print("\n" + "=" * 70 + f"\n  {title}\n" + "-" * 70)
    for ln in lines:
        print("  " + ln)
    print("=" * 70, flush=True)


COMMANDS_HELP = ("commands (type + Enter):  vdas <offset>  |  vdas none  |  z = re-zero (fan off)  |  "
                 "q = stop  |  anything else = a note")


def run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=3).stdout.strip() or None
    except Exception:
        return None


def lock_camera(cam):
    """Freeze exposure, gain and white balance at their current (settled) values, so the
    ball's colour and the image brightness are the same for the whole run."""
    md = cam.capture_metadata()
    ctrl = {"AeEnable": False, "AwbEnable": False}
    for k in ("ExposureTime", "AnalogueGain", "ColourGains"):
        if k in md:
            ctrl[k] = md[k]
    cam.set_controls(ctrl)
    time.sleep(0.3)
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in ctrl.items()}


def side_px(c):
    """Mean edge length of a tag (px) - with the known tag size this gives px per mm."""
    return float(np.mean([np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)]))


def start_mjpeg(port, shared):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    jpg = shared.get("jpg")
                    if jpg is not None:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                    time.sleep(0.1)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--name", default="run", help="file name prefix, e.g. cal1")
    ap.add_argument("--out-dir", default=os.path.join(HERE, "runs"))
    ap.add_argument("--family", default="36h11", choices=ad.FAMILIES.keys())
    ap.add_argument("--top-id", type=int, help="ID of the tag at the pivot")
    ap.add_argument("--bottom-id", type=int, help="ID of the tag on the bob")
    ap.add_argument("--tag-size-mm", type=float, default=30.0, help="black square edge, mm")
    ap.add_argument("--video", help="process a video file instead of the camera")
    ap.add_argument("--record", action="store_true",
                    help="also save every raw camera frame to <run>.avi (MJPG); CSV column 'frame' = index")
    ap.add_argument("--record-quality", type=int, default=95, help="JPEG quality of recorded frames")
    ap.add_argument("--record-fps", type=float, default=60.0,
                    help="frame rate written in the .avi header (playback only; real times are in the CSV)")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--exposure-us", type=int, help="fixed exposure time in microseconds")
    ap.add_argument("--gain", type=float, default=4.0, help="analogue gain with --exposure-us")
    ap.add_argument("--no-lock", action="store_true",
                    help="don't freeze exposure/white balance after start-up")
    ap.add_argument("--ball-colour", default="green", choices=BALL_COLOURS.keys())
    ap.add_argument("--hsv", help="custom ball range 'hlo,slo,vlo,hhi,shi,vhi' (overrides --ball-colour)")
    ap.add_argument("--min-radius", type=float, default=8, help="smallest ball radius, px")
    ap.add_argument("--min-circularity", type=float, default=0.6)
    ap.add_argument("--zero-s", type=float, default=3.0, help="fan-OFF zeroing time at start, s")
    ap.add_argument("--zero-angle", type=float, help="skip auto-zero: pendulum line angle at rest")
    ap.add_argument("--zero-max-sd", type=float, default=0.1,
                    help="zeroing waits until the rest angle's sd over --zero-s is below this, deg")
    ap.add_argument("--base-id", type=int,
                    help="ID of a fixed AprilTag next to the bottom of the tube: ball height is measured "
                         "from it (survives camera bumps, ball hidden at rest) and it sets the px->mm scale")
    ap.add_argument("--tube-top-id", type=int,
                    help="ID of a fixed AprilTag at the TOP of the tube (with --base-id): ball position is "
                         "also given as %% of the way from the base tag to this tag - independent of where "
                         "the camera is; with --stream-raw this %% is sent instead of pixels")
    ap.add_argument("--base-y", type=float, help="skip auto-zero: ball's resting y, px")
    ap.add_argument("--k", type=float, help="K for the streamed speed (default: K_CALIBRATED in wind_model.py)")
    ap.add_argument("--vdas-offset", type=float,
                    help="logger's tunnel offset this session, Pa (same as typing 'vdas <x>'): "
                         "shifts the streamed speed from cal1's offset to this one")
    ap.add_argument("--vdas-rho", type=float, default=wind_model.RHO_VDAS,
                    help="air density the logger uses (from the pressure/temperature typed in it)")
    ap.add_argument("--avg-s", type=float, default=1.0,
                    help="window for the speed spread (uncertainty), and for the speed itself if --ema-s 0")
    ap.add_argument("--ema-s", type=float, default=0.3,
                    help="streamed speed = K*sqrt(tan(EMA of the angle)), time constant in s "
                         "(0 = old --avg-s mean; 0.3 s won the blocked CV, see calibration/refit_cv.py)")
    ap.add_argument("--model", default="K", choices=("K", "lookup"),
                    help="speed model: K = v = K sqrt(tan theta) (default, tunnel-proven); "
                         "lookup = wind_model.LOOKUP_* table (calibration/build_model.py)")
    ap.add_argument("--sigma", default="cal1", choices=("cal1", "refit"),
                    help="streamed uncertainty: cal1 = original fit (default), refit = wind_model.SIGMA['refit_<model>'] "
                         "(calibration/build_model.py)")
    ap.add_argument("--still-gate", action="store_true",
                    help="output wind_model.STILL_SPEED when the pendulum doesn't flutter and hangs near "
                         "zero (still air; friction can hold it 1-2 deg off zero after the fan stops)")
    ap.add_argument("--protocol", choices=PROTOCOLS.keys(),
                    help="guided fan profile: tells you what to set and when, labels each step")
    ap.add_argument("--stream-raw", action="store_true",
                    help="send 'angle_deg,ball_height_px' to the logger instead of 'speed,uncertainty' "
                         "(calibration runs: the raw data then lands in the logger's CSVs on the laptop)")
    ap.add_argument("--serial", help="serial port to stream to the logger, e.g. /dev/ttyAMA0")
    ap.add_argument("--serial-baud", type=int, default=115200)
    ap.add_argument("--headless", action="store_true", help="no preview window (SSH)")
    ap.add_argument("--stream", type=int, help="serve the annotated view as MJPEG on this port")
    args = ap.parse_args()
    est = wind_model.SpeedEstimator(model=args.model, k=args.k, ema_s=args.ema_s, avg_s=args.avg_s,
                                    still_gate=args.still_gate, sigma=args.sigma)

    if args.hsv:
        v = [int(x) for x in args.hsv.split(",")]
        tb.YELLOW_RANGES = [(tuple(v[:3]), tuple(v[3:]))]
    else:
        tb.YELLOW_RANGES = BALL_COLOURS[args.ball_colour]
    os.makedirs(args.out_dir, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base = os.path.join(args.out_dir, f"{args.name}_{stamp}")
    csv_path, meta_path = base + ".csv", base + "_meta.json"

    detect = ad.make_detector(args.family)
    src = ad.Source(args)
    camera = None
    if src.cam is not None and not args.no_lock:
        camera = lock_camera(src.cam)

    # ---- serial stream to the Wind Tunnel Logger (speed,uncertainty @ 200 Hz)
    stop = threading.Event()
    latest = [(0.0, 0.0)]
    sent_lines = [0]
    ser = None
    if args.serial:
        import serial
        ser = serial.Serial(args.serial, args.serial_baud)
        ser.write(b"# collect_data.py started\n")

        def sender():
            # a write error (USB hiccup, cable knocked) must not end the stream: reopen and carry on
            start, n, failing = time.monotonic(), 0, False
            while not stop.is_set():
                speed, unc = latest[0]
                try:
                    if not ser.is_open:
                        ser.open()
                    ser.write(f"{speed:.3f},{unc:.3f}\n".encode())
                    if failing:
                        print("serial OK again", flush=True)
                        failing = False
                except Exception as e:
                    if not failing:
                        print(f"SERIAL WRITE FAILED ({e}) - retrying every 0.5 s; check the USB cable",
                              flush=True)
                        failing = True
                    try:
                        ser.close()
                    except Exception:
                        pass
                    time.sleep(0.5)
                    start, n = time.monotonic(), 0
                    continue
                n += 1
                sent_lines[0] += 1
                time.sleep(max(0.0, start + n / 200.0 - time.monotonic()))

        threading.Thread(target=sender, daemon=True).start()
        fmt = (f"angle_deg,{'ball_pct' if args.tube_top_id is not None else 'ball_height_px'} "
               "(RAW - calibration only)") if args.stream_raw else "speed,uncertainty"

    # ---- terminal commands (works over SSH)
    commands = []

    def read_stdin():
        for line in sys.stdin:
            commands.append(line.strip())

    threading.Thread(target=read_stdin, daemon=True).start()

    shared = {}
    server = start_mjpeg(args.stream, shared) if args.stream else None

    meta = {
        "script": "collect_data.py", "started": datetime.datetime.now().astimezone().isoformat(),
        "host": socket.gethostname(), "git": run(["git", "-C", HERE, "rev-parse", "--short", "HEAD"]),
        "ntp_synchronized": run(["timedatectl", "show", "-p", "NTPSynchronized", "--value"]),
        "args": vars(args), "camera_locked": camera, "csv": os.path.basename(csv_path),
        "wind_model_K": round(wind_model.small_angle_k(), 3),
        "K_used": wind_model.active_k(args.k),
        "vdas_correction": {"off_cal": wind_model.OFF_CAL, "rho": args.vdas_rho,
                            "set": [] if args.vdas_offset is None else [[0.0, args.vdas_offset]]},
        "uncertainty_model": {"sigma": est.sigma_key, "params(floor,gain,low_c)": wind_model.SIGMA[est.sigma_key],
                              "vdas_quant": "1 Pa"},
        "speed_model": {"model": args.model, "ema_s": args.ema_s,
                        "lookup": ([wind_model.LOOKUP_X, wind_model.LOOKUP_V, wind_model.LOOKUP_TAIL_K]
                                   if args.model == "lookup" else None),
                        "still_gate": ([wind_model.STILL_FLUTTER_DEG, wind_model.STILL_MAX_DEG,
                                        wind_model.STILL_SPEED] if args.still_gate else None)},
    }
    if meta["ntp_synchronized"] not in (None, "yes"):
        print("WARNING: the Pi's clock is not NTP-synchronised - run  sudo timedatectl set-ntp true")

    recorder = None
    if args.record:
        free_gb = shutil.disk_usage(args.out_dir).free / 1e9
        if free_gb < 2:
            print("WARNING: less than 2 GB free - delete old runs/*.avi first")
        recorder = FrameRecorder(base, args.record_fps, (args.width, args.height), args.record_quality)
        if recorder.dir:
            print("note: OpenCV's video writer is unavailable - saving JPEG files instead")
        meta["recording"] = recorder.path and os.path.basename(recorder.path)

    log_f = open(csv_path, "w", newline="")
    log = csv.writer(log_f)
    log.writerow(HEADER)

    zero_line = args.zero_angle if args.zero_angle is not None else 0.0
    base_y = args.base_y
    last_btag = last_ttag = None
    # the first zero waits for  z  (window key or z + Enter), so the camera can be adjusted first
    await_z = not (args.zero_angle is not None and args.base_y is not None)
    zeroing_until = None
    zero_buf = {"line": [], "ball": []}
    zero_rot = {}
    zero_t0 = zero_warn_t = 0.0     # when the current zeroing started / next 'still zeroing' message
    note = ""
    typed = None                    # a note typed during the current protocol step
    proto = PROTOCOLS.get(args.protocol) if args.protocol else None
    proto_t0, proto_step, proto_done = None, -1, False
    guided_zero = False             # the post-zero instructions are printed once
    # step-by-step guide in the terminal: zero -> offset -> logger -> run (the rig streams and logs
    # throughout; the guide only decides which ONE instruction is shown)
    step = "zero" if await_z else "logger"

    def set_vdas(val, t):
        nonlocal vdas_off
        val = val.strip()
        try:
            new = None if val.lower() in ("", "none", "skip") else float(val)
        except ValueError:
            return False
        vdas_off = new
        meta["vdas_correction"]["set"].append([round(t, 2), vdas_off])
        if vdas_off is None:
            print("no offset correction", flush=True)
        else:
            print(f"offset {vdas_off:g} set: fan-off now reads {wind_model.vdas_rest_speed(vdas_off, args.vdas_rho):.2f} m/s, "
                  f"2 m/s -> {wind_model.vdas_adjust(2.0, vdas_off, rho=args.vdas_rho):.2f}", flush=True)
        return True

    def show_step(name):
        if name == "offset":
            guide("STEP 2 of 4 - TUNNEL OFFSET", [
                "Read the TUNNEL OFFSET in the logger (it zeroes with the fan off).",
                "Type the number + Enter, e.g.  3.62     (or  skip  + Enter)"])
        elif name == "logger":
            guide("STEP 2 of 3 - LOGGER", [
                "In the logger: Connect COM17, then press START LOGGING.",
                "Then press Enter here."])
        elif name == "run":
            lines = ["Logging. Run your fan speeds now.",
                     "When finished: fan OFF, wait ~20 s, logger STOP & SAVE,",
                     "then press q in the window (or type q + Enter)."]
            if proto:
                total = sum(d for _, d in proto)
                lines[0] = (f"Type  go  + Enter to start protocol '{args.protocol}' "
                            f"({total // 60:.0f} min {total % 60:.0f} s), then follow its steps.")
            guide("STEP 3 of 3 - RUN", lines)
    aspect_view = None              # pendulum tags' w/h (camera pose check), smoothed for the window
    rect_H, zero_rect = None, 0.0   # homography image -> swing plane (top tag's corners at rest) + its rest angle
    vdas_off = args.vdas_offset     # logger's tunnel offset this session (None = no correction)
    speed_unc = None                # streamed speed before the offset correction
    n_frames = n_line = n_ball = 0
    t_first = t_last = None
    max_gap = 0.0
    last_print = last_flush = time.monotonic()
    last_view = 0.0                 # the window / MJPEG view is redrawn at most VIEW_HZ

    print(f"run: {os.path.basename(base)}" + ("  (+ video)" if recorder else "")
          + ("" if ser else "  - NO SERIAL (--serial not given)"))
    if await_z:
        guide("STEP 1 of 3 - ZERO", [
            "Adjust the camera until both pendulum tags are boxed in the window.",
            "Then fan OFF, pendulum hanging still, hands off:",
            "press  z  in the window (or type z + Enter) to start zeroing."])
    else:
        show_step(step)
    try:
        while True:
            t, frame, epoch = src.read()
            if frame is None:
                break
            frame_idx = recorder.add(frame) if recorder is not None else None
            n_frames += 1
            if t_last is not None:
                max_gap = max(max_gap, t - t_last)
            t_first = t if t_first is None else t_first
            t_last = t

            # -------- detect
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners, ids = detect(gray)
            tags = {}
            if ids is not None:
                for c, i in zip(corners, ids.ravel()):
                    c = c.reshape(4, 2)
                    centre, rot = ad.tag_info(c)
                    tags[int(i)] = {"id": int(i), "c": c, "centre": centre, "rot": rot, "px": side_px(c),
                                    "aspect": ad.tag_aspect(c)}
            if args.top_id is not None or args.bottom_id is not None:
                top, bot = tags.get(args.top_id), tags.get(args.bottom_id)
            else:
                by_y = sorted((g for g in tags.values() if g["id"] not in (args.base_id, args.tube_top_id)),
                              key=lambda g: g["centre"][1])
                top = by_y[0] if len(by_y) >= 2 else None
                bot = by_y[-1] if len(by_y) >= 2 else (by_y[0] if by_y else None)

            raw_line = ad.pendulum_angle(top["centre"], bot["centre"]) if top and bot else None
            ball = tb.find_ball(tb.yellow_mask(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)),
                                args.min_radius, args.min_circularity)
            n_line += raw_line is not None
            asp = [g["aspect"] for g in (top, bot) if g and math.isfinite(g["aspect"])]
            aspect = sum(asp) / len(asp) if asp else None
            if aspect is not None:      # smoothed for the display (one frame's corners are noisy)
                aspect_view = aspect if aspect_view is None else aspect_view + 0.05 * (aspect - aspect_view)
            n_ball += ball is not None

            # -------- zeroing (fan off)
            if zeroing_until is not None:
                if raw_line is not None:
                    zero_buf["line"].append((t, raw_line))
                if aspect is not None:
                    zero_buf.setdefault("aspect", []).append(aspect)
                if top and bot:
                    zero_buf.setdefault("pairs", []).append((top["c"], bot["centre"]))
                if ball is not None:
                    zero_buf["ball"].append(ball[1])
                for g in tags.values():
                    zero_buf.setdefault("rot", {}).setdefault(g["id"], []).append(g["rot"])
                # the pendulum zero uses only the last --zero-s seconds, and waits until they are good
                zero_buf["line"] = [(tz, a) for tz, a in zero_buf["line"] if tz >= t - args.zero_s]
                line_vals = [a for _, a in zero_buf["line"]]
                line_sd = float(np.std(line_vals)) if len(line_vals) >= 2 else float("nan")
                line_span = zero_buf["line"][-1][0] - zero_buf["line"][0][0] if line_vals else 0.0
                line_ok = args.zero_angle is not None or (
                    len(line_vals) >= ZERO_MIN_FRAMES and line_span >= min(ZERO_MIN_SPAN_S, args.zero_s)
                    and line_sd <= args.zero_max_sd)
                if t >= zeroing_until and not line_ok:
                    if t >= zero_warn_t:
                        zero_warn_t = t + 5.0
                        why = [f"{name} tag (id {tid}) NOT SEEN" for name, tid, g in
                               (("top", args.top_id, top), ("bottom", args.bottom_id, bot)) if g is None]
                        if not why and (len(line_vals) < ZERO_MIN_FRAMES
                                        or line_span < min(ZERO_MIN_SPAN_S, args.zero_s)):
                            why = [f"both tags seen in only {len(line_vals)} frames / {line_span:.1f} s of "
                                   f"the last {args.zero_s:g} s (need {ZERO_MIN_FRAMES} over "
                                   f"{min(ZERO_MIN_SPAN_S, args.zero_s):g} s)"]
                        if not why:
                            why = [f"pendulum MOVING: sd {line_sd:.3f} deg > {args.zero_max_sd:g}"]
                        print(f"  still zeroing ({t - zero_t0:.0f} s): " + "; ".join(why)
                              + " - fan OFF, pendulum still, both tags in view")
                if t >= zeroing_until and line_ok:
                    if line_vals and args.zero_angle is None:
                        zero_line = statistics.median(line_vals)
                    if zero_buf["ball"] and args.base_y is None:
                        base_y = float(statistics.median(zero_buf["ball"]))
                    meta["zero_line_deg"], meta["base_y_px"] = zero_line, base_y
                    meta["zero_frames"], meta["zero_sd_deg"] = len(line_vals), round(line_sd, 4)
                    zero_aspect = statistics.median(zero_buf["aspect"]) if zero_buf.get("aspect") else None
                    zero_rot.update({i: statistics.median(r) for i, r in zero_buf.get("rot", {}).items()})
                    if zero_buf.get("pairs"):
                        rect_H, zero_rect = rest_homography(zero_buf["pairs"])
                        meta.setdefault("rect_H", []).append([round(t, 2), rect_H.tolist()])
                    meta.setdefault("zero_aspect", []).append([round(t, 2), zero_aspect and round(zero_aspect, 4)])
                    if not zero_buf["ball"] and args.base_y is None and args.base_id is None:
                        base_y = float(frame.shape[0])      # fallback: bottom edge of the image
                        meta["base_y_px"] = base_y
                    zeroing_until, zero_buf = None, {"line": [], "ball": []}
                    est.reset()
                    if not guided_zero:
                        guided_zero = True
                        print(f"zeroed OK (rest angle {zero_line:+.2f} deg, {pose_text(zero_aspect)}). "
                              f"Window sent= should be ~0; if not, type z + Enter.", flush=True)
                        if zero_aspect is not None and abs(zero_aspect - 1) > POSE_WARN:
                            print("  camera is not square-on to the pendulum: turn it until the window "
                                  "says pose OK, then press z again.", flush=True)
                        if step == "zero":
                            step = "logger"     # the offset step is retired (see wind_model OFF_CAL note)
                            show_step(step)
                    else:
                        print(f"re-zeroed: rest angle {zero_line:+.2f} deg, {pose_text(zero_aspect)}", flush=True)

            # pose-proof angle: both centres mapped into the swing plane (logged only; K was fitted on raw)
            rect_angle = (rect_line(rect_H, top["centre"], bot["centre"]) - zero_rect
                          if (rect_H is not None and top and bot and zeroing_until is None) else None)

            # -------- angle (line, or one tag's rotation as a fallback)
            if raw_line is not None:
                angle, src_name = raw_line - zero_line, "line"
            elif bot or top:
                g = bot or top
                angle, src_name = g["rot"] - zero_rot.get(g["id"], 0.0), f"tag{g['id']}"
            else:
                angle, src_name = None, ""

            # -------- ball height (px above rest; mm via the tag's size as a ruler)
            btag = tags.get(args.base_id) if args.base_id is not None else None
            if btag:
                last_btag = btag
            ref = btag or last_btag          # base tag (last seen position if hidden this frame)
            scale_tag = ref or top or bot
            px_per_mm = scale_tag["px"] / args.tag_size_mm if scale_tag else None
            if ref:
                height_px = ref["centre"][1] - ball[1] if ball else None
            else:
                height_px = base_y - ball[1] if (ball and base_y is not None) else None
            height_mm = height_px / px_per_mm if (height_px is not None and px_per_mm) else None
            ttag = tags.get(args.tube_top_id) if args.tube_top_id is not None else None
            if ttag:
                last_ttag = ttag
            tref = ttag or last_ttag
            ball_pct = None
            if ball and ref and tref:        # project onto the base->top axis: immune to camera tilt/distance
                ax = np.subtract(tref["centre"], ref["centre"])
                L2 = float(ax @ ax)
                if L2 > 1:
                    ball_pct = 100.0 * float(np.subtract(ball[:2], ref["centre"]) @ ax) / L2

            # -------- streamed speed (pendulum only): wind_model.SpeedEstimator, the same code the
            # offline checks replay (--model / --sigma / --still-gate; default = K, EMA 0.3 s)
            use = angle is not None and zeroing_until is None and not await_z
            res = est.update(t, angle if use else None)
            if res is not None and not args.stream_raw:
                avg, wsd = res
                speed_unc = avg
                if vdas_off is not None:
                    avg = wind_model.vdas_adjust(avg, vdas_off, rho=args.vdas_rho)
                latest[0] = (avg, est.uncertainty(avg, wsd))
            if args.stream_raw:     # calibration: raw angle + ball height (last valid values)
                old_a, old_h = latest[0]
                if args.tube_top_id is not None:
                    h = ball_pct
                else:
                    h = (height_px if ref else max(height_px, 0.0)) if height_px is not None else None
                # logger 1.1.0 reads the 2nd number as an uncertainty and needs it >= 0 (CSV keeps the true value)
                latest[0] = (angle if angle is not None else old_a, max(h, 0.0) if h is not None else old_h)
            speed, unc = latest[0]
            # exposure -> value handed to the 200 Hz sender (camera buffering + detection + recorder overhead)
            lag_ms = (time.time() - epoch) * 1e3 if epoch is not None else None

            # -------- guided protocol
            step_s = ""
            if proto and proto_t0 is None and zeroing_until is None and not await_z:
                step_s = " type go to start the protocol"
            if proto_t0 is not None and not proto_done:
                el, i = t - proto_t0, 0
                while i < len(proto) and el >= proto[i][1]:
                    el -= proto[i][1]
                    i += 1
                if i >= len(proto):
                    proto_done, note = True, "done"
                    guide("PROTOCOL DONE", ["Fan OFF (if not already).",
                                            "LOGGER: STOP & SAVE.",
                                            "Then press q in the window (or type q + Enter)."])
                else:
                    if i != proto_step:
                        proto_step, typed = i, None
                        nxt = proto[i + 1][0] if i + 1 < len(proto) else "end"
                        print(f"\n>>> STEP {i + 1}/{len(proto)}: set fan to {proto[i][0].upper()} "
                              f"for {proto[i][1]} s   (next: {nxt})\n")
                    note = proto[i][0] if typed is None else f"{proto[i][0]} | {typed}"
                    step_s = f" {proto[i][1] - el:.0f}s left"

            # -------- commands
            while commands:
                cmd = commands.pop(0)
                if cmd == "q":
                    raise KeyboardInterrupt
                if step == "zero" and cmd and cmd != "z" and not cmd.lower().startswith("vdas"):
                    print("press z first (in the window, or z + Enter) to zero" if await_z
                          else "still zeroing - wait for it", flush=True)
                    continue
                if step == "offset" and cmd != "z" and not cmd.lower().startswith("vdas"):
                    if not cmd or not set_vdas(cmd, t):
                        print("type just the number, e.g.  3.62   (or  skip)", flush=True)
                        continue
                    step = "logger"
                    show_step(step)
                    continue
                if step == "logger" and cmd != "z" and not cmd.lower().startswith("vdas"):
                    step = "run"
                    meta["logger_started_t"] = round(t, 2)
                    note = note or "logging"
                    show_step(step)
                    continue
                if cmd.lower().startswith("vdas"):     # change the offset any time
                    if not set_vdas(cmd[4:], t):
                        print(f"didn't understand '{cmd}': type e.g.  vdas 3.62  or  vdas none", flush=True)
                    elif step == "offset":
                        step = "logger"
                        show_step(step)
                    continue
                if cmd.lower() == "go" and proto and proto_t0 is None:
                    if zeroing_until is not None or await_z:
                        print("not zeroed yet - wait for ZEROED, then type go", flush=True)
                        continue
                    if vdas_off is None:
                        print("note: no vdas offset set (type  vdas <offset>  any time; it's logged)", flush=True)
                    proto_t0 = t
                    print(f"protocol '{args.protocol}' started", flush=True)
                    continue
                if cmd == "z":
                    zeroing_until, zero_t0 = t + args.zero_s, t
                    zero_buf = {"line": [], "ball": []}
                    print(f"{'zeroing' if await_z else 're-zeroing'} for {args.zero_s:g} s - fan OFF, "
                          f"hands off", flush=True)
                    await_z = False
                elif cmd and proto_t0 is not None and not proto_done:
                    typed = cmd
                    print(f"comment '{cmd}' added to this step")
                elif cmd:
                    note = cmd
                    print(f"note '{note}'", flush=True)

            # -------- log
            def f(x, p=3):
                return "" if x is None else f"{x:.{p}f}"

            row = [f(t, 4), f(epoch, 6), f(angle), src_name, f(raw_line)]
            for g in (top, bot):
                row += ([g["id"], f(g["centre"][0], 2), f(g["centre"][1], 2), f(g["rot"]), f(g["px"], 2)]
                        if g else [""] * 5)
            row += ([ball[0], ball[1], ball[2]] if ball else ["", "", ""])
            row += [f(height_px, 1), f(height_mm, 2), f(speed), f(unc)]
            row += ([f(btag["centre"][0], 2), f(btag["centre"][1], 2), f(btag["px"], 2)]
                    if btag else ["", "", ""])
            row += ([f(ttag["centre"][0], 2), f(ttag["centre"][1], 2), f(ttag["px"], 2)]
                    if ttag else ["", "", ""])
            row += [f(ball_pct, 2)]
            row += ["zeroing" if zeroing_until is not None else "wait_z" if await_z else note]
            row += ["" if frame_idx is None else frame_idx, f(lag_ms, 1)]
            row += [f(speed_unc), "" if vdas_off is None else f"{vdas_off:g}"]
            row += [f(top["aspect"], 4) if top else "", f(bot["aspect"], 4) if bot else ""]
            row += [f(rect_angle), int(est.still)]
            log.writerow(row)

            now = time.monotonic()
            if now - last_flush > 1.0:  # don't lose the run if the Pi crashes / is unplugged
                log_f.flush()
                last_flush = now

            # -------- status / view
            fps = (n_frames - 1) / (t_last - t_first) if t_last and t_last > t_first else 0.0
            ang_s = f"{angle:+.2f}deg({src_name})" if angle is not None else "--"
            h_s = (f"{height_px:+.0f}px" + (f"/{height_mm:+.1f}mm" if height_mm is not None else "")
                   if height_px is not None else ("ball" if ball else "--"))
            if ball_pct is not None:
                h_s += f"/{ball_pct:.1f}%"
            msg = (f"t={t:6.1f}s angle={ang_s} ball={h_s} sent={speed:.2f}±{unc:.2f} "
                   f"fps={fps:.0f}" + (" PRESS z TO ZERO" if await_z else
                                       " ZEROING" if zeroing_until is not None else f" [{note}{step_s}]"))
            def status():
                ok = (f" model={args.model}/{args.sigma}" + ("+gate" if args.still_gate else "")
                      + (" STILL" if est.still else ""))
                ok += f" serial={sent_lines[0]}" if ser else ""
                if lag_ms is not None:
                    ok += f" lag={lag_ms:.0f}ms"
                if vdas_off is not None:
                    ok += f" vdas={vdas_off:g}"
                if recorder is not None:
                    ok += (f" rec={recorder.written} drop={recorder.dropped} q={recorder.q.qsize()}"
                           + (f" REC ERROR: {recorder.error}" if recorder.error else ""))
                return (f"seen: line {100 * n_line / n_frames:.0f}% ball {100 * n_ball / n_frames:.0f}% "
                        f"{pose_text(aspect_view)}{ok}")

            # status line: in the terminal only without a window (every STATUS_S, so typing stays
            # possible); with a window it is drawn in the window instead
            if args.headless and now - last_print > STATUS_S:
                print(msg + " " + status())
                last_print = now
            if args.headless and not args.stream:
                continue
            if now - last_view < 1.0 / VIEW_HZ:   # drawing every frame would cost detection time
                continue
            last_view = now

            view = frame.copy()
            for g in tags.values():
                cv2.polylines(view, [g["c"].astype(int)], True, (0, 255, 0), 2)
                cx, cy = g["centre"].astype(int)
                cv2.putText(view, f"id{g['id']}", (cx + 8, cy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            if top and bot:
                cv2.line(view, tuple(top["centre"].astype(int)), tuple(bot["centre"].astype(int)), (255, 255, 0), 2)
            if ball:
                cv2.circle(view, ball[:2], ball[2], (0, 200, 255), 2)
            if base_y is not None:
                cv2.line(view, (0, int(base_y)), (view.shape[1], int(base_y)), (0, 255, 0), 1)
            cv2.putText(view, msg, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            cv2.putText(view, status(), (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            if args.stream:
                ok, jpg = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 70])
                if ok:
                    shared["jpg"] = jpg.tobytes()
            if not args.headless:
                cv2.imshow("collect_data", view)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("z"):
                    commands.append("z")
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        src.close()
        if recorder is not None:
            print(f"finishing the recording ({recorder.q.qsize()} frames queued)...")
            recorder.close()
        if ser is not None:
            ser.close()
        if server is not None:
            server.shutdown()
        log_f.close()
        dur = (t_last - t_first) if t_last is not None else 0.0
        meta["summary"] = {
            "ended": datetime.datetime.now().astimezone().isoformat(),
            "frames": n_frames, "duration_s": round(dur, 2),
            "fps": round((n_frames - 1) / dur, 1) if dur > 0 else None,
            "max_frame_gap_s": round(max_gap, 3),
            "line_seen_pct": round(100 * n_line / n_frames, 1) if n_frames else 0,
            "ball_seen_pct": round(100 * n_ball / n_frames, 1) if n_frames else 0,
            "serial_lines_sent": sent_lines[0] if ser else None,
        }
        if recorder is not None:
            meta["summary"].update({"frames_recorded": recorder.written, "frames_dropped": recorder.dropped,
                                    "record_error": recorder.error})
        meta.setdefault("zero_line_deg", zero_line)
        meta.setdefault("base_y_px", base_y)
        with open(meta_path, "w") as fh:
            json.dump(meta, fh, indent=2, default=str)
        s = meta["summary"]
        rate = f"{s['serial_lines_sent'] / dur:.0f} Hz" if ser and dur > 0 else "no serial"
        rec = f", video {s['frames_recorded']} frames / {s['frames_dropped']} dropped" if recorder else ""
        print(f"\nSAVED {os.path.basename(base)}: {dur:.0f} s, {rate}, tags seen {s['line_seen_pct']}%{rec}")
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
