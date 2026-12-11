#!/usr/bin/env python3
"""run_summary.py - one line per run: fps, serial rate, lag, recording. On the Pi:
    python3 run_summary.py deskA deskB      (newest run with each name prefix)
    python3 run_summary.py                  (newest 3 runs)
"""
import csv
import glob
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")


def newest(pattern):
    files = sorted(glob.glob(os.path.join(RUNS, pattern)), key=os.path.getmtime)
    return [f for f in files if not f.endswith("_meta.json")]


def summary(c):
    name = os.path.basename(c)[:-4]
    try:
        m = json.load(open(c[:-4] + "_meta.json"))
    except (OSError, ValueError):
        print(f"{name}: no meta file (run still going or crashed?)")
        return
    s = m.get("summary", {})
    rows = list(csv.DictReader(open(c)))
    lag = sorted(float(r["lag_ms"]) for r in rows if r.get("lag_ms"))
    dur = s.get("duration_s") or 0
    ser = round(s["serial_lines_sent"] / dur, 1) if s.get("serial_lines_sent") and dur else None
    lag_s = f"lag median {st.median(lag):.0f} ms p99 {lag[int(.99 * (len(lag) - 1))]:.0f} ms" if lag else "lag n/a"
    print(f"{name}: {dur:.0f} s, fps {s.get('fps')}, serial {ser} Hz, {lag_s}, "
          f"max gap {s.get('max_frame_gap_s')} s, tags seen {s.get('line_seen_pct')}%, "
          f"zero {m.get('zero_line_deg')} deg sd {m.get('zero_sd_deg')}")
    vd = m.get("vdas_correction", {}).get("set")
    if vd:
        print(f"   vdas offsets set: {vd}")
    if "frames_recorded" in s:
        rec = m.get("recording") or ""
        path = os.path.join(RUNS, rec)
        n = None
        if os.path.isfile(path):
            import cv2
            n = int(cv2.VideoCapture(path).get(cv2.CAP_PROP_FRAME_COUNT))
            size = f"{os.path.getsize(path) / 1e6:.0f} MB"
        else:
            size = f"{len(glob.glob(os.path.join(path, '*.jpg')))} jpg files"
        print(f"   recording: {s['frames_recorded']} written, {s['frames_dropped']} dropped, "
              f"video frames {n}, {size}, error {s.get('record_error')}")


names = sys.argv[1:]
files = [f for n in names for f in newest(f"{n}_*.csv")[-1:]] if names else newest("*.csv")[-3:]
if not files:
    print("no runs found in", RUNS)
for f in files:
    summary(f)
