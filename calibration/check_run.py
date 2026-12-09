#!/usr/bin/env python3
"""
check_run.py - is this tunnel run good enough for calibration?  Run it right after Stop & Save.

    python3 calibration/check_run.py ~/Documents/"Wind Tunnel Logger"/logs/teams_20261209_165803
    python3 calibration/check_run.py <logger run> --pi runs/cal1_20261209_170102.csv

<logger run> is any of the run's files (_vdas.csv / _student.csv / _aligned.csv) or their common
prefix. The sensor data comes from:
  * the logger's _student.csv, if the Pi ran collect_data.py --stream-raw
    (column 1 = pendulum angle in deg, column 2 = ball height in px), or
  * the Pi's own CSV with --pi (angle_deg, ball_height_px, plus how often each was detected).

It finds the steady steps in the tunnel speed (plateaus), and for each one prints the tunnel
speed, the mean pendulum angle and ball height and how much they wobble. Then it checks the run:
logger version, stream rate, fan-off at both ends, enough steps across 2-10 m/s, and whether
the angle and the ball actually rise with the speed. It saves <run>_check.png and
<run>_plateaus.csv (the table: the starting point for the calibration fit).
"""
import argparse
import csv
import math
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def run_base(path):
    path = os.path.expanduser(path)
    if path.endswith(".csv"):
        path = path[:-4]
    for suf in ("_vdas", "_student", "_aligned"):
        if path.endswith(suf):
            return path[: -len(suf)]
    return path


def read(path):
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        return r.fieldnames or [], list(r)


def col(rows, name):
    out = []
    for r in rows:
        try:
            out.append(float(r[name]))
        except (KeyError, ValueError, TypeError):
            out.append(math.nan)
    return np.array(out)


def find_plateaus(t, v, bin_s=2.0, min_s=12.0, settle_s=4.0):
    """Steady stretches of tunnel speed -> [(t_start, t_end)] (the first settle_s dropped)."""
    edges = np.arange(t[0], t[-1] + bin_s, bin_s)
    bm = np.array([np.nanmean(v[(t >= a) & (t < a + bin_s)]) if ((t >= a) & (t < a + bin_s)).any()
                   else np.nan for a in edges[:-1]])
    segs, i, n = [], 0, len(bm)
    while i < n:
        if np.isnan(bm[i]):
            i += 1
            continue
        j = i
        while j + 1 < n and not np.isnan(bm[j + 1]):
            med = np.median(bm[i:j + 2])
            if abs(bm[j + 1] - med) > max(0.5, 0.12 * med):   # VDAS is whole-Pa: be tolerant
                break
            j += 1
        if (j - i + 1) * bin_s >= min_s:
            segs.append((edges[i] + settle_s, edges[j] + bin_s))
        i = j + 1
    return segs


def main():
    ap = argparse.ArgumentParser(description="check a tunnel run for calibration")
    ap.add_argument("run", help="logger run: any of its CSVs or their common prefix")
    ap.add_argument("--pi", help="the Pi's collect_data.py CSV for the same run (optional)")
    args = ap.parse_args()

    base = run_base(args.run)
    vdas_h, vdas = read(base + "_vdas.csv")
    t_gt, v_gt = col(vdas, "timestamp_epoch"), col(vdas, "value_raw_mps")
    ok_gt = ~np.isnan(t_gt) & ~np.isnan(v_gt)
    t_gt, v_gt = t_gt[ok_gt], v_gt[ok_gt]
    t0 = t_gt[0]
    problems, good = [], []

    # ---- sensor data
    st_h, st = read(base + "_student.csv") if os.path.exists(base + "_student.csv") else ([], [])
    if st:
        t_st = col(st, "timestamp_epoch")
        dur = np.nanmax(t_st) - np.nanmin(t_st)
        rate = len(st) / dur if dur > 0 else 0
        (good if rate >= 196 else problems).append(f"stream rate {rate:.1f} Hz (need >= 196)")
    if "uncertainty_mps" not in st_h and st:
        problems.append("logger is older than 1.1.0: it kept only the LAST number of each line "
                        "(upgrade it - see the logger README)")
    if args.pi:
        _, pi = read(args.pi)
        t_s = col(pi, "epoch")
        if np.isnan(t_s).all():
            sys.exit(f"{args.pi}: no epoch column values (was it a --video run?)")
        ang, ball = col(pi, "angle_deg"), col(pi, "ball_height_px")
        src = f"Pi CSV {os.path.basename(args.pi)}"
    elif st:
        t_s, ang = col(st, "timestamp_epoch"), col(st, "value_raw_mps")
        ball = col(st, "uncertainty_mps") if "uncertainty_mps" in st_h else np.full(len(st), np.nan)
        src = "logger _student.csv (assumes the Pi ran --stream-raw: angle_deg, ball_height_px)"
    else:
        sys.exit("no sensor data: no _student.csv and no --pi")
    print(f"tunnel: {base}_vdas.csv  ({len(t_gt)} readings, {t_gt[-1] - t0:.0f} s)")
    print(f"sensor: {src}")
    if args.pi:
        lo, hi = max(t_gt[0], np.nanmin(t_s)), min(t_gt[-1], np.nanmax(t_s))
        if hi - lo < 10:
            problems.append(f"the Pi CSV and the logger run overlap by only {max(hi - lo, 0):.0f} s "
                            "(wrong file, or the Pi clock isn't synced)")

    # ---- plateaus
    segs = find_plateaus(t_gt, v_gt)
    rows = []
    print(f"\n{'step':>4} {'from':>6} {'len':>4} | {'tunnel m/s':>11} | {'angle deg':>15} | "
          f"{'ball px':>13} | {'seen':>9}")
    for k, (a, b) in enumerate(segs, 1):
        g = v_gt[(t_gt >= a) & (t_gt < b)]
        m = (t_s >= a) & (t_s < b)
        an, bl = ang[m], ball[m]
        r = {"step": k, "t_from_s": round(a - t0, 1), "len_s": round(b - a, 1),
             "gt_mean": np.mean(g), "gt_sd": np.std(g),
             "angle_mean": np.nanmean(an) if np.isfinite(an).any() else math.nan,
             "angle_sd": np.nanstd(an) if np.isfinite(an).any() else math.nan,
             "ball_mean": np.nanmean(bl) if np.isfinite(bl).any() else math.nan,
             "ball_sd": np.nanstd(bl) if np.isfinite(bl).any() else math.nan,
             "angle_seen_pct": 100 * np.isfinite(an).mean() if m.any() else 0,
             "ball_seen_pct": 100 * np.isfinite(bl).mean() if m.any() else 0, "n": int(m.sum())}
        rows.append(r)
        seen = f"{r['angle_seen_pct']:3.0f}/{r['ball_seen_pct']:3.0f}%" if args.pi else "   -"
        print(f"{k:4d} {r['t_from_s']:6.0f} {r['len_s']:4.0f} | {r['gt_mean']:5.2f} ±{r['gt_sd']:4.2f} | "
              f"{r['angle_mean']:+7.2f} ±{r['angle_sd']:5.2f} | {r['ball_mean']:6.1f} ±{r['ball_sd']:5.1f} | {seen}")

    # ---- verdict
    moving = [r for r in rows if r["gt_mean"] > 1.3]
    still = [r for r in rows if r["gt_mean"] <= 1.3]
    levels = sorted({round(r["gt_mean"]) for r in moving})
    (good if len(levels) >= 5 else problems).append(
        f"{len(levels)} different speed levels {levels} (want >= 5)")
    if moving:
        lo, hi = min(r["gt_mean"] for r in moving), max(r["gt_mean"] for r in moving)
        (good if lo <= 3 and hi >= 8 else problems).append(f"speeds cover {lo:.1f}-{hi:.1f} m/s (want <= 3 to >= 8)")
    for name, ok in (("start", still and still[0] is rows[0]), ("end", still and still[-1] is rows[-1])):
        (good if ok else problems).append(f"fan-off plateau at the {name}" + ("" if ok else " MISSING"))
    for key, label in (("angle_mean", "pendulum angle"), ("ball_mean", "ball height")):
        pts = [(r["gt_mean"], abs(r[key])) for r in moving if np.isfinite(r[key])]
        if len(pts) >= 3:
            c = np.corrcoef(*zip(*pts))[0, 1]
            (good if c > 0.8 else problems).append(f"{label} rises with speed: corr {c:.2f} (want > 0.8)")
        else:
            problems.append(f"{label}: not enough steps with data")
    if args.pi:
        for key, label in (("angle_seen_pct", "pendulum"), ("ball_seen_pct", "ball")):
            worst = min((r[key] for r in rows), default=0)
            (good if worst >= 90 else problems).append(f"{label} detected in >= {worst:.0f}% of frames per step (want >= 90)")
    if rows and np.isfinite(rows[0]["angle_mean"]) and still:
        sd0 = still[0]["angle_sd"]
        good.append(f"fan-off angle noise {sd0:.3f} deg")

    print("\nOK:")
    for g in good:
        print("  +", g)
    print("PROBLEMS:" if problems else "PROBLEMS: none - this run is good for calibration")
    for p in problems:
        print("  -", p)

    # ---- save table + plot
    out_csv = base + "_plateaus.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["step"])
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    fig, ax = plt.subplots(3, 1, figsize=(11, 9))
    ax[0].plot(t_gt - t0, v_gt, color="k", lw=1, label="tunnel")
    for a, b in segs:
        ax[0].axvspan(a - t0, b - t0, color="tab:green", alpha=0.15)
    ax[0].set_ylabel("tunnel m/s")
    a2 = ax[0].twinx()
    a2.plot(t_s - t0, ang, color="tab:blue", lw=0.5, alpha=0.7)
    a2.set_ylabel("angle deg", color="tab:blue")
    ax[0].set_title(os.path.basename(base) + "  (green = steps used)")
    ax[1].plot(t_s - t0, ball, color="tab:orange", lw=0.5)
    ax[1].set_ylabel("ball height px")
    ax[1].set_xlabel("s")
    if rows:
        gm = [r["gt_mean"] for r in rows]
        ax[2].errorbar(gm, [abs(r["angle_mean"]) for r in rows], yerr=[r["angle_sd"] for r in rows],
                       fmt="o", color="tab:blue", label="|angle| deg")
        b2 = ax[2].twinx()
        b2.errorbar(gm, [r["ball_mean"] for r in rows], yerr=[r["ball_sd"] for r in rows],
                    fmt="s", color="tab:orange", label="ball px")
        b2.set_ylabel("ball px", color="tab:orange")
    ax[2].set_xlabel("tunnel speed m/s (step means)")
    ax[2].set_ylabel("|angle| deg", color="tab:blue")
    fig.tight_layout()
    fig.savefig(base + "_check.png", dpi=110)
    print(f"\nwrote {out_csv}\n      {base}_check.png")


if __name__ == "__main__":
    main()
