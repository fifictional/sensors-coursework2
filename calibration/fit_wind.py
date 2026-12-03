#!/usr/bin/env python3
"""
Fit the pendulum's wind-speed scale factor K against a reference (tunnel) log.

The pendulum reports an angle, and wind_model.py says  v = K * sqrt(tan(theta)).
This script finds the K (and the time lag between the two recordings) that best
match a logged ground-truth speed.

    python3 calibration/fit_wind.py --pendulum swing.csv --truth run_vdas.csv

Inputs:
  --pendulum  a CSV written by apriltag_detect.py --csv (needs the 'epoch' column,
              so the Pi and the laptop share one clock; a bare 't' column also works)
  --truth     any of:
                * the Wind Tunnel Logger's  <run>_vdas.csv     (value_raw_mps)
                * the Wind Tunnel Logger's  <run>_aligned.csv  (ground_truth_mps)
                * a CW1-style               <stamp>_vdas.csv   (giga_v_mps / pressure_pa)

What it does:
  1. reads the angle and the ground-truth speed,
  2. resamples both onto a 10 Hz grid and smooths them with a centred moving average
     of --avg-s (3 s),
  3. searches the lag over +-5 s by maximising the correlation between
     x = sqrt(tan(|angle|)) and the ground-truth speed (this also absorbs any
     Pi/laptop clock offset),
  4. fits K = sum(x*v)/sum(x^2) through the origin using only points with
     v > --min-speed (1.5 m/s),
  5. prints K, the metrics and the apriltag_detect.py --k command, and saves
     a plot and calibration.json next to the pendulum CSV.

Self-test (no files needed):  python3 calibration/fit_wind.py --selftest
"""
import argparse
import csv
import datetime
import json
import math
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import wind_model

RHO_DEFAULT = 1.204      # kg/m^3, used to turn a pressure (Pa) into a speed


# ---------------------------------------------------------------- readers
def sort_xy(t, y):
    order = np.argsort(t)
    return np.asarray(t)[order], np.asarray(y)[order]


def read_pendulum(path):
    """Read apriltag_detect.py's CSV -> (t, x, used_epoch).

    t is the epoch (wall-clock seconds) if the 'epoch' column is present, otherwise the
    relative 't' column. x = sqrt(tan(|angle|)), the quantity linear in wind speed.
    """
    t, x, epochs = [], [], []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            try:
                rel = float(r["t"])
                a = float(r["angle_deg"])
            except (KeyError, ValueError):
                continue
            ep = None
            if r.get("epoch", "").strip():
                try:
                    ep = float(r["epoch"])
                except ValueError:
                    pass
            t.append(rel)
            epochs.append(ep)
            x.append(math.sqrt(math.tan(math.radians(min(abs(a), 85.0)))))
    if not x:
        raise SystemExit(f"{path}: no rows with 't' and 'angle_deg'")

    used_epoch = any(e is not None for e in epochs)
    if used_epoch:
        # fill any missing epochs from the median (epoch - rel) offset
        offs = sorted(e - rel for e, rel in zip(epochs, t) if e is not None)
        offset = offs[len(offs) // 2] if offs else 0.0
        t = [e if e is not None else rel + offset for e, rel in zip(epochs, t)]
    else:
        print(f"note: {path} has no 'epoch' column - aligning on the relative 't' column "
              f"(Pi and laptop clocks must start together, and the lag absorbs the rest)")
    t, x = sort_xy(t, x)
    return t, x, used_epoch


def read_truth(path, rho):
    """Read a ground-truth log -> (t_epoch, v_mps). Auto-detects the column layout."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        header = list(reader.fieldnames or [])
        rows = list(reader)

    tcol = "timestamp_epoch" if "timestamp_epoch" in header else (
        "vdas_timestamp_epoch" if "vdas_timestamp_epoch" in header else None)
    if tcol is None:
        raise SystemExit(f"{path}: no timestamp_epoch / vdas_timestamp_epoch column")
    scol = next((c for c in ("ground_truth_mps", "value_raw_mps", "giga_v_mps")
                 if c in header), None)
    pcol = "pressure_pa" if "pressure_pa" in header else None
    if scol is None and pcol is None:
        raise SystemExit(f"{path}: need ground_truth_mps, value_raw_mps, giga_v_mps or pressure_pa")

    t, v = [], []
    for r in rows:
        try:
            ti = float(r[tcol])
        except (KeyError, ValueError):
            continue
        val = None
        if scol:
            try:
                val = float(r[scol])
            except (KeyError, ValueError):
                val = None
        if val is None and pcol:
            try:
                val = math.sqrt(2 * abs(float(r[pcol])) / rho)  # v = sqrt(2|dp|/rho)
            except (KeyError, ValueError):
                val = None
        if val is None:
            continue
        t.append(ti)
        v.append(val)
    if not t:
        raise SystemExit(f"{path}: no usable {tcol} + speed rows")
    print(f"truth: {path}  ({tcol} + {'speed' if scol else 'pressure_pa'})")
    return sort_xy(t, v)


# ---------------------------------------------------------------- fitting
def centred_mean(y, w):
    """Centred moving average of window w samples (w is rounded up to be odd)."""
    y = np.asarray(y, float)
    w = int(round(w))
    if w < 1:
        return y
    if w % 2 == 0:
        w += 1
    return np.convolve(y, np.ones(w) / w, mode="same")


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 2 or a[m].std() == 0 or b[m].std() == 0:
        return 0.0
    return float(np.corrcoef(a[m], b[m])[0, 1])


def fit_core(t_p, x_p, t_v, v, avg_s, min_speed, lag_max, dt=0.1):
    """Common fit used by both the CLI and the self-test. Returns a dict of results."""
    t_p, x_p = sort_xy(t_p, x_p)
    t_v, v = sort_xy(t_v, v)

    lo = max(t_p[0], t_v[0])
    hi = min(t_p[-1], t_v[-1])
    if hi - lo < 3 * dt:
        raise SystemExit("pendulum and truth overlap by less than 0.3 s - check the clocks")
    grid = lo + np.arange(int((hi - lo) / dt) + 1) * dt

    w = avg_s / dt
    v_smooth = centred_mean(np.interp(grid, t_v, v), w)

    lags = np.arange(-lag_max, lag_max + dt / 2, dt / 2)
    best_lag, best_r = 0.0, -1.0
    for L in lags:
        x = centred_mean(np.interp(grid + L, t_p, x_p), w)
        r = pearson(x, v_smooth)
        if r > best_r:
            best_lag, best_r = float(L), r

    x = centred_mean(np.interp(grid + best_lag, t_p, x_p), w)
    mask = v_smooth > min_speed
    if mask.sum() < 5:
        raise SystemExit(f"fewer than 5 points above {min_speed} m/s - is the fan stepped up?")
    K = float((x[mask] @ v_smooth[mask]) / (x[mask] @ x[mask]))

    v_pred = K * x
    res = v_pred[mask] - v_smooth[mask]
    model_K = wind_model.small_angle_k()
    return {
        "K": K,
        "lag_s": best_lag,
        "model_K": model_K,
        "drag_factor": (model_K / K) ** 2,
        "corr": best_r,
        "metrics": {
            "rmse": float(math.sqrt(np.mean(res ** 2))),
            "bias": float(np.mean(res)),
            "sigma": float(np.std(res)),
            "n_points": int(mask.sum()),
        },
        "grid": grid, "v_smooth": v_smooth, "v_pred": v_pred, "x": x,
    }


def report(res, avg_s, min_speed):
    m = res["metrics"]
    print(f"\nfit:  K = {res['K']:.3f}   (v = K * sqrt(tan|theta|))")
    print(f"      lag = {res['lag_s']:+.2f} s  (positive = pendulum lags the wind)")
    print(f"      correlation = {res['corr']:.3f}")
    print(f"      model K = {res['model_K']:.2f}   ->  implied drag factor "
          f"(K_model/K)^2 = {res['drag_factor']:.3f}")
    print(f"      RMSE = {m['rmse']:.3f} m/s   bias = {m['bias']:+.3f} m/s   "
          f"sigma = {m['sigma']:.3f} m/s   ({m['n_points']} points, v > {min_speed} m/s)")
    print(f"\nuse it with:  python3 apriltag_detect.py --k {res['K']:.3f}")


def save_outputs(res, base, pend_path, truth_path, avg_s, min_speed):
    plot_path = base + "_fit.png"
    grid = res["grid"]
    t = grid - grid[0]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8))
    ax1.plot(t, res["v_smooth"], lw=2, label="ground truth")
    ax1.plot(t, res["v_pred"], lw=1.6, ls="--", label=f"pendulum (K={res['K']:.2f})")
    ax1.set_xlabel("time (s)")
    ax1.set_ylabel("wind speed (m/s)")
    ax1.legend()
    ax1.set_title(os.path.basename(pend_path))

    ax2.scatter(res["x"], res["v_smooth"], s=8, label="data")
    xs = np.linspace(0, res["x"].max(), 100)
    ax2.plot(xs, res["K"] * xs, ls="--", label=f"fit K={res['K']:.2f}")
    ax2.plot(xs, res["model_K"] * xs, ls=":", lw=2,
             label=f"model K={res['model_K']:.1f}")
    ax2.set_xlabel("sqrt(tan|angle|)")
    ax2.set_ylabel("wind speed (m/s)")
    ax2.legend()
    ax2.set_title(f"lag {res['lag_s']:+.2f} s, avg {avg_s:g} s, v > {min_speed} m/s")

    fig.tight_layout()
    fig.savefig(plot_path, dpi=130)
    plt.close(fig)

    out = {
        "K": res["K"], "lag_s": res["lag_s"], "model_K": res["model_K"],
        "drag_factor": res["drag_factor"], "avg_s": avg_s, "min_speed": min_speed,
        "metrics": res["metrics"],
        "files": {"pendulum": pend_path, "truth": truth_path, "plot": plot_path},
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    json_path = base + "_calibration.json"
    with open(json_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved {plot_path}")
    print(f"saved {json_path}")


# ---------------------------------------------------------------- self-test
def demo_speed(t):
    """Same step profile as the Wind Tunnel Logger's bench test."""
    if t < 8:
        return 0.0
    levels = [3.0, 6.0, 9.0, 10.0, 6.0, 2.0]
    k, frac = divmod(t - 8, 12.0)
    k = int(k)
    cur = levels[k % len(levels)]
    prev = levels[(k - 1) % len(levels)] if k > 0 else 0.0
    return prev + (cur - prev) * frac / 3.0 if frac < 3.0 else cur


def selftest():
    K_true, lag_true = 15.0, 0.4   # the pendulum responds 0.4 s late; clock is perfect
    rng = np.random.default_rng(0)

    # ground truth: VDAS-like, ~5 Hz, whole run 0..80 s
    tv = np.arange(0, 80.0, 0.2)
    v = np.array([demo_speed(t) for t in tv]) + rng.normal(0, 0.05, tv.size)

    # pendulum: 30 Hz, angle = steady(v(t - lag)), plus swing + noise
    tp = np.arange(0, 80.0, 1 / 30.0)
    th = np.degrees(np.arctan((np.array([demo_speed(t - lag_true) for t in tp]) / K_true) ** 2))
    th = th + 0.8 * np.sin(2 * np.pi * 1.1 * tp) + rng.normal(0, 0.15, tp.size)
    xp = np.sqrt(np.tan(np.radians(np.abs(th))))

    res = fit_core(tp, xp, tv, v, avg_s=3.0, min_speed=1.5, lag_max=5.0)
    ok_k = abs(res["K"] - K_true) / K_true < 0.08
    ok_lag = abs(res["lag_s"] - lag_true) < 0.25
    print("SELF-TEST (true K=15.0, pendulum lags 0.4 s, 3 s averaging)")
    print(f"  recovered K = {res['K']:.2f}  ({'OK' if ok_k else 'FAIL'})")
    print(f"  recovered lag = {res['lag_s']:+.2f} s  ({'OK' if ok_lag else 'FAIL'})")
    print(f"  RMSE = {res['metrics']['rmse']:.3f} m/s")
    print("PASS" if (ok_k and ok_lag) else "FAIL")
    return 0 if (ok_k and ok_lag) else 1


# ---------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pendulum", help="apriltag_detect.py --csv output")
    ap.add_argument("--truth", help="ground-truth log (_vdas.csv / _aligned.csv / CW1 vdas csv)")
    ap.add_argument("--avg-s", type=float, default=3.0, help="centred moving-average window (s)")
    ap.add_argument("--min-speed", type=float, default=1.5,
                    help="only fit K on ground-truth speeds above this (m/s)")
    ap.add_argument("--lag-max", type=float, default=5.0, help="search lag over +- this many seconds")
    ap.add_argument("--rho", type=float, default=RHO_DEFAULT, help="air density for pressure->speed")
    ap.add_argument("--out", help="output base path (default: next to --pendulum)")
    ap.add_argument("--selftest", action="store_true", help="run the synthetic-data check")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(selftest())
    if not args.pendulum or not args.truth:
        ap.error("need --pendulum and --truth (or --selftest)")

    t_p, x_p, used_epoch = read_pendulum(args.pendulum)
    t_v, v = read_truth(args.truth, args.rho)
    if not used_epoch:
        t_v = t_v - t_v[0]   # pendulum was relative -> make truth relative too

    res = fit_core(t_p, x_p, t_v, v, args.avg_s, args.min_speed, args.lag_max)
    report(res, args.avg_s, args.min_speed)

    base = args.out or os.path.splitext(args.pendulum)[0]
    save_outputs(res, base, args.pendulum, args.truth, args.avg_s, args.min_speed)


if __name__ == "__main__":
    main()
