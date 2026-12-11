#!/usr/bin/env python3
"""
Offline look at one tunnel run: pendulum + ball vs the logger's ground truth.

Simulates what the live stream would have scored (logger pairing: each ground-truth sample
takes the newest Pi value at that time), fits K / exponent / filter / delay on one half of the
run and tests on the other half (blocked split, nothing fitted on scored data), and plots the ball.

    py -3.10 calibration/analyse_run.py data/cal1_20261210 [--tag 2026-12-10_cal1]

Writes PNGs to plots/<tag>_NN_*.png and prints the numbers.
"""
import argparse, csv, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(run_dir):
    pi = [p for p in glob.glob(os.path.join(run_dir, "*.csv"))
          if not p.endswith(("_vdas.csv", "_student.csv", "_aligned.csv", "_plateaus.csv"))]
    vd = glob.glob(os.path.join(run_dir, "*_vdas.csv"))
    rows = list(csv.DictReader(open(pi[0])))
    col = lambda k: np.array([float(r[k]) if r.get(k) else np.nan for r in rows])
    P = {k: col(k) for k in ("epoch", "angle_deg", "ball_y", "ball_height_mm")}
    P["src"] = np.array([r["angle_src"] for r in rows])
    P["note"] = np.array([r["note"] for r in rows])
    V = list(csv.DictReader(open(vd[0])))
    ve = np.array([float(r["timestamp_epoch"]) for r in V])
    vv = np.array([float(r["value_raw_mps"]) for r in V])
    # Put the Pi's rows on the LAPTOP clock (the one the logger scores on): the Pi streamed sent_1
    # and the logger stamped the same numbers on arrival (_student.csv), so slide one onto the other.
    # Pi and laptop clocks can differ by >1 s even with NTP (cal2: 1.26 s).
    st = glob.glob(os.path.join(run_dir, "*_student.csv"))
    sent = col("sent_1")
    if st and np.isfinite(sent).sum() > 100:
        S = list(csv.DictReader(open(st[0])))
        se = np.array([float(r["timestamp_epoch"]) for r in S])
        sv = np.array([float(r["value_raw_mps"]) for r in S])
        ok = np.isfinite(P["epoch"]) & np.isfinite(sent)
        grid = np.arange(se[0] + 5, se[-1] - 5, 0.05)
        cost = lambda d: np.mean((np.interp(grid, P["epoch"][ok] + d, sent[ok]) - np.interp(grid, se, sv)) ** 2)
        coarse = min(np.arange(-10, 10, 0.05), key=cost)
        d = min(np.arange(coarse - 0.05, coarse + 0.05, 0.002), key=cost)
        print(f"clock: Pi rows shifted {d:+.3f} s onto the laptop clock (match residual {cost(d):.2e})")
        P["epoch"] = P["epoch"] + d
    return P, ve, vv, os.path.basename(pi[0])


def ema(x, t, tau):
    if tau <= 0:
        return x.copy()
    y = np.empty_like(x); y[0] = x[0]
    for i in range(1, len(x)):
        y[i] = y[i - 1] + (1 - np.exp(-(t[i] - t[i - 1]) / tau)) * (x[i] - y[i - 1])
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", default="plots")
    a = ap.parse_args()
    tag = a.tag or os.path.basename(os.path.normpath(a.run_dir))
    os.makedirs(a.out, exist_ok=True)
    P, ve, vv, name = load(a.run_dir)

    ok = (P["src"] == "line") & ~np.isnan(P["angle_deg"])
    ep, ang = P["epoch"][ok], P["angle_deg"][ok]
    t0 = P["epoch"][0]
    # rest angle = median of the fan-off stretch before the fan starts (tunnel < 0.8 m/s)
    fan_on = ve[np.argmax(vv > 1.5)]
    rest = (ep > ep[0] + 2) & (ep < fan_on - 2)
    th0 = float(np.median(ang[rest]))

    def pred(tau, n, d):
        x = np.tan(np.radians(np.clip(ema(ang, ep, tau) - th0, 0, 89))) ** n
        idx = np.searchsorted(ep + d, ve, side="right") - 1
        return x[np.clip(idx, 0, None)]

    scored = (ve > fan_on - 2) & (ve < ep[-1] - 0.5)
    mid = np.median(ve[scored])
    halves = {"A": scored & (ve < mid - 1), "B": scored & (ve > mid + 1)}   # 1 s buffer
    grid = [(tau, n, d) for tau in (0, .05, .1, .2, .3, .5)
            for n in (.45, .5, .55) for d in np.round(np.arange(0, .61, .05), 2)]
    best = {}
    for g in grid:
        p = pred(*g)
        for h, m in halves.items():
            K = np.sum(p[m] * vv[m]) / np.sum(p[m] ** 2)
            mse = np.mean((K * p[m] - vv[m]) ** 2)
            if h not in best or mse < best[h][1]:
                best[h] = ((*g, K), mse)
    print(f"{name}: rest angle {th0:.3f} deg, fan on at {fan_on - t0:.1f} s")
    for tr, te in (("A", "B"), ("B", "A")):
        (tau, n, d, K), mse = best[tr]
        m = halves[te]
        test = np.mean((K * pred(tau, n, d)[m] - vv[m]) ** 2)
        print(f"  fit on {tr}: tau {tau} s, n {n}, delay {d} s, K {K:.3f} (train MSE {mse:.3f})"
              f" -> held-out {te} MSE {test:.3f}")

    # chosen live model: physics exponent, light filter, fitted on whole run (report numbers)
    tau, n, d = 0.2, 0.5, 0.2
    p = pred(tau, n, d)
    K = np.sum(p[scored] * vv[scored]) / np.sum(p[scored] ** 2)
    est = K * p
    err = est - vv
    print(f"  chosen tau {tau} n {n} delay {d}: K {K:.3f}, MSE {np.mean(err[scored]**2):.3f},"
          f" bias {np.mean(err[scored]):+.3f}, sd {np.std(err[scored]):.3f}")
    # current collector: K-scaled speed, trailing 1 s mean, no delay
    tt = ep - ep[0]
    vr = K * np.sqrt(np.tan(np.radians(np.clip(ang - th0, 0, 89))))
    cs = np.concatenate([[0], np.cumsum(vr)])
    lo = np.searchsorted(tt, tt - 1.0, side="right")
    vm = (cs[1:] - cs[lo]) / (np.arange(1, len(tt) + 1) - lo)
    idx = np.searchsorted(ep, ve, side="right") - 1
    print(f"  current 1 s rolling mean (same K): MSE {np.mean((vm[idx][scored] - vv[scored])**2):.3f}")

    # --- plot 1: time series
    tv = ve - t0
    fig, ax = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    ax[0].plot(tv, vv, "k", lw=1.4, label="tunnel (VDAS, 4 Hz)")
    ax[0].plot(tv[scored], est[scored], color="tab:blue", lw=1,
               label=f"pendulum, live sim (K {K:.2f}, EMA {tau} s, delay {d} s)")
    ax[0].set_ylabel("speed (m/s)"); ax[0].legend(loc="lower right"); ax[0].grid(alpha=.3)
    ax[0].set_title(f"{tag}: pendulum vs tunnel, MSE {np.mean(err[scored]**2):.3f} (m/s)^2")
    ax[1].plot(tv[scored], err[scored], color="tab:red", lw=.8)
    ax[1].axhline(0, color="k", lw=.6); ax[1].set_ylabel("error (m/s)"); ax[1].set_xlabel("time (s)")
    ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, f"{tag}_01_pendulum-vs-tunnel.png"), dpi=130)

    # --- plot 2: calibration curve + error by speed
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    x = p[scored]
    ax[0].plot(x, vv[scored], ".", ms=3, alpha=.5, label="tunnel samples")
    xs = np.linspace(0, x.max(), 50)
    ax[0].plot(xs, K * xs, "r", label=f"v = {K:.2f}·√tan θ")
    ax[0].set_xlabel("√tan(θ − θ_rest)"); ax[0].set_ylabel("tunnel speed (m/s)"); ax[0].legend(); ax[0].grid(alpha=.3)
    bins = np.arange(0, 13, 1.0)
    c = np.digitize(vv[scored], bins)
    for i in np.unique(c):
        e = err[scored][c == i]
        if len(e) >= 5:
            ax[1].errorbar(bins[i - 1] + .5, e.mean(), e.std(), fmt="o", color="tab:blue", capsize=3)
            ax[1].text(bins[i - 1] + .5, e.mean() + e.std() + .05, str(len(e)), ha="center", fontsize=7)
    ax[1].axhline(0, color="k", lw=.6); ax[1].set_xlabel("tunnel speed (m/s), 1 m/s bins")
    ax[1].set_ylabel("error mean ± sd (m/s), n above"); ax[1].grid(alpha=.3)
    fig.suptitle(f"{tag}: calibration curve and error by speed")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, f"{tag}_02_calibration-curve.png"), dpi=130)

    # --- plot 3: ball
    bt = P["epoch"] - t0
    seen = ~np.isnan(P["ball_y"])
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(tv, vv, "k", lw=1, label="tunnel speed (m/s)")
    ax2 = ax.twinx()
    ax2.plot(bt[seen], P["ball_height_mm"][seen], ".", ms=2, color="tab:orange", label="ball height (mm)")
    ax.fill_between(bt, 0, 12.5, where=~seen, color="grey", alpha=.15, step="mid", label="ball not detected")
    ax.set_ylim(0, 12.5); ax.set_xlabel("time (s)"); ax.set_ylabel("tunnel speed (m/s)")
    ax2.set_ylabel("ball height above base tag (mm)", color="tab:orange")
    ax.set_title(f"{tag}: ball detected in {100 * seen.mean():.0f}% of frames")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, f"{tag}_03_ball-detection.png"), dpi=130)
    print(f"  ball seen {100 * seen.mean():.1f}% of frames; plots in {a.out}/{tag}_0[1-3]_*.png")


if __name__ == "__main__":
    main()
