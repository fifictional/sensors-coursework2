#!/usr/bin/env python3
"""
Fit the streamed uncertainty (2nd field) so it predicts the sd of our error vs the tunnel reference.

Replays a run through the live stream (1 s mean of angle -> speed, K_CALIBRATED, rest angle as
zero), pairs each reference sample with the newest Pi value (as the logger does), then fits
    sigma^2 = floor^2 + vdas_quant(v)^2 + (b * window_sd)^2 [+ (c * |slope|)^2]
by Gaussian max likelihood. Fits on one half and tests on the other (blocked, 1 s buffer).
A well-calibrated sigma gives sd(e/sigma) ~ 1, ~68 % of |e| < sigma, ~95 % < 2 sigma.

    py -3.10 calibration/fit_uncertainty.py data/cal1_20261210 [--tag 2026-12-10_cal1]

Writes plots/<tag>_04_uncertainty.png and prints the numbers.
"""
import argparse, os, sys
import numpy as np
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from analyse_run import load
import wind_model

vq = np.vectorize(wind_model.vdas_quant_sd)


def replay(P, ve, vv, avg_s=1.0):
    ok = (P["src"] == "line") & ~np.isnan(P["angle_deg"])
    ep, ang = P["epoch"][ok], P["angle_deg"][ok]
    fan_on = ve[np.argmax(vv > 1.5)]
    th0 = np.median(ang[(ep > ep[0] + 2) & (ep < fan_on - 2)])
    spd = lambda a: wind_model.K_CALIBRATED * np.sqrt(np.tan(np.radians(np.clip(a, 0, 89))))
    vr = spd(ang - th0)
    lo = np.searchsorted(ep, ep - avg_s, side="right")
    vm = np.array([spd(np.mean(ang[l:i + 1]) - th0) for i, l in enumerate(lo)])
    sd = np.array([vr[l:i + 1].std(ddof=1) if i > l else 0.0 for i, l in enumerate(lo)])
    slope = np.abs(vm - vm[lo]) / np.maximum(ep - ep[lo], 0.2)
    idx = np.searchsorted(ep, ve, side="right") - 1
    sc = (ve > fan_on - 2) & (ve < ep[-1] - 0.5) & (idx >= 0)
    i = idx[sc]
    return ve[sc], vv[sc], vm[i], sd[i], slope[i]


def sigma(p, v, s, sl):
    return np.sqrt(p[0] ** 2 + vq(v) ** 2 + (p[1] * s) ** 2 + (p[2] * sl) ** 2)


def stats(e, S):
    z = e / S
    return dict(sdz=z.std(), c1=np.mean(abs(z) < 1), c2=np.mean(abs(z) < 2), mean_sig=S.mean(),
                corr=np.corrcoef(abs(e), S)[0, 1])


def fmt(d):
    return (f"sd(e/sigma) {d['sdz']:.2f}, |e|<1sig {100*d['c1']:.0f}%, |e|<2sig {100*d['c2']:.0f}%,"
            f" mean sigma {d['mean_sig']:.3f}, corr(|e|,sigma) {d['corr']:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", default="plots")
    a = ap.parse_args()
    tag = a.tag or os.path.basename(os.path.normpath(a.run_dir))
    t, ref, v, s, sl = replay(*load(a.run_dir)[:3])
    e = v - ref
    print(f"{len(e)} reference samples, stream MSE {np.mean(e**2):.3f}, bias {e.mean():+.3f}")
    print("old field (window sd):", fmt(stats(e, np.maximum(s, 1e-3))))

    def fit(m, use_slope):
        nll = lambda p: np.sum(np.log(sigma(np.abs(p) * [1, 1, use_slope], v[m], s[m], sl[m]))
                               + 0.5 * (e[m] / sigma(np.abs(p) * [1, 1, use_slope], v[m], s[m], sl[m])) ** 2)
        return np.abs(minimize(nll, [.1, 1, .2], method="Nelder-Mead").x) * [1, 1, use_slope]

    mid = np.median(t)
    H = {"A": t < mid - 1, "B": t > mid + 1}
    for use_slope in (1, 0):
        print(f"model {'with' if use_slope else 'without'} slope term:")
        for tr, te in (("A", "B"), ("B", "A")):
            p = fit(H[tr], use_slope)
            print(f"  fit {tr} (floor {p[0]:.3f}, b {p[1]:.2f}, c {p[2]:.3f}) -> test {te}: "
                  + fmt(stats(e[H[te]], sigma(p, v[H[te]], s[H[te]], sl[H[te]]))))
        p = fit(np.ones_like(e, bool), use_slope)
        print(f"  whole run: floor {p[0]:.3f}, b {p[1]:.2f}, c {p[2]:.3f}")

    S = np.array([wind_model.speed_uncertainty(vi, si) for vi, si in zip(v, s)])
    st = stats(e, S)
    print(f"wind_model.speed_uncertainty (floor {wind_model.UNC_FLOOR}, b {wind_model.UNC_WINDOW_GAIN}):", fmt(st))

    # --- plot: error with the +-1/2 sigma band over time, and coverage by speed
    tv = t - t[0]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [2.2, 1]})
    ax[0].fill_between(tv, -2 * S, 2 * S, color="tab:blue", alpha=.15, step="mid", label="±2σ (streamed)")
    ax[0].fill_between(tv, -S, S, color="tab:blue", alpha=.3, step="mid", label="±1σ (streamed)")
    ax[0].plot(tv, e, color="tab:red", lw=.9, label="error (ours − tunnel)")
    ax[0].plot(tv, s, color="k", lw=.7, ls=":", label="old field (window sd)")
    ax[0].axhline(0, color="k", lw=.5)
    ax[0].set_xlabel("time since fan on (s)"); ax[0].set_ylabel("m/s"); ax[0].grid(alpha=.3)
    ax[0].legend(loc="lower left", fontsize=8, ncol=2)
    ax[0].set_title(f"error inside ±1σ {100*st['c1']:.0f}%, ±2σ {100*st['c2']:.0f}% (ideal 68 / 95)")
    bands = [(0, 5), (5, 8), (8, 10), (10, 13)]
    lab, rms, msig = [], [], []
    for lo_, hi in bands:
        m = (v >= lo_) & (v < hi)
        if m.sum() >= 5:
            lab.append(f"{lo_}-{hi}\nn={m.sum()}"); rms.append(np.sqrt(np.mean(e[m] ** 2)))
            msig.append(np.sqrt(np.mean(S[m] ** 2)))
    x = np.arange(len(lab))
    ax[1].bar(x - .2, rms, .4, color="tab:red", label="RMS error")
    ax[1].bar(x + .2, msig, .4, color="tab:blue", label="RMS streamed σ")
    ax[1].set_xticks(x, lab, fontsize=8); ax[1].set_xlabel("our speed (m/s)")
    ax[1].set_ylabel("m/s"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3, axis="y")
    ax[1].set_title("predicted vs actual error size")
    fig.suptitle(f"{tag}: streamed uncertainty vs actual error")
    fig.tight_layout()
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, f"{tag}_04_uncertainty.png")
    fig.savefig(out, dpi=130)
    print(f"plot: {out}")


if __name__ == "__main__":
    main()
