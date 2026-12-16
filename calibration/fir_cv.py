#!/usr/bin/env python3
"""
Can a filter LEARNED from the data use the reference's lag better than the EMA 0.3 s?

The tunnel reference (VDAS, 4 Hz) lags the real air by ~0.3 s, so the stream may lag too and use
that time for smoothing. Instead of guessing the filter (mean / EMA / Kalman, all tried in
refit_cv.py), fit it: a causal FIR (Wiener) filter on x = sqrt(tan|theta|) over the last HIST_S:
    v(t) = sum_j w_j * B_j(lag) applied to x(t - lag)      (B_j = smooth bumps over 0..HIST_S)
i.e. v(t) = sum_k h_k x(t - k dt) with the kernel h built from N_BASIS raised-cosine bumps, so only
N_BASIS weights are fitted (least squares) - the kernel can take any smooth shape: short, long,
delayed, with overshoot (lead). K is folded into h (sum h_k = K for a steady wind).
Same validation as refit_cv.py / hysteresis_cv.py (blocked 5-fold CV over seeds + leave-one-session-out),
scored like the logger. Compared with the EMA 0.3 s + K model the Pi streams now.

    py -3.10 calibration/fir_cv.py data/cal1_20261210 data/cal2_20261211 data/low1_20261216 [--seeds 30]
"""
import argparse, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyse_run as A      # noqa: E402
import refit_cv as R         # noqa: E402
import hysteresis_cv as H    # noqa: E402  (folds)

DT = 0.025                   # kernel resolution, s (frames are ~12 ms apart)
HIST_S = 1.5                 # how far back the filter looks
N_BASIS = 8


def basis():
    lags = np.arange(0, HIST_S + 1e-9, DT)
    c = np.linspace(0, HIST_S, N_BASIS)            # bump centres
    w = c[1] - c[0]
    B = np.stack([np.where(np.abs(lags - ci) < w, 0.5 * (1 + np.cos(np.pi * (lags - ci) / w)), 0.0) for ci in c], 1)
    return lags, B                                  # B: (n_lags, N_BASIS), bumps sum to 1 at every lag


def prepare(run_dir):
    P, ve, vv, name = A.load(run_dir)
    ok = (P["src"] == "line") & np.isfinite(P["angle_deg"])
    ep, ang = P["epoch"][ok], P["angle_deg"][ok]
    fan_on = ve[np.argmax(vv > 1.5)]
    ang = ang - np.median(ang[(ep > ep[0] + 2) & (ep < fan_on - 2)])
    keep = (ve > ep[0] + 2.0 + HIST_S) & (ve < ep[-1])
    ve, vv = ve[keep], vv[keep]
    x = np.sqrt(R.tanr(np.abs(ang)))
    lags, B = basis()
    # x at each (VDAS time - lag), newest frame at or before it (causal; what the Pi would hold)
    idx = np.clip(np.searchsorted(ep, ve[:, None] - lags[None, :], side="right") - 1, 0, len(ep) - 1)
    X = x[idx] @ B                                  # (n_vdas, N_BASIS)
    u_ema = R.tanr(np.abs(R.ema(ep, ang, 0.3)))
    i0 = np.clip(np.searchsorted(ep, ve, side="right") - 1, 0, len(ep) - 1)
    r = {"name": name[:4], "v": vv, "t": ve - ve[0], "X": X, "xema": np.sqrt(u_ema[i0])}
    r["trans"] = np.array([np.ptp(vv[np.abs(ve - t) <= 2]) > 0.6 for t in ve])
    return r


def cat(runs, masks, key):
    return np.concatenate([r[key][m] for r, m in zip(runs, masks)])


def fit(model, runs, masks):
    v = cat(runs, masks, "v")
    if model == "EMA 0.3 + K":
        x = cat(runs, masks, "xema")
        return np.array([x @ v / (x @ x)])
    return np.linalg.lstsq(cat(runs, masks, "X"), v, rcond=None)[0]


def predict(model, p, runs, masks):
    return (cat(runs, masks, "xema") * p[0]) if model == "EMA 0.3 + K" else cat(runs, masks, "X") @ p


def blocked_cv(model, runs, seeds):
    out = {k: [] for k in ("all", "graded", "low", "trans")}
    for seed in range(seeds):
        E, V, T = [], [], []
        for train_m, test_m in H.folds(runs, seed):
            p = fit(model, runs, train_m)
            v = cat(runs, test_m, "v")
            E.append(predict(model, p, runs, test_m) - v); V.append(v); T.append(cat(runs, test_m, "trans"))
        m = R.metrics(np.concatenate(E), np.concatenate(V), np.concatenate(T))
        for k in out:
            out[k].append(m[k])
    return {k: np.array(x) for k, x in out.items()}


def loso(model, runs):
    res = []
    for k, test in enumerate(runs):
        train = [r for i, r in enumerate(runs) if i != k]
        p = fit(model, train, [np.ones(len(r["v"]), bool) for r in train])
        one = [np.ones(len(test["v"]), bool)]
        res.append(R.metrics(predict(model, p, [test], one) - test["v"], test["v"], test["trans"])["graded"])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--tag", default="2026-12-16")
    ap.add_argument("--out", default="plots")
    a = ap.parse_args()
    runs = [prepare(r) for r in a.runs]
    models = ("EMA 0.3 + K", "learned FIR")
    print(f"held-out MSE, mean(sd) over {a.seeds} seeds; FIR: {N_BASIS} bumps over {HIST_S} s\n" + R.HEAD)
    res = {m: (blocked_cv(m, runs, a.seeds), loso(m, runs)) for m in models}
    for m in models:
        print(R.row(m, *res[m]))
    b = res[models[1]][0]["graded"] < res[models[0]][0]["graded"]
    print(f"  learned FIR better on graded in {100 * b.mean():.0f}% of seeds")

    # kernels fitted on each session-out set + all data, as the filter's impulse response
    lags, B = basis()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    allm = [np.ones(len(r["v"]), bool) for r in runs]
    h = B @ fit("learned FIR", runs, allm)
    ax.plot(lags, h / h.sum(), "k-", lw=2, label=f"learned FIR, all runs (sum = K = {h.sum():.2f})")
    for k, test in enumerate(runs):
        train = [r for i, r in enumerate(runs) if i != k]
        hk = B @ fit("learned FIR", train, [np.ones(len(r["v"]), bool) for r in train])
        ax.plot(lags, hk / hk.sum(), lw=1, alpha=.7, label=f"fitted without {test['name']}")
    ema_w = np.exp(-lags / 0.3); ema_w /= ema_w.sum()
    ax.plot(lags, ema_w, "--", color="#d1495b", lw=1.5, label="EMA 0.3 s (Pi now)")
    gd = (lags * h).sum() / h.sum()
    ax.axvline(gd, color="k", ls=":", lw=1); ax.text(gd + .02, ax.get_ylim()[1] * .9, f"mean delay {gd:.2f} s", fontsize=8)
    ax.set_xlabel("how far back (s)"); ax.set_ylabel("weight (normalised)")
    ax.set_title("Filter learned from the tunnel data vs the EMA")
    ax.legend(frameon=False, fontsize=8); ax.grid(alpha=.25); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = os.path.join(a.out, f"{a.tag}_fir_01_learned-kernel.png")
    fig.savefig(path, dpi=130)
    print(f"EMA 0.3 mean delay 0.30 s; learned FIR mean delay {gd:.2f} s\nplot: {path}")


if __name__ == "__main__":
    main()
