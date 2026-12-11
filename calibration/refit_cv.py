#!/usr/bin/env python3
"""
Refit the pendulum calibration on ALL tunnel runs and compare models on held-out data.

Scoring is simulated the way the logger scores the live stream: each tunnel (VDAS) sample takes the
newest Pi value at that moment on the laptop clock. The Pi value is the 1 s rolling mean of the
angle (as collect_data.py streams), plus an optional extra delay, put through the model.

Models (x = sqrt(tan|angle|)):
  K        v = K x                              (current Pi model, 1 parameter)
  K,n      v = K tan^n                          (free exponent)
  tan0     v = K sqrt(max(tan - t0, 0))         (a threshold: pendulum needs some tilt before flow shows)
  hinge    v = K x - b1 max(x1 - x, 0) - b2 max(x2 - x, 0)   (low-end correction, high end stays K x)

Validation (nothing is fitted on the data it is scored on):
  1. leave-one-session-out: fit on one run, test on the other;
  2. blocked folds: each run cut into 20 s blocks, blocks dealt into 5 folds at random, 2 s buffers
     around every test block dropped from training; repeated over many seeds.
Scores: all samples, the graded range (tunnel 2-10.5 m/s) and the low band (tunnel 2-4 m/s).

    py -3.10 calibration/refit_cv.py data/cal1_20261210 data/cal2_20261211 [--seeds 30] [--tag 2026-12-11]
"""
import argparse, os, sys
import numpy as np
from scipy.optimize import least_squares
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyse_run as A  # noqa: E402  (load(): Pi rows on the laptop clock + VDAS)

AVG_S = 1.0
DELAYS = (0.0, 0.1, 0.2, 0.3)
BLOCK_S, BUFFER_S, FOLDS = 20.0, 2.0, 5


def prepare(run_dir):
    """Per VDAS sample: tunnel speed, run time, and the streamed 1 s mean angle for each delay."""
    P, ve, vv, name = A.load(run_dir)
    ok = (P["src"] == "line") & np.isfinite(P["angle_deg"])
    ep, ang = P["epoch"][ok], P["angle_deg"][ok]
    fan_on = ve[np.argmax(vv > 1.5)]
    rest = (ep > ep[0] + 2) & (ep < fan_on - 2)
    ang = ang - np.median(ang[rest])
    cs = np.r_[0.0, np.cumsum(ang)]
    out = {"name": name, "v": vv, "t": ve - ve[0], "ang": {}}
    keep = (ve > ep[0] + AVG_S + 0.5) & (ve < ep[-1])
    for d in DELAYS:
        i = np.searchsorted(ep, ve - d, side="right") - 1          # newest frame at time t - d
        i = np.clip(i, 0, len(ep) - 1)
        j = np.searchsorted(ep, ep[i] - AVG_S, side="right")       # frames within the last 1 s
        out["ang"][d] = np.abs((cs[i + 1] - cs[j]) / np.maximum(i + 1 - j, 1))
    for k in ("v", "t"):
        out[k] = out[k][keep]
    out["ang"] = {d: a[keep] for d, a in out["ang"].items()}
    return out


def tanr(a):
    return np.tan(np.radians(np.minimum(a, 89.0)))


MODELS = {
    "K":     (np.array([7.4]),            lambda p, a: p[0] * np.sqrt(tanr(a))),
    "K,n":   (np.array([7.4, 0.5]),       lambda p, a: p[0] * tanr(a) ** p[1]),
    "tan0":  (np.array([7.4, 0.0]),       lambda p, a: p[0] * np.sqrt(np.maximum(tanr(a) - p[1], 0))),
    "hinge": (np.array([7.4, 0.0, 0.0]),  lambda p, a: np.maximum(
        p[0] * np.sqrt(tanr(a)) - p[1] * np.maximum(X1 - np.sqrt(tanr(a)), 0)
        - p[2] * np.maximum(X2 - np.sqrt(tanr(a)), 0), 0)),
}
X1, X2 = 3.5 / 7.4, 5.0 / 7.4        # hinge knots: where K 7.40 puts 3.5 and 5 m/s


def fit(model, runs, masks):
    """Fit params + delay on the masked samples of the runs; returns (params, delay)."""
    p0, f = MODELS[model]
    best = None
    for d in DELAYS:
        a = np.concatenate([r["ang"][d][m] for r, m in zip(runs, masks)])
        v = np.concatenate([r["v"][m] for r, m in zip(runs, masks)])
        res = least_squares(lambda p: f(p, a) - v, p0)
        mse = np.mean(res.fun ** 2)
        if best is None or mse < best[0]:
            best = (mse, res.x, d)
    return best[1], best[2]


def score(model, p, d, runs, masks):
    f = MODELS[model][1]
    pred = np.concatenate([f(p, r["ang"][d][m]) for r, m in zip(runs, masks)])
    v = np.concatenate([r["v"][m] for r, m in zip(runs, masks)])
    e2 = (pred - v) ** 2
    g = (v >= 2) & (v <= 10.5)
    lo = (v >= 2) & (v < 4)
    return {"all": e2.mean(), "graded": e2[g].mean() if g.any() else np.nan,
            "low": e2[lo].mean() if lo.any() else np.nan, "n_low": int(lo.sum()),
            "_pred": pred, "_v": v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--tag", default="2026-12-11")
    ap.add_argument("--out", default="plots")
    a = ap.parse_args()
    runs = [prepare(r) for r in a.runs]
    for r in runs:
        print(f"{r['name']}: {len(r['v'])} tunnel samples, {np.sum((r['v'] >= 2) & (r['v'] < 4)) / 4:.0f} s at 2-4 m/s")

    # ---- whole-data fits (for reference; NOT a test score)
    print("\nfit on everything (reference only):")
    full = {}
    for m in MODELS:
        p, d = fit(m, runs, [np.ones(len(r["v"]), bool) for r in runs])
        full[m] = (p, d)
        print(f"  {m:6s} params {np.round(p, 4)}  delay {d}")

    # ---- 1. leave-one-session-out
    print("\nleave-one-session-out (fit on one run, score the other):  MSE all / graded 2-10.5 / low 2-4")
    loso = {m: [] for m in MODELS}
    for k, test in enumerate(runs):
        train = [r for i, r in enumerate(runs) if i != k]
        for m in MODELS:
            p, d = fit(m, train, [np.ones(len(r["v"]), bool) for r in train])
            s = score(m, p, d, [test], [np.ones(len(test["v"]), bool)])
            loso[m].append(s)
            print(f"  test {test['name'][:4]}  {m:6s} {s['all']:.3f} / {s['graded']:.3f} / {s['low']:.3f}"
                  f"   (params {np.round(p, 3)}, delay {d})")

    # ---- 2. blocked folds over seeds
    res = {m: {"all": [], "graded": [], "low": []} for m in MODELS}
    for seed in range(a.seeds):
        rng = np.random.default_rng(seed)
        fold_of = [rng.integers(0, FOLDS, int(r["t"][-1] // BLOCK_S) + 1)[(r["t"] // BLOCK_S).astype(int)]
                   for r in runs]
        preds = {m: [] for m in MODELS}
        for fo in range(FOLDS):
            test_m = [fi == fo for fi in fold_of]
            train_m = []
            for r, tm in zip(runs, test_m):
                tt = r["t"][tm]
                near = np.zeros(len(r["t"]), bool)
                if len(tt):
                    idx = np.searchsorted(tt, r["t"])
                    lo_ = np.abs(r["t"] - tt[np.clip(idx - 1, 0, len(tt) - 1)])
                    hi_ = np.abs(tt[np.clip(idx, 0, len(tt) - 1)] - r["t"])
                    near = np.minimum(lo_, hi_) <= BUFFER_S
                train_m.append(~tm & ~near)
            for m in MODELS:
                p, d = fit(m, runs, train_m)
                s = score(m, p, d, runs, test_m)
                preds[m].append((s["_pred"], s["_v"]))
        for m in MODELS:
            pr = np.concatenate([x[0] for x in preds[m]]); v = np.concatenate([x[1] for x in preds[m]])
            e2 = (pr - v) ** 2; g = (v >= 2) & (v <= 10.5); lo = (v >= 2) & (v < 4)
            res[m]["all"].append(e2.mean()); res[m]["graded"].append(e2[g].mean()); res[m]["low"].append(e2[lo].mean())
    print(f"\nblocked {FOLDS}-fold, {BLOCK_S:g} s blocks, {BUFFER_S:g} s buffers, {a.seeds} seeds:  "
          "held-out MSE mean (sd over seeds)")
    print(f"  {'model':6s} {'all':>15s} {'graded 2-10.5':>15s} {'low 2-4':>15s}")
    for m in MODELS:
        print(f"  {m:6s} " + " ".join(f"{np.mean(res[m][k]):7.3f} ({np.std(res[m][k]):.3f})" for k in ("all", "graded", "low")))
    wins = np.mean(np.array(res["hinge"]["graded"]) < np.array(res["K"]["graded"]))
    print(f"  hinge beats K on graded MSE in {100 * wins:.0f}% of seeds")

    # ---- plot
    os.makedirs(a.out, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    colors = ["#2a6f97", "#d1495b", "#3a7d44", "#8e6c8a"]
    for r, c in zip(runs, colors):
        steady = np.array([np.ptp(r["v"][np.abs(r["t"] - t) <= 2]) <= 0.6 for t in r["t"]])
        ax[0].scatter(r["ang"][0.0][steady], r["v"][steady], s=6, color=c, alpha=.5, label=r["name"][:4] + " (steady)")
    th = np.linspace(0.05, 70, 400)
    for m, ls in (("K", "-"), ("hinge", "--"), ("K,n", ":")):
        p, d = full[m]
        ax[0].plot(th, MODELS[m][1](p, th), ls, color="#333", lw=1.4, label=f"{m} fit (all data)")
    ax[0].set_xlabel("1 s mean pendulum angle, deg"); ax[0].set_ylabel("tunnel speed, m/s")
    ax[0].set_title("Calibration models vs steady tunnel points"); ax[0].legend(frameon=False, fontsize=8)
    ms = list(MODELS); xs = np.arange(len(ms)); w = 0.25
    for k, (key, c) in enumerate((("all", "#888"), ("graded", "#2a6f97"), ("low", "#d1495b"))):
        mu = [np.mean(res[m][key]) for m in ms]; sd = [np.std(res[m][key]) for m in ms]
        ax[1].bar(xs + (k - 1) * w, mu, w, yerr=sd, color=c, label={"all": "all", "graded": "graded 2-10.5",
                                                                      "low": "low 2-4"}[key], capsize=3)
    ax[1].set_xticks(xs, ms); ax[1].set_ylabel("held-out MSE, (m/s)^2")
    ax[1].set_title(f"Blocked CV, {a.seeds} seeds (error bar = sd over seeds)"); ax[1].legend(frameon=False)
    for x_ in ax:
        x_.spines[["top", "right"]].set_visible(False); x_.grid(alpha=.25)
    fig.tight_layout()
    path = os.path.join(a.out, f"{a.tag}_refit_01_cv.png")
    fig.savefig(path, dpi=130)
    print("plot:", path)


if __name__ == "__main__":
    main()
