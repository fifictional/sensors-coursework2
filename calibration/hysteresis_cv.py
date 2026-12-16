#!/usr/bin/env python3
"""
Direction-aware (hysteresis) pendulum model vs the current K model and the lookup, scored on held-out data.

Why: pivot friction holds the pendulum inside a band around its true equilibrium angle. Moving up, it is
held LOW (reads slow); moving down, it is held HIGH (reads fast). With friction torque tau_f:
    tan(theta) = c v^2 / (m g)  -/+  tau_f / (m g L cos theta)        (- rising, + falling)
so in tan units the band half-width b is about constant, and the speed error it causes, about
K^2 b / (2 v), is largest at low speed (seen in low1: K 8.0 up vs 5.6 down at 2-3 m/s).

Model (causal, frame by frame on the filtered angle; the same EMA 0.3 s the Pi streams):
    u = tan|theta_f|
    z = clip(z_prev, u - r, u + r)        play operator: z only moves once u has pushed it r away
    h = (u - z) / r  in [-1, 1]           +1 = has been rising, -1 = has been falling
    v = K sqrt(max(u + b h, 0))           (Khyst)   or the monotone lookup in sqrt(max(u + b h, 0)) (lookuphyst)
b and r: grid, picked inside each training fold; K / lookup: linear least squares on the training fold.
Validation = refit_cv.py's: blocked 5-fold CV (20 s blocks, 2 s buffers) over seeds + leave-one-session-out,
scored like the logger (each 4 Hz VDAS sample vs the newest Pi value). Delay 0 (best everywhere in refit_cv).

    py -3.10 calibration/hysteresis_cv.py data/cal1_20261210 data/cal2_20261211 data/low1_20261216 [--seeds 30]
"""
import argparse, os, sys
import numpy as np
from scipy.optimize import lsq_linear
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyse_run as A  # noqa: E402
import refit_cv as R     # noqa: E402  (ema, lookup_basis, metrics, CV constants)

EMA_S = 0.3
R_GRID = (0.005, 0.02, 0.05, 0.1, 0.15)            # play-operator switching width, tan units
B_GRID = tuple(np.round(np.arange(0.0, 0.121, 0.01), 3))   # friction band half-width, tan units
MODELS = ("K", "lookup", "Khyst", "lookuphyst")


def play(u, r):
    z = np.empty_like(u); z[0] = u[0]
    for n in range(1, len(u)):
        z[n] = min(max(z[n - 1], u[n] - r), u[n] + r)
    return (u - z) / r


def prepare(run_dir):
    P, ve, vv, name = A.load(run_dir)
    ok = (P["src"] == "line") & np.isfinite(P["angle_deg"])
    ep, ang = P["epoch"][ok], P["angle_deg"][ok]
    fan_on = ve[np.argmax(vv > 1.5)]
    rest = (ep > ep[0] + 2) & (ep < fan_on - 2)
    ang = ang - np.median(ang[rest])
    keep = (ve > ep[0] + 2.0) & (ve < ep[-1])
    ve, vv = ve[keep], vv[keep]
    u = R.tanr(np.abs(R.ema(ep, ang, EMA_S)))
    i = np.clip(np.searchsorted(ep, ve, side="right") - 1, 0, len(ep) - 1)   # newest Pi value
    r = {"name": name[:4], "v": vv, "t": ve - ve[0], "u": u[i],
         "h": {rr: play(u, rr)[i] for rr in R_GRID}}
    r["trans"] = np.array([np.ptp(vv[np.abs(ve - t) <= 2]) > 0.6 for t in ve])
    return r


def design(model, u, h, b):
    x = np.sqrt(np.maximum(u + (b * h if model.endswith("hyst") else 0.0), 0.0))
    return x[:, None] if model.startswith("K") else R.lookup_basis(x)


def cat(runs, masks, key, rr=None):
    return np.concatenate([(r[key] if rr is None else r[key][rr])[m] for r, m in zip(runs, masks)])


def fit(model, runs, masks):
    v = cat(runs, masks, "v"); u = cat(runs, masks, "u")
    grid = [(rr, b) for rr in R_GRID for b in B_GRID] if model.endswith("hyst") else [(R_GRID[0], 0.0)]
    best = None
    for rr, b in grid:
        X = design(model, u, cat(runs, masks, "h", rr), b)
        p = lsq_linear(X, v, bounds=(0, np.inf)).x
        mse = np.mean((X @ p - v) ** 2)
        if best is None or mse < best[0]:
            best = (mse, p, rr, b)
    return best[1:]


def predict(model, fitted, runs, masks):
    p, rr, b = fitted
    return design(model, cat(runs, masks, "u"), cat(runs, masks, "h", rr), b) @ p


def score(model, fitted, runs, masks):
    v = cat(runs, masks, "v")
    return predict(model, fitted, runs, masks) - v, v, cat(runs, masks, "trans")


def folds(runs, seed):
    rng = np.random.default_rng(seed)
    fold_of = [rng.integers(0, R.FOLDS, int(r["t"][-1] // R.BLOCK_S) + 1)[(r["t"] // R.BLOCK_S).astype(int)]
               for r in runs]
    for fo in range(R.FOLDS):
        test_m, train_m = [fi == fo for fi in fold_of], []
        for r, tm in zip(runs, test_m):
            tt = r["t"][tm]
            near = np.zeros(len(r["t"]), bool)
            if len(tt):
                idx = np.searchsorted(tt, r["t"])
                near = np.minimum(np.abs(r["t"] - tt[np.clip(idx - 1, 0, len(tt) - 1)]),
                                  np.abs(tt[np.clip(idx, 0, len(tt) - 1)] - r["t"])) <= R.BUFFER_S
            train_m.append(~tm & ~near)
        yield train_m, test_m


def blocked_cv(model, runs, seeds):
    out, picks = {k: [] for k in ("all", "graded", "low", "trans")}, []
    for seed in range(seeds):
        E, V, T = [], [], []
        for train_m, test_m in folds(runs, seed):
            f = fit(model, runs, train_m)
            picks.append((f[1], f[2]))
            e, v, tr = score(model, f, runs, test_m)
            E.append(e); V.append(v); T.append(tr)
        m = R.metrics(np.concatenate(E), np.concatenate(V), np.concatenate(T))
        for k in out:
            out[k].append(m[k])
    return {k: np.array(x) for k, x in out.items()}, picks


def loso(model, runs):
    res = []
    for k, test in enumerate(runs):
        train = [r for i, r in enumerate(runs) if i != k]
        f = fit(model, train, [np.ones(len(r["v"]), bool) for r in train])
        res.append(R.metrics(*score(model, f, [test], [np.ones(len(test["v"]), bool)]))["graded"])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--tag", default="2026-12-16")
    ap.add_argument("--out", default="plots")
    a = ap.parse_args()
    runs = [prepare(r) for r in a.runs]
    print(f"held-out MSE, mean(sd) over {a.seeds} seeds, blocked {R.FOLDS}-fold CV; filter EMA {EMA_S} s, delay 0\n"
          + R.HEAD)
    res = {}
    for m in MODELS:
        cv, picks = blocked_cv(m, runs, a.seeds)
        res[m] = (cv, loso(m, runs))
        line = R.row(m, *res[m])
        if m.endswith("hyst"):
            rs, bs = zip(*picks)
            line += f"   picked r median {np.median(rs):g}, b median {np.median(bs):g} (range {min(bs):g}-{max(bs):g})"
        print(line)
    for m in MODELS[1:]:
        print(f"  {m:10s} vs K: better on graded in {100 * np.mean(res[m][0]['graded'] < res['K'][0]['graded']):.0f}% "
              f"of seeds; low 2-4 better in {100 * np.mean(res[m][0]['low'] < res['K'][0]['low']):.0f}%")

    allm = [np.ones(len(r["v"]), bool) for r in runs]
    full = {m: fit(m, runs, allm) for m in MODELS}
    print("\nfit on everything (reference only, not a score):")
    for m, (p, rr, b) in full.items():
        print(f"  {m:10s} r {rr:g}  b {b:g}  " + (f"K {p[0]:.3f}" if m.startswith("K") else f"{len(p)} lookup params"))

    # ---- plot 1: held-out scores
    os.makedirs(a.out, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k_, (key, c) in enumerate((("graded", "#2a6f97"), ("low", "#d1495b"), ("trans", "#e09f3e"))):
        mu = [res[m][0][key].mean() for m in MODELS]; sd = [res[m][0][key].std() for m in MODELS]
        ax.bar(np.arange(len(MODELS)) + (k_ - 1) * 0.27, mu, 0.27, yerr=sd, color=c, capsize=2,
               label={"graded": "graded 2-10.5", "low": "low 2-4", "trans": "transients"}[key])
    ax.set_xticks(np.arange(len(MODELS)), MODELS); ax.set_ylabel("held-out MSE, (m/s)$^2$")
    ax.set_title(f"Direction-aware model vs K and lookup (blocked CV, {a.seeds} seeds, cal1+cal2+low1)")
    ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=.25, axis="y")
    fig.tight_layout(); p1 = os.path.join(a.out, f"{a.tag}_hyst_01_cv-scores.png"); fig.savefig(p1, dpi=130)

    # ---- plot 2: each run over time, tunnel vs K vs Khyst (models fitted on the OTHER runs: LOSO)
    fig, ax = plt.subplots(len(runs), 1, figsize=(13, 3.2 * len(runs)))
    for k, (test, axk) in enumerate(zip(runs, np.atleast_1d(ax))):
        train = [r for i, r in enumerate(runs) if i != k]
        tm = [np.ones(len(test["v"]), bool)]
        axk.plot(test["t"], test["v"], color="#333", lw=1.6, label="tunnel (VDAS)")
        for m, c in (("K", "#d1495b"), ("Khyst", "#2a6f97")):
            f = fit(m, train, [np.ones(len(r["v"]), bool) for r in train])
            pr = predict(m, f, [test], tm)
            g = (test["v"] >= 2) & (test["v"] <= 10.5)
            axk.plot(test["t"], pr, color=c, lw=1, label=f"{m} (graded MSE {np.mean((pr - test['v'])[g] ** 2):.3f})")
        axk.set_title(f"{test['name']}: models fitted on the other runs"); axk.set_ylabel("m/s")
        axk.legend(frameon=False, fontsize=8, ncol=3); axk.grid(alpha=.25); axk.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(ax)[-1].set_xlabel("time since logger start, s")
    fig.tight_layout(); p2 = os.path.join(a.out, f"{a.tag}_hyst_02_timeseries-loso.png"); fig.savefig(p2, dpi=120)

    # ---- plot 3: the hysteresis loop, tan(theta) vs v^2 coloured by direction state
    fig, ax = plt.subplots(figsize=(7, 5))
    rr = full["Khyst"][1]
    u, v, h = cat(runs, allm, "u"), cat(runs, allm, "v"), cat(runs, allm, "h", rr)
    s = (v > 1.5) & (v < 6)
    sc = ax.scatter(v[s] ** 2, u[s], c=h[s], cmap="coolwarm", s=5, vmin=-1, vmax=1)
    vv = np.linspace(1.5, 6, 100); K = full["K"][0][0]
    ax.plot(vv ** 2, (vv / K) ** 2, "k-", lw=1.2, label=f"K model, K={K:.2f}")
    p, _, b = full["Khyst"]
    for sgn, ls in ((1, "--"), (-1, ":")):
        ax.plot(vv ** 2, (vv / p[0]) ** 2 - sgn * b, "k" + ls, lw=1, label=f"Khyst, {'rising' if sgn > 0 else 'falling'}")
    fig.colorbar(sc, label="direction state h  (+1 rising, -1 falling)")
    ax.set_xlabel("tunnel speed$^2$, (m/s)$^2$"); ax.set_ylabel("tan(filtered angle)")
    ax.set_title("Low-speed hysteresis: rising points sit low, falling points high"); ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=.25)
    fig.tight_layout(); p3 = os.path.join(a.out, f"{a.tag}_hyst_03_loop.png"); fig.savefig(p3, dpi=130)
    print("plots:", p1, p2, p3, sep="\n  ")


if __name__ == "__main__":
    main()
