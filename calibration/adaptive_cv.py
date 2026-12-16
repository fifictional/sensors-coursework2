#!/usr/bin/env python3
"""
Adaptive (variable time-constant) EMA vs the fixed EMA 0.3 s, with the K model and the run-2 lookup.

Steady wind -> smooth hard (tau_s); a step -> follow fast (tau_f). The switch is driven by how far a
fast EMA has run away from the output:
    f  += (1 - e^(-dt/tau_f)) (angle - f)                  fast change detector
    d   = f - y
    tau = tau_f + (tau_s - tau_f) exp(-(d/c)^2)            c [deg]: how big a jump counts as a change
    y  += (1 - e^(-dt/tau)) (angle - y)                    output angle -> model -> speed
Fair comparison (as refit_cv stage 3): each family's setting is picked on the TRAINING folds only
(nested), model refitted there; scored on held-out blocks (blocked 5-fold CV over seeds) and
leave-one-session-out, like the logger.

    py -3.10 calibration/adaptive_cv.py data/cal1_20261210 data/cal2_20261211 data/low1_20261216 [--seeds 30]
"""
import argparse, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import analyse_run as A      # noqa: E402
import refit_cv as R         # noqa: E402
import hysteresis_cv as H    # noqa: E402  (folds)
import build_model as B      # noqa: E402  (fit / pred for K and lookup_tail)

EMA_GRID = [("ema", (tau,)) for tau in (0.2, 0.3, 0.5)]
ADA_GRID = [("ada", (ts, tf, c)) for ts in (0.3, 0.5, 0.8) for tf in (0.05, 0.1, 0.15) for c in (0.5, 1, 2, 4)]


def adaptive(ep, ang, ts, tf, c):
    y = np.empty_like(ang); y[0] = f = ang[0]
    dt = np.diff(ep, prepend=ep[0])
    kf = 1 - np.exp(-dt / tf)
    for n in range(1, len(ang)):
        f += kf[n] * (ang[n] - f)
        d = f - y[n - 1]
        tau = tf + (ts - tf) * np.exp(-(d / c) ** 2)
        y[n] = y[n - 1] + (1 - np.exp(-dt[n] / tau)) * (ang[n] - y[n - 1])
    return y


def prepare(run_dir):
    r = B.prepare(run_dir)
    i = np.clip(np.searchsorted(r["ep"], r["ve"], side="right") - 1, 0, len(r["ep"]) - 1)
    r["xf"], r["yf"] = {}, {}
    for cfg in EMA_GRID + ADA_GRID:
        y = R.ema(r["ep"], r["ang"], cfg[1][0]) if cfg[0] == "ema" else adaptive(r["ep"], r["ang"], *cfg[1])
        r["yf"][cfg] = y
        r["xf"][cfg] = np.sqrt(R.tanr(np.abs(y)))[i]
    return r


def xcat(runs, masks, cfg):
    return np.concatenate([r["xf"][cfg][m] for r, m in zip(runs, masks)])


def pick(model, grid, runs, masks):
    v = B.cat(runs, masks, "v")
    best = None
    for cfg in grid:
        x = xcat(runs, masks, cfg)
        p = B.fit(model, x, v)
        mse = np.mean((B.pred(model, p, x) - v) ** 2)
        if best is None or mse < best[0]:
            best = (mse, cfg, p)
    return best[1:]


def cv(model, grid, runs, seeds):
    out, picks = {k: [] for k in ("all", "graded", "low", "trans")}, []
    for seed in range(seeds):
        E, V, T = [], [], []
        for tr, te in H.folds(runs, seed):
            cfg, p = pick(model, grid, runs, tr)
            picks.append(cfg)
            v = B.cat(runs, te, "v")
            E.append(B.pred(model, p, xcat(runs, te, cfg)) - v); V.append(v); T.append(B.cat(runs, te, "trans"))
        m = R.metrics(np.concatenate(E), np.concatenate(V), np.concatenate(T))
        for k in out:
            out[k].append(m[k])
    return {k: np.array(x) for k, x in out.items()}, picks


def loso(model, grid, runs):
    res = []
    for k, te in enumerate(runs):
        tr = [r for i, r in enumerate(runs) if i != k]
        cfg, p = pick(model, grid, tr, [np.ones(len(r["v"]), bool) for r in tr])
        res.append(R.metrics(B.pred(model, p, te["xf"][cfg]) - te["v"], te["v"], te["trans"])["graded"])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--tag", default="2026-12-16")
    ap.add_argument("--out", default="plots")
    a = ap.parse_args()
    runs = [prepare(r) for r in a.runs]
    print(f"held-out MSE, mean(sd) over {a.seeds} seeds; setting picked on training folds only\n" + R.HEAD)
    res = {}
    for model in ("K", "lookup_tail"):
        for fam, grid in (("EMA", EMA_GRID), ("adaptive", ADA_GRID)):
            cvr, picks = cv(model, grid, runs, a.seeds)
            res[(model, fam)] = cvr
            vals, cnt = np.unique([str(c[1]) for c in picks], return_counts=True)
            top = sorted(zip(cnt, vals), reverse=True)[:3]
            print(R.row(f"{model} {fam}", cvr, loso(model, grid, runs)) + "   picked " + ", ".join(f"{v}x{c}" for c, v in top))
        b = res[(model, "adaptive")]["graded"] < res[(model, "EMA")]["graded"]
        t = res[(model, "adaptive")]["trans"] < res[(model, "EMA")]["trans"]
        print(f"  {model}: adaptive better on graded in {100 * b.mean():.0f}% of seeds, on transients in {100 * t.mean():.0f}%")

    # plot: the biggest steps of cal2, EMA 0.3 vs the adaptive setting picked on all data (lookup)
    allm = [np.ones(len(r["v"]), bool) for r in runs]
    cfg, p = pick("lookup_tail", ADA_GRID, runs, allm)
    pe = B.fit("lookup_tail", xcat(runs, allm, ("ema", (0.3,))), B.cat(runs, allm, "v"))
    r = runs[1]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    for axk, (t0, t1) in zip(ax, ((150, 175), (55, 100))):
        m = (r["t"] >= t0) & (r["t"] <= t1)
        axk.plot(r["t"][m], r["v"][m], color="#333", lw=1.6, label="tunnel (VDAS)")
        axk.plot(r["t"][m], B.pred("lookup_tail", pe, r["xf"][("ema", (0.3,))][m]), color="#d1495b", lw=1.1, label="EMA 0.3 s")
        axk.plot(r["t"][m], B.pred("lookup_tail", p, r["xf"][cfg][m]), color="#2a6f97", lw=1.1,
                 label=f"adaptive tau_s {cfg[1][0]}, tau_f {cfg[1][1]}, c {cfg[1][2]} deg")
        axk.set_xlabel("time since logger start, s"); axk.set_ylabel("m/s"); axk.grid(alpha=.25)
        axk.spines[["top", "right"]].set_visible(False)
    ax[0].legend(frameon=False, fontsize=8); ax[0].set_title("cal2: fast changes"); ax[1].set_title("cal2: plateaus")
    fig.tight_layout()
    path = os.path.join(a.out, f"{a.tag}_adaptive_01_steps.png")
    fig.savefig(path, dpi=130)
    print(f"setting picked on all data (lookup): {cfg}\nplot: {path}")


if __name__ == "__main__":
    main()
