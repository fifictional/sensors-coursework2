#!/usr/bin/env python3
"""
Build + validate the run-2 options of wind_model.py: lookup table, refitted sigma, still-air gate.

1. Lookup table, compared under refit_cv's validation (blocked 5-fold CV over seeds + leave-one-session-
   out, scored like the logger), on the EMA 0.3 s angle:
     K            v = K sqrt(tan)                         (refit; the Pi runs 7.40)
     lookup       monotone piecewise-linear in x = sqrt(tan) through refit_cv.KNOTS (to x 1.7)
     lookup_tail  the same through wind_model.LOOKUP_X (to x 1.45), above it the K slope
2. The DEPLOYED stack replayed frame by frame through wind_model.SpeedEstimator (the class the Pi runs),
   leave-one-session-out: every session is scored with a table fitted on the OTHER sessions only.
3. Sigma (floor, window gain, low-speed c) fitted by Gaussian max likelihood on those held-out errors;
   checked by nested leave-one-session-out (sigma fitted on two sessions' errors, coverage on the third).
4. Still-air gate: how often it fires in wind (should be ~never) and what it does to the MSE.
Prints the constants to paste into wind_model.py and writes plots/<tag>_model_0N_*.png.

    py -3.10 calibration/build_model.py data/cal1_20261210 data/cal2_20261211 data/low1_20261216 [--seeds 30]
"""
import argparse, os, sys
import numpy as np
from scipy.optimize import lsq_linear, minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import analyse_run as A      # noqa: E402
import refit_cv as R         # noqa: E402
import hysteresis_cv as H    # noqa: E402  (folds)
import wind_model as W       # noqa: E402

XT = np.array(W.LOOKUP_X)


def prepare(run_dir):
    P, ve, vv, name = A.load(run_dir)
    ok = (P["src"] == "line") & np.isfinite(P["angle_deg"])
    ep, ang = P["epoch"][ok], P["angle_deg"][ok]
    fan_on = ve[np.argmax(vv > 1.5)]
    ang = ang - np.median(ang[(ep > ep[0] + 2) & (ep < fan_on - 2)])
    keep = (ve > ep[0] + 2.0) & (ve < ep[-1])
    ve, vv = ve[keep], vv[keep]
    i = np.clip(np.searchsorted(ep, ve, side="right") - 1, 0, len(ep) - 1)
    r = {"name": name[:4], "ep": ep, "ang": ang, "ve": ve, "v": vv, "t": ve - ve[0],
         "x": np.sqrt(R.tanr(np.abs(R.ema(ep, ang, 0.3))))[i]}
    r["trans"] = np.array([np.ptp(vv[np.abs(ve - t) <= 2]) > 0.6 for t in ve])
    return r


def cat(runs, masks, key):
    return np.concatenate([r[key][m] for r, m in zip(runs, masks)])


# ------------------------------------------------------------------ 1. model fits (vectorised)
def tail_basis(x):
    xc = np.minimum(x, XT[-1])
    B = [np.ones_like(x)] + [np.clip((xc - XT[k - 1]) / (XT[k] - XT[k - 1]), 0, 1) for k in range(1, len(XT))]
    return np.stack(B, 1)


def fit(model, x, v):
    k = float(x @ v / (x @ x))
    if model == "K":
        return (k,)
    if model == "lookup":
        return (lsq_linear(R.lookup_basis(x), v, bounds=(0, np.inf)).x,)
    inc = lsq_linear(tail_basis(x), v - k * np.maximum(x - XT[-1], 0), bounds=(0, np.inf)).x
    return (inc, k)


def pred(model, p, x):
    if model == "K":
        return p[0] * x
    if model == "lookup":
        return R.lookup_basis(x) @ p[0]
    return tail_basis(x) @ p[0] + p[1] * np.maximum(x - XT[-1], 0)


def table(p):
    """lookup_tail params -> (LOOKUP_X, LOOKUP_V, LOOKUP_TAIL_K) for wind_model."""
    inc, k = p
    return tuple(XT), tuple(np.round(np.cumsum(inc), 4)), round(k, 4)


def cv(model, runs, seeds):
    out = {k: [] for k in ("all", "graded", "low", "trans")}
    for seed in range(seeds):
        E, V, T = [], [], []
        for tr, te in H.folds(runs, seed):
            p = fit(model, cat(runs, tr, "x"), cat(runs, tr, "v"))
            v = cat(runs, te, "v")
            E.append(pred(model, p, cat(runs, te, "x")) - v); V.append(v); T.append(cat(runs, te, "trans"))
        m = R.metrics(np.concatenate(E), np.concatenate(V), np.concatenate(T))
        for k in out:
            out[k].append(m[k])
    return {k: np.array(x) for k, x in out.items()}


def loso_vec(model, runs):
    res = []
    for k, te in enumerate(runs):
        tr = [r for i, r in enumerate(runs) if i != k]
        p = fit(model, np.concatenate([r["x"] for r in tr]), np.concatenate([r["v"] for r in tr]))
        res.append(R.metrics(pred(model, p, te["x"]) - te["v"], te["v"], te["trans"])["graded"])
    return res


# ------------------------------------------------------------------ 2. deployed stack, frame by frame
def replay(run, est):
    """Feed every frame through the Pi's SpeedEstimator; return (speed, window_sd, still) at each VDAS time."""
    S = np.zeros(len(run["ep"])); D = np.zeros(len(run["ep"])); G = np.zeros(len(run["ep"]), bool)
    last = (0.0, 0.0)
    for j, (t, a) in enumerate(zip(run["ep"], run["ang"])):
        r = est.update(t, a)
        if r is not None:
            last = r
        S[j], D[j], G[j] = last[0], last[1], est.still
    i = np.clip(np.searchsorted(run["ep"], run["ve"], side="right") - 1, 0, len(run["ep"]) - 1)
    return S[i], D[i], G[i]


# ------------------------------------------------------------------ 3. sigma
def sig(p, v, d):
    return np.array([W.speed_uncertainty(vi, di, np.abs(p)) for vi, di in zip(v, d)])


def fit_sigma(e, v, d):
    vq = np.array([W.vdas_quant_sd(x) for x in v])
    def nll(p):
        p = np.abs(p)
        s2 = p[0] ** 2 + vq ** 2 + (p[1] * d) ** 2 + (p[2] / np.maximum(v, 1.5)) ** 2
        return np.sum(0.5 * np.log(s2) + 0.5 * e ** 2 / s2)
    return tuple(np.round(np.abs(minimize(nll, [0.2, 0.5, 0.5], method="Nelder-Mead",
                                          options={"maxiter": 4000, "xatol": 1e-5, "fatol": 1e-6}).x), 4))


def cover(e, s):
    z = e / s
    return f"|e|<1s {100 * np.mean(abs(z) < 1):3.0f}%  |e|<2s {100 * np.mean(abs(z) < 2):3.0f}%  mean z^2 {np.mean(z ** 2):5.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--tag", default="2026-12-16")
    ap.add_argument("--out", default="plots")
    a = ap.parse_args()
    runs = [prepare(r) for r in a.runs]

    print(f"1. MODELS (EMA 0.3 s), held-out MSE mean(sd) over {a.seeds} seeds\n" + R.HEAD)
    res = {}
    for m in ("K", "lookup", "lookup_tail"):
        res[m] = cv(m, runs, a.seeds)
        print(R.row(m, res[m], loso_vec(m, runs)))
    print(f"  lookup_tail vs K: better on graded in {100 * np.mean(res['lookup_tail']['graded'] < res['K']['graded']):.0f}% "
          f"of seeds; vs lookup: median change {np.median(res['lookup_tail']['graded'] - res['lookup']['graded']):+.4f}")
    p_all = fit("lookup_tail", np.concatenate([r["x"] for r in runs]), np.concatenate([r["v"] for r in runs]))
    xs, vs, kt = table(p_all)

    # ---- 2. deployed stack, leave-one-session-out (table + K fitted on the other sessions)
    print("\n2. DEPLOYED STACK through wind_model.SpeedEstimator, each session scored with a model fitted on the "
          "OTHER sessions\n   (K 7.40 = what the Pi runs now; in-sample for cal1)")
    configs = {"K 7.40 (run 1)": None, "K refit (LOSO)": "K", "lookup (LOSO)": "lookup",
               "lookup + gate (LOSO)": "lookup+gate"}
    out = {c: {} for c in configs}
    for k, te in enumerate(runs):
        tr = [r for i, r in enumerate(runs) if i != k]
        xtr, vtr = np.concatenate([r["x"] for r in tr]), np.concatenate([r["v"] for r in tr])
        pK, pL = fit("K", xtr, vtr), fit("lookup_tail", xtr, vtr)
        for c, kind in configs.items():
            if kind is None:
                est = W.SpeedEstimator()
            elif kind == "K":
                est = W.SpeedEstimator(k=pK[0])
            else:
                est = W.SpeedEstimator(model="lookup", table=table(pL), still_gate=kind.endswith("gate"))
            out[c][te["name"]] = replay(te, est)
    print(f"  {'':22s} {'all':>7s} {'graded':>7s} {'low2-4':>7s} {'trans':>7s} {'fan-off<1.5':>11s}  per session graded")
    for c in configs:
        E = np.concatenate([out[c][r["name"]][0] - r["v"] for r in runs]); V = np.concatenate([r["v"] for r in runs])
        T = np.concatenate([r["trans"] for r in runs]); m = R.metrics(E, V, T)
        off = np.mean(E[V < 1.5] ** 2)
        per = " / ".join(f"{R.metrics(out[c][r['name']][0] - r['v'], r['v'], r['trans'])['graded']:.3f}" for r in runs)
        print(f"  {c:22s} {m['all']:7.3f} {m['graded']:7.3f} {m['low']:7.3f} {m['trans']:7.3f} {off:11.3f}  {per}")

    # ---- 4. gate
    print("\n4. STILL-AIR GATE (lookup + gate, LOSO)")
    for r in runs:
        g = out["lookup + gate (LOSO)"][r["name"]][2]
        print(f"  {r['name']}: fires on {g.sum()} samples; tunnel < 1.0 there: {np.sum(g & (r['v'] < 1.0))}, "
              f"tunnel >= 1.5 there (false alarms): {np.sum(g & (r['v'] >= 1.5))}")

    # ---- 3. sigma, on the held-out errors of each deployed option
    print("\n3. SIGMA = sqrt(floor^2 + vdas_quant^2 + (gain*window_sd)^2 + (c/v)^2), Gaussian ML on held-out errors")
    sig_par = {}
    for c, key in (("K refit (LOSO)", "refit_K"), ("lookup + gate (LOSO)", "refit_lookup")):
        ev = [(out[c][r["name"]][0] - r["v"], out[c][r["name"]][0], out[c][r["name"]][1]) for r in runs]
        p = fit_sigma(*[np.concatenate([x[j] for x in ev]) for j in range(3)])
        sig_par[key] = p
        print(f"  {c}: floor {p[0]}, gain {p[1]}, low_c {p[2]}")
        for k, r in enumerate(runs):         # nested: sigma from the other two sessions' errors
            q = fit_sigma(*[np.concatenate([x[j] for i, x in enumerate(ev) if i != k]) for j in range(3)])
            e, v, d = ev[k]
            print(f"     {r['name']} (sigma fitted without it): {cover(e, sig(q, v, d))}")
        e, v, d = [np.concatenate([x[j] for x in ev]) for j in range(3)]
        print(f"     old cal1 sigma on the same errors:        {cover(e, sig(W.SIGMA['cal1'], v, d))}")

    print("\nPASTE INTO wind_model.py:")
    print(f"LOOKUP_X = {xs}\nLOOKUP_V = {vs}\nLOOKUP_TAIL_K = {kt}")
    print(f'SIGMA["refit_K"] = {sig_par["refit_K"]}\nSIGMA["refit_lookup"] = {sig_par["refit_lookup"]}')

    # ---- plots
    os.makedirs(a.out, exist_ok=True)
    fig, ax = plt.subplots(len(runs), 1, figsize=(13, 3.3 * len(runs)))
    for r, axk in zip(runs, np.atleast_1d(ax)):
        s, d, g = out["lookup + gate (LOSO)"][r["name"]]
        sg = sig(sig_par["refit_lookup"], s, d)
        axk.fill_between(r["t"], s - sg, s + sg, color="#2a6f97", alpha=.18, step="mid", label="lookup ± 1σ (refit)")
        axk.plot(r["t"], r["v"], color="#333", lw=1.6, label="tunnel (VDAS)")
        k0 = out["K 7.40 (run 1)"][r["name"]][0]
        axk.plot(r["t"], k0, color="#d1495b", lw=1, label=f"K 7.40 (graded MSE {R.metrics(k0 - r['v'], r['v'], r['trans'])['graded']:.3f})")
        axk.plot(r["t"], s, color="#2a6f97", lw=1.1,
                 label=f"lookup + gate, fitted without {r['name']} (graded MSE {R.metrics(s - r['v'], r['v'], r['trans'])['graded']:.3f})")
        if g.any():
            axk.plot(r["t"][g], s[g], "o", ms=3, color="#3a7d44", label="still-air gate on")
        axk.set_title(r["name"]); axk.set_ylabel("m/s"); axk.grid(alpha=.25)
        axk.legend(frameon=False, fontsize=8, ncol=2); axk.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(ax)[-1].set_xlabel("time since logger start, s")
    fig.tight_layout(); p1 = os.path.join(a.out, f"{a.tag}_model_01_loso-timeseries.png"); fig.savefig(p1, dpi=120)

    fig, ax = plt.subplots(figsize=(7, 5))
    th = np.linspace(0, 70, 500)
    ax.plot(th, [W.wind_speed(t_, 7.40) for t_ in th], color="#d1495b", label="K 7.40 (run 1)")
    ax.plot(th, [W.lookup_speed(t_, xs, vs, kt) for t_ in th], color="#2a6f97", lw=2, label="lookup (run 2)")
    for r in runs:
        st = ~r["trans"]
        ax.scatter(np.degrees(np.arctan(r["x"][st] ** 2)), r["v"][st], s=5, alpha=.4, label=f"{r['name']} steady")
    ax.set_xlabel("filtered angle, deg"); ax.set_ylabel("speed, m/s"); ax.grid(alpha=.25)
    ax.set_title("Run-2 lookup vs run-1 K"); ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); p2 = os.path.join(a.out, f"{a.tag}_model_02_curves.png"); fig.savefig(p2, dpi=130)
    print("plots:", p1, p2, sep="\n  ")


if __name__ == "__main__":
    main()
