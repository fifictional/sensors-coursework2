#!/usr/bin/env python3
"""
Refit the pendulum calibration on ALL tunnel runs and compare filters + models on held-out data.

Scoring is simulated the way the logger scores the live stream: each tunnel (VDAS) sample takes the
newest Pi value at that moment on the laptop clock (Pi rows are put on that clock by analyse_run.load).
The Pi value = filter(angle) -> model -> speed, everything causal (only past frames), plus an
optional extra delay that is fitted in training.

Filters on the zeroed pendulum angle (per camera frame):
  mean W      rolling mean over the last W s (the Pi streams mean 1.0)
  ema TAU     exponential smoothing, time constant TAU s
  lead T      1 s mean + T * (its slope over the last 0.5 s): undoes part of the averaging lag
  kfcv Q      Kalman, constant-velocity state [angle, rate], process/measurement noise ratio Q
  kfp W,Z,Q   Kalman with the pendulum's own dynamics: angle'' = -W^2 (angle - eq) - 2 Z W angle',
              eq = the wind-driven equilibrium angle (random walk, noise Q); the filter outputs eq
  (Kalman filters run in steady state at the run's median frame interval, as linear IIR filters)
Stage 3 compares filter FAMILIES fairly: each family's setting + delay are chosen inside every
training fold (nested), so no family gets credit for being tuned on its test data.
Models (t = tan|angle|, x = sqrt t):
  K         v = K x                                    current Pi model
  K,n       v = K t^n                                  free exponent
  tan0      v = K sqrt(max(t - t0, 0))                 tilt threshold
  hinge     v = K x - b1 max(X1 - x, 0) - b2 max(X2 - x, 0)   low-end bends
  drag      K^2 t = v^2 + a v  ->  v = (sqrt(a^2 + 4 K^2 t) - a) / 2
            (drag = linear + quadratic in v: the drag coefficient rises at low speed / Reynolds number)
  lookup    monotone piecewise-linear curve in x through fixed knots (most flexible)

Validation (nothing is fitted on the data it is scored on):
  1. leave-one-session-out: fit on the other runs, score this one;
  2. blocked folds: each run cut into 20 s blocks, blocks dealt into 5 folds at random, 2 s buffers
     around every test block dropped from training, repeated over --seeds seeds.
Scores: all samples, graded range (tunnel 2-10.5 m/s), low band (2-4 m/s) and transients (the tunnel
speed moves > 0.6 m/s within +-2 s: steps and ramps).

    py -3.10 calibration/refit_cv.py data/cal1_20261210 data/cal2_20261211 [--seeds 30] [--tag 2026-12-11]
"""
import argparse, os, sys
import numpy as np
from scipy.optimize import least_squares, lsq_linear
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyse_run as A  # noqa: E402  (load(): Pi rows on the laptop clock + VDAS)

DELAYS = (0.0, 0.1, 0.2, 0.3)
BLOCK_S, BUFFER_S, FOLDS = 20.0, 2.0, 5
FILTERS = ([("mean", w) for w in (0.3, 0.5, 0.7, 1.0, 1.5)]
           + [("ema", tau) for tau in (0.1, 0.2, 0.3, 0.5)]
           + [("lead", T) for T in (0.1, 0.2, 0.3, 0.5)]
           + [("kfcv", q) for q in (1, 10, 100, 1e3, 1e4)]
           + [("kfp", (w, z, q)) for w in (8.0, 12.0, 16.0) for z in (0.3, 0.7, 1.2) for q in (0.3, 3, 30)])
FAMILIES = ["mean", "ema", "lead", "kfcv", "kfp"]
BASE_FILTER = ("mean", 1.0)


# ------------------------------------------------------------------ data
def rolling_mean(ep, ang, w):
    cs = np.r_[0.0, np.cumsum(ang)]
    j = np.searchsorted(ep, ep - w, side="right")
    i = np.arange(len(ep))
    return (cs[i + 1] - cs[j]) / np.maximum(i + 1 - j, 1)


def ema(ep, ang, tau):
    y = np.empty_like(ang); y[0] = ang[0]
    k = 1 - np.exp(-np.diff(ep, prepend=ep[0]) / tau)
    for n in range(1, len(ang)):
        y[n] = y[n - 1] + k[n] * (ang[n] - y[n - 1])
    return y


def kalman_lti(F, Q, H_meas, H_out, R, y):
    """Steady-state Kalman filter as a linear IIR filter (scipy lfilter); starts settled at y[0]."""
    from scipy.signal import ss2tf, lfilter, lfilter_zi
    n = F.shape[0]
    P = np.eye(n)
    for _ in range(5000):
        Pp = F @ P @ F.T + Q
        Kg = Pp @ H_meas.T / (H_meas @ Pp @ H_meas.T + R)
        Pn = (np.eye(n) - Kg @ H_meas) @ Pp
        if np.allclose(Pn, P, rtol=1e-10, atol=1e-14):
            break
        P = Pn
    Af = (np.eye(n) - Kg @ H_meas) @ F
    b, a = ss2tf(Af, Kg, H_out @ Af, H_out @ Kg)
    b, a = np.atleast_1d(b.ravel()), np.atleast_1d(a.ravel())
    dc = np.sum(b) / np.sum(a)            # = 1 for an unbiased filter; guard rounding
    return lfilter(b, a, y, zi=lfilter_zi(b, a) * y[0])[0] / dc


def filtered(ep, ang, filt):
    kind, p = filt
    if kind in ("kfcv", "kfp"):
        from scipy.linalg import expm
        dt = float(np.median(np.diff(ep)))
        if kind == "kfcv":
            F = np.array([[1, dt], [0, 1]])
            Q = p * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
            return kalman_lti(F, Q, np.array([[1.0, 0]]), np.array([[1.0, 0]]), 1.0, ang)
        w, z, q = p
        Ac = np.array([[0, 1, 0], [-w * w, -2 * z * w, w * w], [0, 0, 0]])
        F = expm(Ac * dt)
        Q = np.diag([0.0, 1e-3 * q * dt, q * dt])
        return kalman_lti(F, Q, np.array([[1.0, 0, 0]]), np.array([[0, 0, 1.0]]), 1.0, ang)
    if kind == "mean":
        return rolling_mean(ep, ang, p)
    if kind == "ema":
        return ema(ep, ang, p)
    m = rolling_mean(ep, ang, 1.0)                     # lead: 1 s mean + T * slope of it
    j = np.clip(np.searchsorted(ep, ep - 0.5), 0, len(ep) - 1)
    slope = (m - m[j]) / np.maximum(ep - ep[j], 1e-3)
    return m + p * slope


def prepare(run_dir):
    P, ve, vv, name = A.load(run_dir)
    ok = (P["src"] == "line") & np.isfinite(P["angle_deg"])
    ep, ang = P["epoch"][ok], P["angle_deg"][ok]
    fan_on = ve[np.argmax(vv > 1.5)]
    rest = (ep > ep[0] + 2) & (ep < fan_on - 2)
    ang = ang - np.median(ang[rest])
    keep = (ve > ep[0] + 2.0) & (ve < ep[-1])
    ve, vv = ve[keep], vv[keep]
    r = {"name": name[:4], "v": vv, "t": ve - ve[0], "f": {}}
    r["trans"] = np.array([np.ptp(vv[np.abs(ve - t) <= 2]) > 0.6 for t in ve])
    for filt in FILTERS:
        fa = filtered(ep, ang, filt)
        for d in DELAYS:
            i = np.clip(np.searchsorted(ep, ve - d, side="right") - 1, 0, len(ep) - 1)
            r["f"][(filt, d)] = np.abs(fa[i])          # newest Pi value at time t - d
    return r


# ------------------------------------------------------------------ models
def tanr(a):
    return np.tan(np.radians(np.minimum(a, 89.0)))


X1, X2 = 3.5 / 7.4, 5.0 / 7.4                       # hinge knots (K 7.40 puts 3.5 and 5 m/s there)
KNOTS = np.array([0.0, 0.3, 0.4, 0.5, 0.6, 0.75, 0.95, 1.2, 1.45, 1.7])   # lookup knots in x


def lookup_basis(x):
    B = [np.ones_like(x)]
    for k in range(1, len(KNOTS)):
        B.append(np.clip((x - KNOTS[k - 1]) / (KNOTS[k] - KNOTS[k - 1]), 0, 1))
    return np.stack(B, 1)


def drag_v(p, a):
    K, aa = p
    return (np.sqrt(np.maximum(aa * aa + 4 * K * K * tanr(a), 0)) - aa) / 2


MODELS = {
    "K":      (np.array([7.4]),           lambda p, a: p[0] * np.sqrt(tanr(a))),
    "K,n":    (np.array([7.4, 0.5]),      lambda p, a: p[0] * tanr(a) ** p[1]),
    "tan0":   (np.array([7.4, 0.0]),      lambda p, a: p[0] * np.sqrt(np.maximum(tanr(a) - p[1], 0))),
    "hinge":  (np.array([7.4, 0.0, 0.0]), lambda p, a: np.maximum(
        p[0] * np.sqrt(tanr(a)) - p[1] * np.maximum(X1 - np.sqrt(tanr(a)), 0)
        - p[2] * np.maximum(X2 - np.sqrt(tanr(a)), 0), 0)),
    "drag":   (np.array([7.4, 0.0]),      drag_v),
    "lookup": (None,                       lambda p, a: lookup_basis(np.sqrt(tanr(a))) @ p),
}


def fit_params(model, a, v):
    p0, f = MODELS[model]
    if model == "lookup":                 # monotone: value at 0 and every increment >= 0
        return lsq_linear(lookup_basis(np.sqrt(tanr(a))), v, bounds=(0, np.inf)).x
    return least_squares(lambda p: f(p, a) - v, p0).x


def fit(model, filt, runs, masks):
    best = None
    for d in DELAYS:
        a = np.concatenate([r["f"][(filt, d)][m] for r, m in zip(runs, masks)])
        v = np.concatenate([r["v"][m] for r, m in zip(runs, masks)])
        p = fit_params(model, a, v)
        mse = np.mean((MODELS[model][1](p, a) - v) ** 2)
        if best is None or mse < best[0]:
            best = (mse, p, d)
    return best[1], best[2]


def errors(model, filt, p, d, runs, masks):
    f = MODELS[model][1]
    pred = np.concatenate([f(p, r["f"][(filt, d)][m]) for r, m in zip(runs, masks)])
    v = np.concatenate([r["v"][m] for r, m in zip(runs, masks)])
    tr = np.concatenate([r["trans"][m] for r, m in zip(runs, masks)])
    return pred - v, v, tr


def metrics(e, v, tr):
    g = (v >= 2) & (v <= 10.5); lo = (v >= 2) & (v < 4)
    nan = lambda m: np.mean(e[m] ** 2) if m.any() else np.nan
    return {"all": np.mean(e ** 2), "graded": nan(g), "low": nan(lo), "trans": nan(tr & g)}


def blocked_cv(model, filt, runs, seeds):
    out = {k: [] for k in ("all", "graded", "low", "trans")}
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        fold_of = [rng.integers(0, FOLDS, int(r["t"][-1] // BLOCK_S) + 1)[(r["t"] // BLOCK_S).astype(int)]
                   for r in runs]
        E, V, T = [], [], []
        for fo in range(FOLDS):
            test_m = [fi == fo for fi in fold_of]
            train_m = []
            for r, tm in zip(runs, test_m):
                tt = r["t"][tm]
                near = np.zeros(len(r["t"]), bool)
                if len(tt):
                    idx = np.searchsorted(tt, r["t"])
                    near = np.minimum(np.abs(r["t"] - tt[np.clip(idx - 1, 0, len(tt) - 1)]),
                                      np.abs(tt[np.clip(idx, 0, len(tt) - 1)] - r["t"])) <= BUFFER_S
                train_m.append(~tm & ~near)
            p, d = fit(model, filt, runs, train_m)
            e, v, tr = errors(model, filt, p, d, runs, test_m)
            E.append(e); V.append(v); T.append(tr)
        m = metrics(np.concatenate(E), np.concatenate(V), np.concatenate(T))
        for k in out:
            out[k].append(m[k])
    return {k: np.array(x) for k, x in out.items()}


def family_cv(family, runs, seeds):
    """Blocked CV where the filter setting within the family AND the delay are picked on the training
    folds only (model K). Returns metrics per seed + which settings were picked."""
    members = [f_ for f_ in FILTERS if f_[0] == family]
    out = {k: [] for k in ("all", "graded", "low", "trans")}
    picked = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        fold_of = [rng.integers(0, FOLDS, int(r["t"][-1] // BLOCK_S) + 1)[(r["t"] // BLOCK_S).astype(int)]
                   for r in runs]
        E, V, T = [], [], []
        for fo in range(FOLDS):
            test_m = [fi == fo for fi in fold_of]
            train_m = []
            for r, tm in zip(runs, test_m):
                tt = r["t"][tm]
                near = np.zeros(len(r["t"]), bool)
                if len(tt):
                    idx = np.searchsorted(tt, r["t"])
                    near = np.minimum(np.abs(r["t"] - tt[np.clip(idx - 1, 0, len(tt) - 1)]),
                                      np.abs(tt[np.clip(idx, 0, len(tt) - 1)] - r["t"])) <= BUFFER_S
                train_m.append(~tm & ~near)
            best = None
            for f_ in members:
                p, d = fit("K", f_, runs, train_m)
                e, v, tr = errors("K", f_, p, d, runs, train_m)
                if best is None or np.mean(e ** 2) < best[0]:
                    best = (np.mean(e ** 2), f_, p, d)
            _, f_, p, d = best
            picked.append(f_[1])
            e, v, tr = errors("K", f_, p, d, runs, test_m)
            E.append(e); V.append(v); T.append(tr)
        m = metrics(np.concatenate(E), np.concatenate(V), np.concatenate(T))
        for k in out:
            out[k].append(m[k])
    vals, counts = np.unique([str(x) for x in picked], return_counts=True)
    return {k: np.array(x) for k, x in out.items()}, dict(zip(vals, counts))


def loso_family(family, runs):
    members = [f_ for f_ in FILTERS if f_[0] == family]
    res = []
    for k, test in enumerate(runs):
        train = [r for i, r in enumerate(runs) if i != k]
        allm = [np.ones(len(r["v"]), bool) for r in train]
        best = min(((np.mean(errors("K", f_, *fit("K", f_, train, allm), train, allm)[0] ** 2), f_) for f_ in members))
        f_ = best[1]
        p, d = fit("K", f_, train, allm)
        res.append(metrics(*errors("K", f_, p, d, [test], [np.ones(len(test["v"]), bool)]))["graded"])
    return res


def loso(model, filt, runs):
    res = []
    for k, test in enumerate(runs):
        train = [r for i, r in enumerate(runs) if i != k]
        p, d = fit(model, filt, train, [np.ones(len(r["v"]), bool) for r in train])
        res.append(metrics(*errors(model, filt, p, d, [test], [np.ones(len(test["v"]), bool)]))["graded"])
    return res


def fname(filt):
    p = filt[1]
    return f"{filt[0]} " + (",".join(f"{x:g}" for x in p) if isinstance(p, tuple) else f"{p:g}")


def row(label, cv, lo):
    return (f"  {label:16s} " + " ".join(f"{cv[k].mean():6.3f}({cv[k].std():.3f})" for k in ("all", "graded", "low", "trans"))
            + "   LOSO " + " / ".join(f"{x:.3f}" for x in lo))


HEAD = (f"  {'':16s} {'all':>13s} {'graded':>13s} {'low 2-4':>13s} {'transient':>13s}   "
        "leave-one-session-out graded (test run order)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--tag", default="2026-12-11")
    ap.add_argument("--out", default="plots")
    a = ap.parse_args()
    runs = [prepare(r) for r in a.runs]
    for r in runs:
        print(f"{r['name']}: {len(r['v'])} tunnel samples, {np.sum((r['v'] >= 2) & (r['v'] < 4)) / 4:.0f} s at 2-4 m/s, "
              f"{r['trans'].mean() * 100:.0f}% transient")
    print(f"\nheld-out MSE, mean(sd) over {a.seeds} seeds of blocked {FOLDS}-fold CV "
          f"({BLOCK_S:g} s blocks, {BUFFER_S:g} s buffers); delay fitted in training from {DELAYS}")

    # ---- stage 1: filters, model K
    print("\nSTAGE 1 - filters (model K)\n" + HEAD)
    st1 = {}
    for filt in FILTERS:
        st1[filt] = (blocked_cv("K", filt, runs, a.seeds), loso("K", filt, runs))
        print(row(fname(filt) + (" (Pi now)" if filt == BASE_FILTER else ""), *st1[filt]))
    best_f = min(FILTERS, key=lambda f_: st1[f_][0]["graded"].mean())
    print(f"  best filter on graded: {fname(best_f)}")

    # ---- stage 2: models, with the Pi's filter and with the best filter
    st2 = {}
    for filt in dict.fromkeys([BASE_FILTER, best_f]):
        print(f"\nSTAGE 2 - models with filter {fname(filt)}\n" + HEAD)
        for m in MODELS:
            st2[(m, filt)] = (blocked_cv(m, filt, runs, a.seeds), loso(m, filt, runs))
            print(row(m, *st2[(m, filt)]))
    base = st2[("K", BASE_FILTER)][0]["graded"]
    print("\npaired over seeds vs the Pi now (K, mean 1): % of seeds better on graded MSE")
    for (m, filt), (cv, _) in st2.items():
        if (m, filt) != ("K", BASE_FILTER):
            print(f"  {m:7s} {fname(filt):9s} {100 * np.mean(cv['graded'] < base):5.0f}%   "
                  f"median change {np.median(cv['graded'] - base):+.4f}")

    # ---- stage 3: filter families, setting chosen inside training folds (fair comparison)
    print("\nSTAGE 3 - filter families, setting + delay chosen on training folds only (model K)\n" + HEAD)
    st3 = {}
    for fam in FAMILIES:
        cv, picks = family_cv(fam, runs, a.seeds)
        st3[fam] = cv
        print(row(fam, cv, loso_family(fam, runs)) + f"   picked {picks}")
    ref = st3["mean"]["graded"]
    for fam in FAMILIES:
        if fam != "mean":
            print(f"  {fam:5s} vs mean family: better in {100 * np.mean(st3[fam]['graded'] < ref):.0f}% of seeds, "
                  f"median change {np.median(st3[fam]['graded'] - ref):+.4f}")

    # ---- whole-data fits for the plot / reference
    allm = [np.ones(len(r["v"]), bool) for r in runs]
    full = {m: fit(m, best_f, runs, allm) for m in MODELS}
    print(f"\nfit on everything with {fname(best_f)} (reference only, not a score):")
    for m, (p, d) in full.items():
        print(f"  {m:7s} delay {d}  params {np.round(p, 3)}")

    # ---- plot
    os.makedirs(a.out, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    labels = [fname(f_) for f_ in FILTERS]
    for key, c, off in (("graded", "#2a6f97", -0.2), ("trans", "#e09f3e", 0.2)):
        mu = [st1[f_][0][key].mean() for f_ in FILTERS]; sd = [st1[f_][0][key].std() for f_ in FILTERS]
        ax[0].bar(np.arange(len(FILTERS)) + off, mu, 0.4, yerr=sd, color=c, capsize=2,
                  label={"graded": "graded 2-10.5", "trans": "transients"}[key])
    ax[0].set_xticks(np.arange(len(FILTERS)), labels, rotation=45, ha="right")
    ax[0].set_ylabel("held-out MSE, (m/s)^2"); ax[0].set_title("Filters (model K)"); ax[0].legend(frameon=False)
    keys = list(st2)
    for k_, (key, c) in enumerate((("graded", "#2a6f97"), ("low", "#d1495b"), ("trans", "#e09f3e"))):
        mu = [st2[x][0][key].mean() for x in keys]; sd = [st2[x][0][key].std() for x in keys]
        ax[1].bar(np.arange(len(keys)) + (k_ - 1) * 0.27, mu, 0.27, yerr=sd, color=c, capsize=2,
                  label={"graded": "graded", "low": "low 2-4", "trans": "transients"}[key])
    ax[1].set_xticks(np.arange(len(keys)), [f"{m}\n{fname(f_)}" for m, f_ in keys], fontsize=7)
    ax[1].set_ylim(0, min(1.0, ax[1].get_ylim()[1])); ax[1].set_title("Models"); ax[1].legend(frameon=False)
    colors = ["#2a6f97", "#d1495b", "#3a7d44", "#8e6c8a"]
    for r, c in zip(runs, colors):
        st = ~r["trans"]
        ax[2].scatter(r["f"][(best_f, 0.0)][st], r["v"][st], s=6, color=c, alpha=.5, label=r["name"] + " steady")
    th = np.linspace(0.05, 70, 400)
    for m, ls in (("K", "-"), ("drag", "--"), ("lookup", ":")):
        ax[2].plot(th, MODELS[m][1](full[m][0], th), ls, color="#333", lw=1.4, label=f"{m} (all data)")
    ax[2].set_xlabel(f"filtered angle ({fname(best_f)}), deg"); ax[2].set_ylabel("tunnel speed, m/s")
    ax[2].set_title("Fits vs steady points"); ax[2].legend(frameon=False, fontsize=8)
    for x_ in ax:
        x_.spines[["top", "right"]].set_visible(False); x_.grid(alpha=.25)
    fig.tight_layout()
    path = os.path.join(a.out, f"{a.tag}_refit_02_filters-models.png")
    fig.savefig(path, dpi=130)
    print("plot:", path)


if __name__ == "__main__":
    main()
