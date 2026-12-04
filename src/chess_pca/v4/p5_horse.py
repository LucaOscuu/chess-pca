"""P5 — cavallo di Selten: la mappa distingue IR e RL senza etichette? Criteri in data/outputs/v4/PREREG_V4_CAVALLO.md."""
import json, sys, time
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ARI

PA_A = np.array([[0, 0, 0.], [3, 2, 2.]]); PA_B = np.array([[0, 0, 1.], [4, 4, 0.]]); END = np.array([1, 1, 1.])


def play(rng, p1, p2, p3, n=100):
    a1 = rng.random(n) < p1; a2 = rng.random(n) < p2; a3 = rng.random(n) < p3
    pay = np.where((~a1)[:, None], PA_A[a3.astype(int)], np.where(a2[:, None], END, PA_B[a3.astype(int)]))
    f1, f2, f3 = a1.mean(), a2.mean(), a3.mean()
    acts = np.stack([a1, a2, a3], 1)
    reached = np.stack([np.ones(n, bool), a1, ~(a1 & a2)], 1)
    earn = np.zeros((3, 2))
    for r in range(3):
        for a in (0, 1):
            sel = reached[:, r] & (acts[:, r] == a)
            earn[r, a] = pay[sel, r].sum() / n
    cf = np.zeros((3, 2))
    cf[0, 0] = 3 * f3; cf[0, 1] = f2 + (1 - f2) * 4 * f3
    cf[1, 0] = 4 * f3; cf[1, 1] = 1
    rA, rB = (1 - f1), f1 * (1 - f2)
    cf[2, 0] = rB; cf[2, 1] = rA * 2
    return pay.mean(0), cf, earn


def simulate(rule, seed, step=0.03, forget=0.95, noise=0.02, periods=250, groups=60):
    rng = np.random.default_rng(seed)
    state = np.zeros((periods, 6)); cnt = np.zeros(periods)
    for g in range(groups):
        p = np.full((3, 3), 0.5); prop = np.ones((3, 3, 2))
        for t in range(periods):
            perm = [rng.permutation(3) for _ in range(3)]
            for m in range(3):
                i = [perm[r][m] for r in range(3)]
                pay, cf, earn = play(rng, p[0, i[0]], p[1, i[1]], p[2, i[2]])
                for r in range(3):
                    s = i[r]
                    if rule == "impulse":
                        p[r, s] = np.clip(p[r, s] + np.sign(cf[r, 1] - cf[r, 0]) * step + rng.normal(0, noise), 0, 1)
                    else:
                        prop[r, s] = forget * prop[r, s] + earn[r]
                        p[r, s] = np.clip(prop[r, s, 1] / prop[r, s].sum() + rng.normal(0, noise), 0, 1)
                state[t] += [p[0, i[0]], p[1, i[1]], p[2, i[2]], *pay]; cnt[t] += 1
    return state / cnt[:, None]


def near_tpe_share(rule, seed, **kw):
    """controllo di coerenza: rifà la quota vicino al TPE come in horse.py (per incontro, periodi >= 150)."""
    rng = np.random.default_rng(seed); hits = tot = 0
    for g in range(60):
        p = np.full((3, 3), 0.5); prop = np.ones((3, 3, 2))
        for t in range(250):
            perm = [rng.permutation(3) for _ in range(3)]
            for m in range(3):
                i = [perm[r][m] for r in range(3)]
                pay, cf, earn = play(rng, p[0, i[0]], p[1, i[1]], p[2, i[2]])
                for r in range(3):
                    s = i[r]
                    if rule == "impulse":
                        p[r, s] = np.clip(p[r, s] + np.sign(cf[r, 1] - cf[r, 0]) * 0.03 + rng.normal(0, 0.02), 0, 1)
                    else:
                        prop[r, s] = 0.95 * prop[r, s] + earn[r]
                        p[r, s] = np.clip(prop[r, s, 1] / prop[r, s].sum() + rng.normal(0, 0.02), 0, 1)
                if t >= 150:
                    q = (p[0, i[0]], p[1, i[1]], p[2, i[2]])
                    hits += (q[0] > .8) and (q[1] > .8) and (q[2] < .35); tot += 1
    return hits / tot


def run_features(trajs, fit_idx):
    """mappa, griglia e standardizzazione stimate su fit_idx; feature di occupazione e flusso per tutte le corse."""
    Xfit = np.vstack([trajs[k] for k in fit_idx])
    mu, sd = Xfit.mean(0), Xfit.std(0) + 1e-9
    Z = (Xfit - mu) / sd
    w, V = np.linalg.eigh(np.cov(Z.T)); V = V[:, ::-1][:, :2]
    Pfit = Z @ V
    qx, qy = np.quantile(Pfit[:, 0], [.25, .5, .75]), np.quantile(Pfit[:, 1], [.25, .5, .75])
    F = []
    for T in trajs:
        P = ((T - mu) / sd) @ V
        cell = np.digitize(P[:, 0], qx) * 4 + np.digitize(P[:, 1], qy)
        occ = np.bincount(cell, minlength=16) / len(cell)
        v = P[1:] - P[:-1]; c = cell[:-1]
        n = np.bincount(c, minlength=16)
        fl = np.column_stack([np.bincount(c, weights=v[:, k], minlength=16) / np.maximum(n, 1) for k in (0, 1)])
        F.append(np.r_[occ, fl.ravel()])
    return np.array(F), (w[::-1][:2].sum() / w.sum())


def km(X, seed=0):
    return KMeans(2, n_init=20, random_state=seed).fit(X)


def zs(X, ref=None):
    ref = X if ref is None else ref
    return (X - ref.mean(0)) / (ref.std(0) + 1e-9)


if __name__ == "__main__":
    t0 = time.time(); out = {}
    # controllo di coerenza (bloccante)
    chk = {"impulse": near_tpe_share("impulse", 7), "reinforcement": near_tpe_share("reinforcement", 7)}
    ref = {"impulse": 0.9646, "reinforcement": 0.2068}
    out["coherence_check"] = {k: dict(got=float(chk[k]), ref=ref[k], ok=bool(abs(chk[k] - ref[k]) <= 0.05)) for k in chk}
    print("coerenza", out["coherence_check"], round(time.time() - t0), "s", flush=True)
    if not all(v["ok"] for v in out["coherence_check"].values()):
        json.dump(out, open("v4_P5_horse.json", "w"), indent=1); sys.exit("controllo di coerenza fallito")
    # simulazioni nuove
    prng = np.random.default_rng(20261122)
    runs = []
    for k in range(80):
        rule = "impulse" if k < 40 else "reinforcement"
        par = dict(step=float(prng.uniform(.01, .06)), forget=float(prng.uniform(.90, .99)), noise=float(prng.uniform(.01, .04)))
        runs.append(dict(rule=rule, seed=20261122 + k, **par))
    import os
    if os.path.exists("v4_P5_trajs.npy"):   # simulazioni già fatte con gli stessi semi e parametri
        trajs = list(np.load("v4_P5_trajs.npy"))
    else:
        trajs = []
        for k, r in enumerate(runs):
            trajs.append(simulate(r["rule"], r["seed"], r["step"], r["forget"], r["noise"]))
            if k % 10 == 9: print("corse", k + 1, round(time.time() - t0), "s", flush=True)
        np.save("v4_P5_trajs.npy", np.array(trajs))
    y = np.array([0 if r["rule"] == "impulse" else 1 for r in runs])
    allidx = np.arange(80)
    Fm, evr = run_features(trajs, allidx)
    Xm = zs(Fm)
    Xs = zs(np.array([T[150:, :3].mean(0) for T in trajs]))
    lab_m, lab_s = km(Xm).labels_, km(Xs).labels_
    a_m, a_s = ARI(y, lab_m), ARI(y, lab_s)
    rng = np.random.default_rng(20261122)
    null = np.array([ARI(rng.permutation(y), lab_m) for _ in range(1000)])
    null_s = np.array([ARI(rng.permutation(y), lab_s) for _ in range(1000)])
    out["full_sample"] = dict(evr_map=float(evr), ARI_map=float(a_m), p_map=float(((null >= a_m).sum() + 1) / 1001),
                              ARI_simple=float(a_s), p_simple=float(((null_s >= a_s).sum() + 1) / 1001))
    diffs = []
    for b in range(1000):
        ix = rng.integers(0, 80, 80)
        if len(np.unique(y[ix])) < 2: continue
        diffs.append(ARI(y[ix], km(zs(Fm[ix]), b).labels_) - ARI(y[ix], km(zs(Xs[ix]), b).labels_))
    diffs = np.array(diffs)
    out["difference"] = dict(mean=float(diffs.mean()), ci95=[float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))], n_boot=len(diffs))
    # fuori campione
    srng = np.random.default_rng(20261122)
    fit = np.r_[srng.choice(40, 20, replace=False), 40 + srng.choice(40, 20, replace=False)]
    test = np.setdiff1d(allidx, fit)
    Ff, _ = run_features(trajs, fit)
    model = km(zs(Ff[fit]))
    lab_test = model.predict(zs(Ff[test], Ff[fit]))
    Sraw = np.array([T[150:, :3].mean(0) for T in trajs])
    ms = km(zs(Sraw[fit])); lab_test_s = ms.predict(zs(Sraw[test], Sraw[fit]))
    out["out_of_sample"] = dict(ARI_map_test=float(ARI(y[test], lab_test)), ARI_simple_test=float(ARI(y[test], lab_test_s)), n_test=int(len(test)))
    c1 = out["full_sample"]["ARI_map"] >= 0.5 and out["full_sample"]["p_map"] <= 0.05 and out["out_of_sample"]["ARI_map_test"] >= 0.5
    c2 = out["difference"]["ci95"][0] > 0
    out["criteria"] = dict(separates=bool(c1), adds_over_simple=bool(c2))
    out["runs"] = runs
    out["final_choice_means"] = {r: np.round(Sraw[y == (0 if r == "impulse" else 1)].mean(0), 3).tolist() for r in ("impulse", "reinforcement")}
    json.dump(out, open("v4_P5_horse.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "runs"}, indent=1), round(time.time() - t0), "s")
