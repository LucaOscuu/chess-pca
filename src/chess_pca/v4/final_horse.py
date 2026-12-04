"""Punto 1 (mail 28/11/2026) — cavallo di Selten: stabilita' della separazione IR/RL e confronto con misure semplici.
Criteri: data/outputs/v4/PREREG_V4_CONTROLLI_FINALI.md, Punto 1.
Ogni metodo ha fit(train_trajs) -> oggetto e transform(oggetto, trajs) -> feature: le corse di test entrano solo in transform.
"""
import json, sys, time
from multiprocessing import Pool
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ARI
import horse_fast as HF

R, NRULE, SEED0 = 20, 40, 20261128


# ---------------- metodi ----------------
def fit_map(trajs):
    X = np.vstack(trajs); mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    w, V = np.linalg.eigh(np.cov(Z.T)); V = V[:, ::-1][:, :2]
    P = Z @ V
    return dict(mu=mu, sd=sd, V=V, qx=np.quantile(P[:, 0], [.25, .5, .75]), qy=np.quantile(P[:, 1], [.25, .5, .75]),
                evr=float(w[::-1][:2].sum() / w.sum()))


def tr_map_cells(m, trajs):
    F = []
    for T in trajs:
        P = ((T - m["mu"]) / m["sd"]) @ m["V"]
        cell = np.digitize(P[:, 0], m["qx"]) * 4 + np.digitize(P[:, 1], m["qy"])
        occ = np.bincount(cell, minlength=16) / len(cell)
        v = P[1:] - P[:-1]; c = cell[:-1]; n = np.bincount(c, minlength=16)
        fl = np.column_stack([np.bincount(c, weights=v[:, k], minlength=16) / np.maximum(n, 1) for k in (0, 1)])
        F.append(np.r_[occ, fl.ravel()])
    return np.array(F)


def blocks(A):            # A: (n_runs, 250, k) -> 10 blocchi da 25 periodi
    return A.reshape(A.shape[0], 10, 25, A.shape[2]).mean(2).reshape(A.shape[0], -1)


def tr_map_path(m, trajs):
    P = np.array([((T - m["mu"]) / m["sd"]) @ m["V"] for T in trajs])
    return blocks(P)


METHODS = {
    "M1_map_cells": (fit_map, tr_map_cells),
    "M2_final_choices": (None, lambda m, tr: np.array([T[150:, :3].mean(0) for T in tr])),
    "M3_raw_choice_path": (None, lambda m, tr: blocks(np.array(tr)[:, :, :3])),
    "M4_raw_state_path": (None, lambda m, tr: blocks(np.array(tr))),
    "M5_map_path": (fit_map, tr_map_path),
}


def evaluate(train, ytr, test, yte):
    res = {}
    for name, (fit, tr) in METHODS.items():
        m = fit(train) if fit else None
        Ftr, Fte = tr(m, train), tr(m, test)
        mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-9
        km = KMeans(2, n_init=20, random_state=0).fit((Ftr - mu) / sd)
        res[name] = dict(ARI_train=float(ARI(ytr, km.labels_)), ARI_test=float(ARI(yte, km.predict((Fte - mu) / sd))))
        if m is not None and "evr" in m: res[name]["evr_map"] = m["evr"]
    return res


# ---------------- simulazioni ----------------
def draw_runs(r):
    base = SEED0 + 1000 * r
    prng = np.random.default_rng(base)
    runs = []
    for part in ("train", "test"):
        for k in range(2 * NRULE):
            rule = "impulse" if k < NRULE else "reinforcement"
            par = dict(step=float(prng.uniform(.01, .06)), forget=float(prng.uniform(.90, .99)), noise=float(prng.uniform(.01, .04)))
            runs.append(dict(part=part, rule=rule, seed=base + (0 if part == "train" else 500) + k, **par))
    return runs


def sim_one(run):
    return HF.simulate(run["rule"], run["seed"], run["step"], run["forget"], run["noise"])


if __name__ == "__main__":
    t0 = time.time(); out = {}
    # 0) controllo di coerenza della simulazione vettorizzata
    ref = {"impulse": 0.9646, "reinforcement": 0.2068}
    chk = {k: HF.near_tpe_share(k, 7) for k in ref}
    out["coherence_check"] = {k: dict(got=float(chk[k]), ref=ref[k], ok=bool(abs(chk[k] - ref[k]) <= .05)) for k in ref}
    print("coerenza", out["coherence_check"], flush=True)
    if not all(v["ok"] for v in out["coherence_check"].values()):
        json.dump(out, open("v4_final_horse.json", "w"), indent=1); sys.exit("coerenza fallita")
    # 1) controllo di costruzione sulle traiettorie salvate di P5 (stessa divisione 20 + 20)
    T5 = list(np.load("v4_P5_trajs.npy")); y5 = np.r_[np.zeros(40, int), np.ones(40, int)]
    srng = np.random.default_rng(20261122)
    fit = np.r_[srng.choice(40, 20, replace=False), 40 + srng.choice(40, 20, replace=False)]; te = np.setdiff1d(np.arange(80), fit)
    out["construction_check_P5_split"] = evaluate([T5[i] for i in fit], y5[fit], [T5[i] for i in te], y5[te])
    print("P5 split", {k: round(v["ARI_test"], 3) for k, v in out["construction_check_P5_split"].items()}, flush=True)
    # 2) repliche nuove
    reps = []
    with Pool(2) as pool:
        for r in range(R):
            runs = draw_runs(r)
            trajs = pool.map(sim_one, runs)
            tr = [t for t, u in zip(trajs, runs) if u["part"] == "train"]; te_ = [t for t, u in zip(trajs, runs) if u["part"] == "test"]
            ytr = np.array([0 if u["rule"] == "impulse" else 1 for u in runs if u["part"] == "train"])
            yte = np.array([0 if u["rule"] == "impulse" else 1 for u in runs if u["part"] == "test"])
            e = evaluate(tr, ytr, te_, yte); e["rep"] = r; reps.append(e)
            print("rep", r, {k: round(v["ARI_test"], 3) for k, v in e.items() if k != "rep"}, round(time.time() - t0), "s", flush=True)
    out["replications"] = reps
    A = {m: np.array([e[m]["ARI_test"] for e in reps]) for m in METHODS}
    Atr = {m: np.array([e[m]["ARI_train"] for e in reps]) for m in METHODS}
    out["summary_test"] = {m: dict(mean=float(a.mean()), sd=float(a.std(ddof=1)), min=float(a.min()), max=float(a.max()),
                                   share_ge_05=float((a >= .5).mean()), mean_train=float(Atr[m].mean())) for m, a in A.items()}
    from scipy.stats import t as tdist
    tc = tdist.ppf(.975, R - 1)
    diffs = {}
    for a, b in (("M1_map_cells", "M2_final_choices"), ("M1_map_cells", "M3_raw_choice_path"), ("M5_map_path", "M3_raw_choice_path"),
                 ("M5_map_path", "M1_map_cells"), ("M1_map_cells", "M4_raw_state_path"), ("M5_map_path", "M2_final_choices")):
        d = A[a] - A[b]; se = d.std(ddof=1) / np.sqrt(R)
        from scipy.stats import wilcoxon
        nz = d[d != 0]
        wp = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else None
        diffs[f"{a}-{b}"] = dict(mean=float(d.mean()), sd=float(d.std(ddof=1)), ci95=[float(d.mean() - tc * se), float(d.mean() + tc * se)],
                                 share_pos=float((d > 0).mean()), share_tie=float((d == 0).mean()), wilcoxon_p=wp)
    out["paired_differences_test"] = diffs
    s1 = out["summary_test"]["M1_map_cells"]
    out["criteria"] = dict(separates_stably=bool(s1["mean"] >= .5 and s1["share_ge_05"] >= .8),
                           adds_over_final_choices=bool(diffs["M1_map_cells-M2_final_choices"]["ci95"][0] > 0))
    out["design"] = dict(R=R, runs_per_rule_train=NRULE, runs_per_rule_test=NRULE, seed0=SEED0, kmeans="k=2, n_init=20, random_state=0",
                         note="test runs simulated separately, used only after all fits (standardization, PCA, grid, k-means)")
    json.dump(out, open("v4_final_horse.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "replications"}, indent=1), round(time.time() - t0), "s")
