"""R1 e C1 (aggiunta del 04/12/2026 a PREREG_V4_CONTROLLI_FINALI.md): cavallo di Selten, griglia 3x3 / 5x5 e controesempio.
Stesse 20 repliche di final_horse.py (stessi semi -> stesse corse)."""
import json, time
from multiprocessing import Pool
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ARI
import final_horse as FH


def tr_cells_g(m, trajs, g):
    qs = np.linspace(0, 1, g + 1)[1:-1]
    return m, qs


def fit_map_g(trajs, g):
    m = FH.fit_map(trajs)
    X = np.vstack(trajs); P = ((X - m["mu"]) / m["sd"]) @ m["V"]
    qs = np.linspace(0, 1, g + 1)[1:-1]
    m["qx"], m["qy"], m["g"] = np.quantile(P[:, 0], qs), np.quantile(P[:, 1], qs), g
    return m


def feat_cells_g(m, trajs):
    g = m["g"]; n = g * g; F = []
    for T in trajs:
        P = ((T - m["mu"]) / m["sd"]) @ m["V"]
        cell = np.digitize(P[:, 0], m["qx"]) * g + np.digitize(P[:, 1], m["qy"])
        occ = np.bincount(cell, minlength=n) / len(cell)
        v = P[1:] - P[:-1]; c = cell[:-1]; cnt = np.bincount(c, minlength=n)
        fl = np.column_stack([np.bincount(c, weights=v[:, k], minlength=n) / np.maximum(cnt, 1) for k in (0, 1)])
        F.append(np.r_[occ, fl.ravel()])
    return np.array(F)


def ari(Ftr, ytr, Fte, yte):
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-9
    km = KMeans(2, n_init=20, random_state=0).fit((Ftr - mu) / sd)
    return float(ARI(yte, km.predict((Fte - mu) / sd)))


if __name__ == "__main__":
    t0 = time.time(); reps = []
    with Pool(2) as pool:
        for r in range(FH.R):
            runs = FH.draw_runs(r)
            trajs = pool.map(FH.sim_one, runs)
            tr = [t for t, u in zip(trajs, runs) if u["part"] == "train"]; te = [t for t, u in zip(trajs, runs) if u["part"] == "test"]
            ytr = np.array([u["rule"] == "reinforcement" for u in runs if u["part"] == "train"], int)
            yte = np.array([u["rule"] == "reinforcement" for u in runs if u["part"] == "test"], int)
            e = {"rep": r}
            for g in (3, 4, 5):
                m = fit_map_g(tr, g)
                e[f"map_{g}x{g}"] = ari(feat_cells_g(m, tr), ytr, feat_cells_g(m, te), yte)
            raw = lambda L: FH.blocks(np.array(L)[:, :, :3])
            e["raw_choice_path"] = ari(raw(tr), ytr, raw(te), yte)
            # C1: solo corse IR, etichette finte casuali (meta' e meta')
            rng = np.random.default_rng(FH.SEED0 + 7000 + r)
            trI = [t for t, y in zip(tr, ytr) if y == 0]; teI = [t for t, y in zip(te, yte) if y == 0]
            fy_tr = rng.permutation(np.r_[np.zeros(len(trI) // 2, int), np.ones(len(trI) - len(trI) // 2, int)])
            fy_te = rng.permutation(np.r_[np.zeros(len(teI) // 2, int), np.ones(len(teI) - len(teI) // 2, int)])
            m = fit_map_g(trI, 4)
            e["C1_map"] = ari(feat_cells_g(m, trI), fy_tr, feat_cells_g(m, teI), fy_te)
            e["C1_raw"] = ari(raw(trI), fy_tr, raw(teI), fy_te)
            reps.append(e)
            print(r, {k: round(v, 3) for k, v in e.items() if k != "rep"}, round(time.time() - t0), flush=True)
    keys = [k for k in reps[0] if k != "rep"]
    S = {k: dict(mean=float(np.mean([e[k] for e in reps])), sd=float(np.std([e[k] for e in reps], ddof=1)),
                 share_ge_05=float(np.mean([e[k] >= .5 for e in reps]))) for k in keys}
    out = dict(replications=reps, summary=S,
               R1_robust={g: bool(S[f"map_{g}x{g}"]["mean"] > S["raw_choice_path"]["mean"]) for g in ("3", "5") for _ in [0]} if False else
               {f"{g}x{g}": bool(S[f"map_{g}x{g}"]["mean"] > S["raw_choice_path"]["mean"]) for g in (3, 5)},
               C1_ok={k: bool(abs(S[k]["mean"]) < .05) for k in ("C1_map", "C1_raw")},
               check_4x4_equals_final=float(np.mean([e["map_4x4"] for e in reps])))
    json.dump(out, open("v4_final_robust_horse.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "replications"}, indent=1), round(time.time() - t0))
