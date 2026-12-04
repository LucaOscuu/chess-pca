"""R2 e C2 (aggiunta del 04/12/2026): scacchi, griglia 3x3 / 5x5 e controesempio profondita' 6 contro profondita' 6."""
import json, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import final_chess as C
import v4lib as L

NSP = 10


def cells_g(P, trrows, g):
    if P.shape[1] == 1:
        q = np.quantile(P[trrows, 0], np.arange(1, g * g) / (g * g)); return np.digitize(P[:, 0], q)
    qs = np.linspace(0, 1, g + 1)[1:-1]
    return np.digitize(P[:, 0], np.quantile(P[trrows, 0], qs)) * g + np.digitize(P[:, 1], np.quantile(P[trrows, 1], qs))


def feats_g(B, P, cell, n):
    t, nt = B["tcode"], len(B["traj_len"])
    occ = np.bincount(t * n + cell, minlength=nt * n).reshape(nt, n) / B["traj_len"][:, None]
    hn = B["has_next"]; V = np.roll(P, -1, axis=0) - P; tc = t[hn] * n + cell[hn]
    cnt = np.bincount(tc, minlength=nt * n)
    vel = [np.bincount(tc, weights=V[hn, k], minlength=nt * n) / np.maximum(cnt, 1) for k in range(P.shape[1])]
    return np.column_stack([occ] + [v.reshape(nt, n) for v in vel])


def run(B, seed, methods, g):
    tr = C.split(B, seed)
    trr = np.isin(B["row_gid"], list(tr)); trt = np.isin(B["traj_gid"], list(tr))
    out = {}
    for name, fn in methods.items():
        P = C.project(B, fn(B["X"][trr])); c = cells_g(P, trr, g)
        F = feats_g(B, P, c, g * g)
        pr = C.fit_predict(F, B["traj_grp"], trt, ~trt)
        gp, yg = C.game_auc(B, pr, ~trt)
        out[name] = float(roc_auc_score(yg, gp))
    return out


def methods_for(f):
    return {"A_pca_map": lambda X: C.rep_pca(X, f),
            "B_mobility": lambda X: C.rep_cols(X, [f.index("mobility")]),
            "C_mobility_material": lambda X: C.rep_cols(X, [f.index("mobility"), f.index("material")])}


def fake_depth6(seed):
    """corpus profondita' 6 con etichette finte per partita (meta' e meta')."""
    B = C.build("depth6", "depth3")          # costruisce la struttura; poi teniamo solo depth6
    keep_rows = B["d"]["grp"].to_numpy() == 0
    d = B["d"].loc[keep_rows].reset_index(drop=True)
    games = np.unique(d["gid"]); rng = np.random.default_rng(seed)
    fake = dict(zip(games, rng.permutation(np.r_[np.zeros(len(games) // 2, int), np.ones(len(games) - len(games) // 2, int)])))
    d["grp"] = d["gid"].map(fake)
    key = (d["gid"] + "|" + d["perspective"]).to_numpy(); tcode, _ = pd.factorize(key)
    return dict(d=d, feats=B["feats"], X=d[B["feats"]].to_numpy(float), tcode=tcode,
                has_next=np.r_[tcode[1:] == tcode[:-1], False],
                traj_gid=pd.Series(d["gid"].to_numpy()).groupby(tcode).first().to_numpy(),
                traj_grp=pd.Series(d["grp"].to_numpy()).groupby(tcode).first().to_numpy(),
                traj_len=np.bincount(tcode), row_gid=d["gid"].to_numpy(),
                corpus_games={k: np.array([gm for gm in games if fake[gm] == k]) for k in (0, 1)})


if __name__ == "__main__":
    t0 = time.time(); out = {"R2": {}, "C2": {}}
    for a, b in (("depth1", "depth6"), ("depth3", "depth6")):
        B = C.build(a, b); M = methods_for(B["feats"])
        r = {}
        for g in (3, 4, 5):
            main = run(B, C.SEED, M, g)
            sp = [run(B, C.SEED + k, M, g) for k in range(1, NSP + 1)]
            r[f"{g}x{g}"] = dict(main=main, mean={m: float(np.mean([s[m] for s in sp])) for m in M},
                                 order_main=sorted(main, key=main.get, reverse=True))
            print(a, b, g, r[f"{g}x{g}"], round(time.time() - t0), flush=True)
        out["R2"][f"{a}_vs_{b}"] = r
        json.dump(out, open("v4_final_robust_chess.json", "w"), indent=1)
    # C2
    res = []
    for k in range(NSP):
        Bf = fake_depth6(C.SEED + 9000 + k)
        res.append(run(Bf, C.SEED + k, methods_for(Bf["feats"]), 4))
        print("C2", k, {m: round(v, 3) for m, v in res[-1].items()}, round(time.time() - t0), flush=True)
    out["C2"] = dict(splits=res, mean={m: float(np.mean([s[m] for s in res])) for m in res[0]},
                     sd={m: float(np.std([s[m] for s in res], ddof=1)) for m in res[0]})
    out["C2"]["ok"] = {m: bool(abs(v - .5) < .03) for m, v in out["C2"]["mean"].items()}
    json.dump(out, open("v4_final_robust_chess.json", "w"), indent=1)
    print(json.dumps(out["C2"]["mean"]), out["C2"]["ok"], "FINE", round(time.time() - t0))
