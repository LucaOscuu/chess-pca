"""Punto 3, controlli aggiunti dopo la verifica indipendente (deviazione D2, dichiarata in PREREG_V4_CONTROLLI_FINALI.md).
(a) regola di decisione di D1 calcolata nel codice;
(b) riferimento con piani casuali per D1: piano casuale + mobilita' + materiale (50 piani, divisione principale);
(c) lunghezza della partita: AUC della sola lunghezza e incremento di ciascuna rappresentazione aggiunta alla lunghezza
    (divisione principale con bootstrap appaiato + 20 divisioni). Stessa procedura di final_chess.py."""
import json, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import final_chess as C

out = {}
t0 = time.time()


def length_rep(B):
    """feature per traiettoria: log del numero di posizioni (uguale per le due prospettive salvo una posizione)."""
    return np.log(B["traj_len"].astype(float))[:, None]


def run(B, seed, feats_fn):
    tr = C.split(B, seed)
    tr_rows = np.isin(B["row_gid"], list(tr)); tr_traj = np.isin(B["traj_gid"], list(tr))
    trm, tem = tr_traj, ~tr_traj
    res = {}
    for name, fn in feats_fn.items():
        F = fn(B, tr_rows)
        pr = C.fit_predict(F, B["traj_grp"], trm, tem)
        g, yg = C.game_auc(B, pr, tem)
        res[name] = (float(roc_auc_score(yg, g)), g, yg)
    return res


def flow(reps_fn):
    def fn(B, tr_rows):
        reps = reps_fn(B["X"][tr_rows]); reps = reps if isinstance(reps, list) else [reps]
        return np.column_stack([C.traj_features(B, P, C.cells(P, tr_rows)) for P in [C.project(B, rp) for rp in reps]])
    return fn


for a, b in (("depth1", "depth6"), ("depth3", "depth6")):
    B = C.build(a, b); f = B["feats"]
    pca = lambda X: C.rep_pca(X, f)
    mob = lambda X: C.rep_cols(X, [f.index("mobility")])
    mm = lambda X: C.rep_cols(X, [f.index("mobility"), f.index("material")])
    L = lambda B_, tr_rows: length_rep(B_)
    withL = lambda g: (lambda B_, tr_rows: np.column_stack([g(B_, tr_rows), length_rep(B_)]))
    FE = {"length": L, "A_pca_map": flow(pca), "B_mobility": flow(mob), "C_mobility_material": flow(mm),
          "A+length": withL(flow(pca)), "B+length": withL(flow(mob)), "C+length": withL(flow(mm)),
          "AC_map_plus_mob_mat": flow(lambda X: [pca(X), mm(X)])}
    r = {}
    main = run(B, C.SEED, FE)
    r["main_auc"] = {k: v[0] for k, v in main.items()}
    # bootstrap appaiato stratificato per corpus
    g0 = main["length"][1].index.to_numpy(); yg = main["length"][2].to_numpy()
    P = {k: v[1].reindex(g0).to_numpy() for k, v in main.items()}
    rng = np.random.default_rng(C.SEED + 5)
    i0, i1 = np.where(yg == 0)[0], np.where(yg == 1)[0]
    bs = {k: [] for k in P}
    for _ in range(C.NBOOT):
        ix = np.r_[rng.choice(i0, len(i0)), rng.choice(i1, len(i1))]
        for k in P: bs[k].append(roc_auc_score(yg[ix], P[k][ix]))
    bs = {k: np.array(v) for k, v in bs.items()}
    r["length_ci95"] = [float(np.percentile(bs["length"], 2.5)), float(np.percentile(bs["length"], 97.5))]
    r["increment_over_length"] = {}
    for m in ("A", "B", "C"):
        d = bs[f"{m}+length"] - bs["length"]
        r["increment_over_length"][m] = dict(point=r["main_auc"][f"{m}+length"] - r["main_auc"]["length"],
                                            ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
    d = bs["A+length"] - bs["C+length"]
    r["A+length_minus_C+length"] = dict(point=r["main_auc"]["A+length"] - r["main_auc"]["C+length"],
                                        ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
    print(a, b, "length", {k: round(v, 3) for k, v in r["main_auc"].items()}, r["increment_over_length"], round(time.time() - t0), flush=True)
    # 20 divisioni per lunghezza e incrementi
    sp = [run(B, C.SEED + k, {k2: FE[k2] for k2 in ("length", "A+length", "B+length", "C+length")}) for k in range(1, C.NSPLIT + 1)]
    r["repeated"] = {k: dict(mean=float(np.mean([s[k][0] for s in sp])), sd=float(np.std([s[k][0] for s in sp], ddof=1)))
                     for k in ("length", "A+length", "B+length", "C+length")}
    r["repeated_share_increment_pos"] = {m: float(np.mean([s[f"{m}+length"][0] > s["length"][0] for s in sp])) for m in "ABC"}
    # (b) piani casuali aggiunti a mobilita' + materiale
    rnd = []
    for k in range(C.NRAND):
        fn = flow(lambda X, s=k: [C.rep_random(X, np.random.default_rng(C.SEED + 100 + s)), mm(X)])
        rnd.append(run(B, C.SEED, {"x": fn})["x"][0])
    rnd = np.array(rnd)
    base_mm = r["main_auc"]["C_mobility_material"]; acm = r["main_auc"]["AC_map_plus_mob_mat"]
    r["random_plane_plus_mm"] = dict(n=C.NRAND, median=float(np.median(rnd)), p95=float(np.percentile(rnd, 95)),
                                     median_gain=float(np.median(rnd) - base_mm), map_gain=float(acm - base_mm),
                                     share_below_map=float((rnd < acm).mean()))
    print(a, b, "random+mm", r["random_plane_plus_mm"], round(time.time() - t0), flush=True)
    out[f"{a}_vs_{b}"] = r
    json.dump(out, open("v4_final_chess_extra.json", "w"), indent=1)

# (a) regola di decisione D1 dai risultati di final_chess.py
M = json.load(open("v4_final_chess.json"))
out["D1_decision"] = {}
for ct in ("depth1_vs_depth6", "depth3_vs_depth6"):
    for comb, base in (("AB_map_plus_mobility", "B_mobility"), ("AC_map_plus_mob_mat", "C_mobility_material")):
        d = M[ct]["diff_main"][f"{comb}-{base}"]; sh = M[ct]["repeated_increment"][f"{comb}-{base}"]["share_pos"]
        out["D1_decision"][f"{ct}|{comb}"] = bool(d["ci95"][0] > 0 and sh >= .8)
out["note"] = "POST HOC (deviazione D2): controlli aggiunti dopo la verifica indipendente."
json.dump(out, open("v4_final_chess_extra.json", "w"), indent=1)
print(json.dumps(out["D1_decision"], indent=1), "FINE", round(time.time() - t0))
