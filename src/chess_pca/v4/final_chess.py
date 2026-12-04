"""Punto 3 (mail 28/11/2026) — scacchi: mappa PCA, mobilita', mobilita' + materiale sulle stesse partite di test,
con la stessa procedura (flusso su 16 celle -> regressione logistica -> AUC sulle partite di test).
Criteri: data/outputs/v4/PREREG_V4_CONTROLLI_FINALI.md, Punto 3."""
import json, sys, time
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import v4lib as L

L.CACHE.update({"depth1": ("cache_d1", "max2000_min10"), "depth3": ("cache_d3", "max2000_min10")})
SEED, NSPLIT, NBOOT, NPLAC, NRAND, MINPOS = 20261128, 20, 2000, 200, 50, 5


def build(a, b):
    da, db = L.load(a), L.load(b)
    da["grp"], db["grp"] = 0, 1
    da["gid"] = a + ":" + da["game_id"].astype(str); db["gid"] = b + ":" + db["game_id"].astype(str)
    d = pd.concat([da, db], ignore_index=True).sort_values(["gid", "perspective", "ply"]).reset_index(drop=True)
    feats = [f for f in L.FEATURES if d[f].std() > 0]
    key = (d["gid"] + "|" + d["perspective"]).to_numpy()
    tcode, tkeys = pd.factorize(key)
    has_next = np.r_[tcode[1:] == tcode[:-1], False]
    traj_gid = pd.Series(d["gid"].to_numpy()).groupby(tcode).first().to_numpy()
    traj_grp = pd.Series(d["grp"].to_numpy()).groupby(tcode).first().to_numpy()
    traj_len = np.bincount(tcode)
    return dict(d=d, feats=feats, X=d[feats].to_numpy(float), tcode=tcode, has_next=has_next,
                traj_gid=traj_gid, traj_grp=traj_grp, traj_len=traj_len, row_gid=d["gid"].to_numpy(),
                corpus_games={g: np.unique(d.loc[d.grp == g, "gid"]) for g in (0, 1)})


def split(B, seed):
    rng = np.random.default_rng(seed)
    tr = set()
    for g in (0, 1):
        G = B["corpus_games"][g]; tr |= set(rng.choice(G, len(G) // 2, replace=False))
    return tr


# ---------- rappresentazioni: fit sulle posizioni di training, senza etichette ----------
def rep_pca(Xtr, cols):
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd == 0] = 1; Z = (Xtr - mu) / sd
    _, s, vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    return dict(mu=mu, sd=sd, zm=Z.mean(0), W=vt[:2].T, evr=(s[:2] ** 2 / (s ** 2).sum()).tolist())


def rep_cols(Xtr, idx):
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd == 0] = 1
    W = np.zeros((Xtr.shape[1], len(idx)))
    for k, j in enumerate(idx): W[j, k] = 1
    return dict(mu=mu, sd=sd, zm=np.zeros(Xtr.shape[1]), W=W)


def rep_random(Xtr, rng):
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd == 0] = 1
    Q, _ = np.linalg.qr(rng.standard_normal((Xtr.shape[1], 2)))
    return dict(mu=mu, sd=sd, zm=((Xtr - mu) / sd).mean(0), W=Q)


def project(B, rep):
    return ((B["X"] - rep["mu"]) / rep["sd"] - rep["zm"]) @ rep["W"]


def cells(P, trmask_rows):
    if P.shape[1] == 1:
        q = np.quantile(P[trmask_rows, 0], np.arange(1, 16) / 16)
        return np.digitize(P[:, 0], q)
    qx = np.quantile(P[trmask_rows, 0], [.25, .5, .75]); qy = np.quantile(P[trmask_rows, 1], [.25, .5, .75])
    return np.digitize(P[:, 0], qx) * 4 + np.digitize(P[:, 1], qy)


def traj_features(B, P, cell):
    """occupazione (16) + velocita' media per cella e dimensione (16 x k), per traiettoria."""
    t, nt = B["tcode"], len(B["traj_len"])
    occ = np.bincount(t * 16 + cell, minlength=nt * 16).reshape(nt, 16) / B["traj_len"][:, None]
    hn = B["has_next"]
    V = np.roll(P, -1, axis=0) - P
    tc = t[hn] * 16 + cell[hn]
    n = np.bincount(tc, minlength=nt * 16)
    vel = [np.bincount(tc, weights=V[hn, k], minlength=nt * 16) / np.maximum(n, 1) for k in range(P.shape[1])]
    return np.column_stack([occ] + [v.reshape(nt, 16) for v in vel])


def fit_predict(F, ytraj, trmask, temask):
    mu, sd = F[trmask].mean(0), F[trmask].std(0); sd[sd == 0] = 1
    clf = LogisticRegression(C=1.0, max_iter=2000).fit((F[trmask] - mu) / sd, ytraj[trmask])
    return clf.predict_proba((F[temask] - mu) / sd)[:, 1]


def game_auc(B, prob, temask, y_game=None):
    g = pd.Series(prob).groupby(B["traj_gid"][temask]).mean()
    yg = pd.Series(B["traj_grp"][temask]).groupby(B["traj_gid"][temask]).first().reindex(g.index)
    return g, yg


def run_split(B, seed, methods, extra=False, rng=None):
    tr = split(B, seed)
    tr_rows = np.isin(B["row_gid"], list(tr))
    tr_traj = np.isin(B["traj_gid"], list(tr)); ok = B["traj_len"] >= MINPOS
    trm, tem = tr_traj & ok, ~tr_traj & ok
    y = B["traj_grp"]
    res, probs = {}, {}
    for name, fn in methods.items():
        reps = fn(B["X"][tr_rows]); reps = reps if isinstance(reps, list) else [reps]
        F = np.column_stack([traj_features(B, P, cells(P, tr_rows)) for P in [project(B, rp) for rp in reps]])
        rep = reps[0]
        pr = fit_predict(F, y, trm, tem)
        g, yg = game_auc(B, pr, tem)
        res[name] = dict(AUC=float(roc_auc_score(yg, g)), n_features=int(F.shape[1]))
        if "evr" in rep: res[name]["evr"] = rep["evr"]
        probs[name] = (g, yg, F)
    if extra:
        return res, probs, (trm, tem, tr_rows)
    return res


if __name__ == "__main__":
    t0 = time.time(); out = {}
    for a, b in (("depth1", "depth6"), ("depth3", "depth6")):
        B = build(a, b); f = B["feats"]
        methods = {"A_pca_map": lambda X: rep_pca(X, f),
                   "B_mobility": lambda X: rep_cols(X, [f.index("mobility")]),
                   "C_mobility_material": lambda X: rep_cols(X, [f.index("mobility"), f.index("material")]),
                   # deviazione D1 (post hoc, dichiarata): la mappa aggiunge informazione a mobilita' / mobilita' + materiale?
                   "AB_map_plus_mobility": lambda X: [rep_pca(X, f), rep_cols(X, [f.index("mobility")])],
                   "AC_map_plus_mob_mat": lambda X: [rep_pca(X, f), rep_cols(X, [f.index("mobility"), f.index("material")])]}
        r = {"n_games": {"total": int(len(np.unique(B["traj_gid"]))), "features": f}}
        main, probs, (trm, tem, tr_rows) = run_split(B, SEED, methods, extra=True)
        r["main_split"] = main
        # bootstrap delle partite di test, stratificato per corpus, appaiato fra metodi
        rng = np.random.default_rng(SEED)
        g0 = probs["A_pca_map"][0].index.to_numpy(); yg = probs["A_pca_map"][1].to_numpy()
        P = {m: probs[m][0].reindex(g0).to_numpy() for m in methods}
        idx0, idx1 = np.where(yg == 0)[0], np.where(yg == 1)[0]
        boot = {m: [] for m in methods}
        for _ in range(NBOOT):
            ix = np.r_[rng.choice(idx0, len(idx0)), rng.choice(idx1, len(idx1))]
            for m in methods: boot[m].append(roc_auc_score(yg[ix], P[m][ix]))
        boot = {m: np.array(v) for m, v in boot.items()}
        r["bootstrap_ci95"] = {m: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for m, v in boot.items()}
        r["diff_main"] = {}
        for other in ("B_mobility", "C_mobility_material"):
            dlt = boot["A_pca_map"] - boot[other]
            r["diff_main"][f"A-{other}"] = dict(point=main["A_pca_map"]["AUC"] - main[other]["AUC"],
                                                ci95=[float(np.percentile(dlt, 2.5)), float(np.percentile(dlt, 97.5))])
        for comb, base in (("AB_map_plus_mobility", "B_mobility"), ("AC_map_plus_mob_mat", "C_mobility_material")):
            dlt = boot[comb] - boot[base]
            r["diff_main"][f"{comb}-{base}"] = dict(point=main[comb]["AUC"] - main[base]["AUC"],
                                                    ci95=[float(np.percentile(dlt, 2.5)), float(np.percentile(dlt, 97.5))])
        dlt = boot["C_mobility_material"] - boot["B_mobility"]
        r["diff_main"]["C-B_mobility"] = dict(point=main["C_mobility_material"]["AUC"] - main["B_mobility"]["AUC"],
                                              ci95=[float(np.percentile(dlt, 2.5)), float(np.percentile(dlt, 97.5))])
        print(a, b, "main", {m: round(v["AUC"], 3) for m, v in main.items()}, r["diff_main"], round(time.time() - t0), flush=True)
        # placebo comune: etichette permutate fra partite di training, stessa procedura
        y = B["traj_grp"]; trg = np.unique(B["traj_gid"][trm])
        gl = pd.Series(y[trm]).groupby(B["traj_gid"][trm]).first().reindex(trg).to_numpy()
        PRE = ("A_pca_map", "B_mobility", "C_mobility_material")
        plac = {m: [] for m in PRE}
        prng = np.random.default_rng(SEED + 1)
        for _ in range(NPLAC):
            perm = dict(zip(trg, prng.permutation(gl)))
            yp = y.copy(); yp[trm] = np.array([perm[g] for g in B["traj_gid"][trm]])
            for m in PRE:
                F = probs[m][2]
                pr = fit_predict(F, yp, trm, tem); g, ygg = game_auc(B, pr, tem)
                plac[m].append(roc_auc_score(ygg, g))
        r["placebo"] = {m: dict(median=float(np.median(v)), p95=float(np.percentile(v, 95)), max=float(np.max(v)), n=NPLAC) for m, v in plac.items()}
        print(a, b, "placebo", r["placebo"], round(time.time() - t0), flush=True)
        # piani casuali, stessa procedura, divisione principale
        rr = np.random.default_rng(SEED + 2)
        rnd = run_split(B, SEED, {f"rand{k}": (lambda X, s=k: rep_random(X, np.random.default_rng(SEED + 100 + s))) for k in range(NRAND)})
        ra = np.array([v["AUC"] for v in rnd.values()])
        r["random_planes"] = dict(n=NRAND, median=float(np.median(ra)), p5=float(np.percentile(ra, 5)), p95=float(np.percentile(ra, 95)),
                                  max=float(ra.max()), share_below_pca=float((ra < main["A_pca_map"]["AUC"]).mean()))
        print(a, b, "random", r["random_planes"], round(time.time() - t0), flush=True)
        # divisioni ripetute
        sp = [run_split(B, SEED + k, methods) for k in range(1, NSPLIT + 1)]
        AU = {m: np.array([s[m]["AUC"] for s in sp]) for m in methods}
        r["repeated_splits"] = {m: dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), min=float(v.min()), max=float(v.max())) for m, v in AU.items()}
        r["repeated_share_A_gt"] = {o: float((AU["A_pca_map"] > AU[o]).mean()) for o in ("B_mobility", "C_mobility_material")}
        r["repeated_increment"] = {f"{c}-{b_}": dict(mean=float((AU[c] - AU[b_]).mean()), sd=float((AU[c] - AU[b_]).std(ddof=1)),
                                                    share_pos=float((AU[c] > AU[b_]).mean()))
                                   for c, b_ in (("AB_map_plus_mobility", "B_mobility"), ("AC_map_plus_mob_mat", "C_mobility_material"))}
        r["repeated_mean_diff"] = {o: float((AU["A_pca_map"] - AU[o]).mean()) for o in ("B_mobility", "C_mobility_material")}
        r["criterion_adds"] = {o: bool(r["diff_main"][f"A-{o}"]["ci95"][0] > 0 and r["repeated_share_A_gt"][o] >= .8) for o in ("B_mobility", "C_mobility_material")}
        r["criterion_worse"] = {o: bool(r["diff_main"][f"A-{o}"]["ci95"][1] < 0) for o in ("B_mobility", "C_mobility_material")}
        out[f"{a}_vs_{b}"] = r
        print(a, b, "repeated", r["repeated_splits"], r["repeated_share_A_gt"], r["criterion_adds"], round(time.time() - t0), flush=True)
        json.dump(out, open("v4_final_chess.json", "w"), indent=1)
    out["design"] = dict(seed=SEED, n_splits=NSPLIT, n_boot=NBOOT, n_placebo=NPLAC, n_random_planes=NRAND, min_positions=MINPOS,
                         classifier="LogisticRegression L2 C=1", unit="game (mean of the two perspectives)",
                         grids="A, C: 4x4 training quartiles; B: 16 training quantile bins")
    json.dump(out, open("v4_final_chess.json", "w"), indent=1)
    print("FINE", round(time.time() - t0))
