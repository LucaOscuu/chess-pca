"""V4 — mercati (Huber et al. 2024): P2 (dipendenza fra trader), P3 mercati (mappa vs misure singole), P3e mercati, P4 mercati.
Criteri: paper/v4/PIANO_V4.md (correzione del 22/11/2026, 12:25, scritta prima del lancio).
Riusa la procedura di src/chess_pca/mercati/analisi_mercati_save.py (T2, T3) e la divisione salvata in occ_maps.pkl."""
import json, pickle, sys, time
import numpy as np, pandas as pd

WORK = sys.argv[1] if len(sys.argv) > 1 else "work/mercati"
D = pd.read_parquet(f"{WORK}/panel.parquet")
FULL = ['assets_rel', 'cash_rel', 'wealth_rel', 'n_bid', 'n_ask', 'mkt_frac', 'cancel', 'bid_dev', 'ask_dev',
        'buy_q', 'sell_q', 'buy_dev', 'sell_dev']
BEHAV = ['assets_rel', 'n_bid', 'n_ask', 'mkt_frac', 'cancel', 'bid_dev', 'ask_dev', 'buy_q', 'sell_q']
SETS = {"completo": FULL, "solo_comportamento": BEHAV}
for c in FULL:  # winsorizzazione 1-99, come nell'originale
    lo, hi = D[c].quantile([.01, .99]); D[c] = D[c].clip(lo, hi)
D["market"] = D.slab + ":" + D.mlab
D["skill_hi"] = D.skills > D.groupby("market").skills.transform("median")
D["trade_freq"] = D.n_bid + D.n_ask
SAVE = pickle.load(open(f"{WORK}/occ_maps.pkl", "rb"))
REG = ["PC1_low", "PC1_high", "PC2_low", "PC2_high"]
RNG = np.random.default_rng(20261122)
PERMS = 1000
MATCH = (D.wealth_rel.between(0.9, 1.1)).to_numpy()
traj_market = D.groupby("traj").market.first()
traj_res = D.groupby("traj").result_num.first()


def fit_map(rows, F, tail=25):
    X = rows[F].to_numpy(float); mu, sd = X.mean(0), X.std(0); sd[sd == 0] = 1
    Z = (X - mu) / sd; zm = Z.mean(0)
    _, _, vt = np.linalg.svd(Z - zm, full_matrices=False); W = vt[:2].T
    S = (Z - zm) @ W
    q = np.percentile(S, [tail, 100 - tail], axis=0)
    return dict(kind="pca", mu=mu, sd=sd, zm=zm, W=W, q=q, F=F)


def fit_single(rows, col, tail=25):
    return dict(kind="single", col=col, q=np.percentile(rows[col].to_numpy(float), [tail, 100 - tail]))


def indicators(rows, mp):
    if mp["kind"] == "pca":
        S = ((rows[mp["F"]].to_numpy(float) - mp["mu"]) / mp["sd"] - mp["zm"]) @ mp["W"]; q = mp["q"]
        return np.column_stack([S[:, 0] < q[0, 0], S[:, 0] > q[1, 0], S[:, 1] < q[0, 1], S[:, 1] > q[1, 1]]).astype(float), REG
    x = rows[mp["col"]].to_numpy(float); q = mp["q"]
    return np.column_stack([x < q[0], x > q[1]]).astype(float), [f"{mp['col']}_low", f"{mp['col']}_high"]


def residence(rows, mp, keep):
    ind, names = indicators(rows, mp)
    T = pd.DataFrame(ind[keep], columns=names); T["traj"] = rows.traj.to_numpy()[keep]
    g = T.groupby("traj"); R = g[names].mean(); R = R[g.size() >= 3]
    R = R.join(traj_market.rename("market")).join(traj_res.rename("res"))
    return R[R.res != 0], names


def sel_test(R, names, train, res):
    trm = R.market.isin(train).to_numpy(); V = R[names].to_numpy()
    g = V[trm & (res == 1)].mean(0) - V[trm & (res == -1)].mean(0); j = int(np.argmax(np.abs(g))); s = np.sign(g[j])
    return j, s, 100 * s * (V[~trm & (res == 1), j].mean() - V[~trm & (res == -1), j].mean())


def perm_within_market(res, mk_codes, groups):
    rp = res.copy()
    for ix in groups:
        rp[ix] = RNG.permutation(rp[ix])
    return rp


def occupancy(rows, mp_fn, train, keep, perms=PERMS):
    mp = mp_fn(rows[rows.market.isin(train)])
    R, names = residence(rows, mp, keep)
    res = R.res.to_numpy(); mk = R.market.to_numpy()
    groups = [np.where(mk == m)[0] for m in np.unique(mk)]
    j, s, obs = sel_test(R, names, train, res)
    null = np.array([sel_test(R, names, train, perm_within_market(res, mk, groups))[2] for _ in range(perms)]) if perms else np.array([np.nan])
    return dict(region=names[j], sign=float(s), gap_test_pp=float(obs), placebo_p95=float(np.nanpercentile(null, 95)),
                p=float(((null >= obs).sum() + 1) / (perms + 1)) if perms else None, n_test=int((~R.market.isin(train)).sum())), (R, names, j, s, mp)


