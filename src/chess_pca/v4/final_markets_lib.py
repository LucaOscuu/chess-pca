"""Punto 2 (mail 28/11/2026) — mercati: T1 (angolo fra mappe) e T3 (flusso) per abilita' e ripetizione con permutazioni
che rispettano la struttura per mercato e per trader. Criteri: PREREG_V4_CONTROLLI_FINALI.md, Punto 2.
Statistiche osservate identiche a src/chess_pca/mercati/analisi_mercati_save.py; cambia solo lo schema del null."""
import json, sys, time
import numpy as np, pandas as pd
from scipy.linalg import subspace_angles

WORK = sys.argv[1] if len(sys.argv) > 1 else "work/mercati"
PERMS = 1000
RNG = np.random.default_rng(20261128)
D = pd.read_parquet(f"{WORK}/panel.parquet")
FULL = ['assets_rel', 'cash_rel', 'wealth_rel', 'n_bid', 'n_ask', 'mkt_frac', 'cancel', 'bid_dev', 'ask_dev',
        'buy_q', 'sell_q', 'buy_dev', 'sell_dev']
BEHAV = ['assets_rel', 'n_bid', 'n_ask', 'mkt_frac', 'cancel', 'bid_dev', 'ask_dev', 'buy_q', 'sell_q']
for c in FULL:
    lo, hi = D[c].quantile([.01, .99]); D[c] = D[c].clip(lo, hi)
D["market"] = D.slab + ":" + D.mlab
D["skill_hi"] = D.skills > D.groupby("market").skills.transform("median")
D["rep2"] = D.rep == 2
D["trader"] = D.traj.str.split(":").str[0]
D = D.sort_values(["traj", "period"]).reset_index(drop=True)

out = {"structure": {
    "n_markets": int(D.market.nunique()), "n_traders": int(D.trader.nunique()), "n_traj": int(D.traj.nunique()),
    "markets_per_trader_max": int(D.groupby("trader").market.nunique().max()),
    "reps_per_market": D.groupby("market").rep.nunique().value_counts().to_dict(),
    "traders_per_market": D.groupby("market").trader.nunique().describe().round(2).to_dict(),
    "same_traders_both_reps_share": float((D.groupby(["market", "rep"]).trader.apply(frozenset).unstack().apply(lambda r: r.iloc[0] == r.iloc[-1], axis=1)).mean()),
    "skill_label_constant_within_trader": bool((D.groupby("trader").skill_hi.nunique() == 1).all())}}


# unita': traiettorie (trader x rep). Indici per costruire le etichette permutate.
traj = D.traj.to_numpy(); tcode, tkeys = pd.factorize(traj)
T = D.groupby(tcode).agg(trader=("trader", "first"), market=("market", "first"), rep2=("rep2", "first"), skill=("skill_hi", "first"))
tr_code, tr_keys = pd.factorize(T.trader)
tr_market = pd.Series(T.market.to_numpy()).groupby(tr_code).first().to_numpy()
tr_skill = pd.Series(T.skill.to_numpy()).groupby(tr_code).first().to_numpy().astype(bool)
mk_code_traj, mk_keys = pd.factorize(T.market)
traj_rep2 = T.rep2.to_numpy().astype(bool)
traj_skill = T.skill.to_numpy().astype(bool)
mk_groups_traj = [np.where(mk_code_traj == m)[0] for m in range(len(mk_keys))]
tr_mk_code = pd.Index(mk_keys).get_indexer(tr_market)
mk_groups_trader = [np.where(tr_mk_code == m)[0] for m in range(len(mk_keys))]
trader_groups_traj = [np.where(tr_code == k)[0] for k in range(len(tr_keys))]


def perm_labels(kind):
    """etichette per traiettoria sotto ciascuno schema di permutazione."""
    if kind == "skill_old":        # vecchio: fra traiettorie dentro mercato
        l = traj_skill.copy()
        for ix in mk_groups_traj: l[ix] = RNG.permutation(l[ix])
        return l
    if kind == "skill_new":        # nuovo: fra trader dentro mercato, le due ripetizioni insieme
        s = tr_skill.copy()
        for ix in mk_groups_trader: s[ix] = RNG.permutation(s[ix])
        return s[tr_code]
    if kind == "rep_old":          # vecchio: scambio dentro trader, indipendente fra trader
        l = traj_rep2.copy()
        for ix in trader_groups_traj: l[ix] = RNG.permutation(l[ix])
        return l
    if kind == "rep_new":          # nuovo: un solo scambio per mercato (tutti i trader del mercato insieme)
        flip = RNG.random(len(mk_keys)) < .5
        return traj_rep2 ^ flip[mk_code_traj]
    raise ValueError(kind)


def plane(X):
    mu, sd = X.mean(0), X.std(0); sd[sd == 0] = 1; Z = (X - mu) / sd
    _, _, vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False); return vt[:2].T


def angle(X, lab_rows):
    return float(np.degrees(subspace_angles(plane(X[lab_rows]), plane(X[~lab_rows]))).max())


def field_dist(cell, v, lab, minc=30, nc=16):
    a, b = lab, ~lab
    na, nb = np.bincount(cell[a], minlength=nc), np.bincount(cell[b], minlength=nc)
    w = np.minimum(na, nb); good = (na >= minc) & (nb >= minc)
    d2 = np.zeros(nc)
    for k in range(v.shape[1]):
        fa = np.bincount(cell[a], weights=v[a, k], minlength=nc) / np.maximum(na, 1)
        fb = np.bincount(cell[b], weights=v[b, k], minlength=nc) / np.maximum(nb, 1)
        d2 += (fa - fb) ** 2
    return float((w[good] * d2[good]).sum() / w[good].sum())


def summarize(obs, null):
    null = np.array(null)
    return dict(obs=obs, null_median=float(np.median(null)), null_p95=float(np.percentile(null, 95)),
                ratio=obs / float(np.median(null)), p=float(((null >= obs).sum() + 1) / (len(null) + 1)), n_perm=len(null))




def prepare(F):
    """mappa e celle del flusso sull'intero pannello, come in final_markets.py."""
    X = D[F].to_numpy(float)
    mu, sd = X.mean(0), X.std(0); sd[sd == 0] = 1; Z = (X - mu) / sd
    W = plane(X); P = (Z - Z.mean(0)) @ W
    nxt = np.r_[tcode[1:] == tcode[:-1], False]
    V = np.roll(P, -1, axis=0) - P
    qx, qy = np.quantile(P[nxt, 0], [.25, .5, .75]), np.quantile(P[nxt, 1], [.25, .5, .75])
    cell = (np.digitize(P[:, 0], qx) * 4 + np.digitize(P[:, 1], qy))[nxt]
    return X, cell, V[nxt], tcode[nxt]
