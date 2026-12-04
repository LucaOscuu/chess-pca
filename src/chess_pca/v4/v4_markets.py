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


out = {"reproduction": {}, "P2": {}, "P3": {}, "P3e": {}, "P4": {}}
t0 = time.time()
for lab, F in SETS.items():
    sv = SAVE[(lab, True)]; train = set(sv["tr"])
    # riproduzione (stessa divisione; il placebo usa un RNG nuovo, quindi p95 può differire di poco)
    rep, (R, names, j, s, mp) = occupancy(D, lambda r: fit_map(r, F), train, MATCH)
    out["reproduction"][lab] = rep
    print(lab, "repro", rep, round(time.time() - t0), flush=True)
    # ---------- P2a: bootstrap dei mercati del test ----------
    test = R[~R.market.isin(train)]; V = test[names[j]].to_numpy() * s; res = test.res.to_numpy(); mk = test.market.to_numpy()
    um = np.unique(mk); idx = {m: np.where(mk == m)[0] for m in um}
    boots = []
    for _ in range(2000):
        pick = RNG.choice(um, len(um), replace=True); ix = np.concatenate([idx[m] for m in pick])
        w, l = res[ix] == 1, res[ix] == -1
        boots.append(100 * (V[ix][w].mean() - V[ix][l].mean()))
    boots = np.array(boots)
    p2 = {"P2a_bootstrap_markets": dict(ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))], n_boot=2000,
                                        n_test_markets=int(len(um)), holds=bool(np.percentile(boots, 2.5) > 0))}
    # ---------- P2b: leave-one-market-out ----------
    lomo = []
    for m in sorted(D.market.unique()):
        keep_rows = D.market.to_numpy() != m
        Dm = D[keep_rows]
        o, _ = occupancy(Dm, lambda r: fit_map(r, F), train - {m}, MATCH[keep_rows], perms=0)
        lomo.append(dict(market=m, gap=o["gap_test_pp"], region=o["region"]))
    g = np.array([x["gap"] for x in lomo])
    p2["P2b_leave_one_market_out"] = dict(n=len(g), min=float(g.min()), median=float(np.median(g)), max=float(g.max()),
                                         share_positive=float((g > 0).mean()), placebo_p95_ref=rep["placebo_p95"],
                                         regions=pd.Series([x["region"] for x in lomo]).value_counts().to_dict(),
                                         holds=bool((g > 0).all() and g.min() > rep["placebo_p95"]))
    out["P2"][lab] = p2
    print(lab, "P2", {k: {kk: vv for kk, vv in v.items() if kk != "regions"} for k, v in p2.items()}, round(time.time() - t0), flush=True)
    # ---------- P4: soglie ----------
    out["P4"][lab] = {}
    for tail in (15, 35):
        o, _ = occupancy(D, lambda r, tail=tail: fit_map(r, F, tail), train, MATCH)
        out["P4"][lab][f"tail{tail}"] = o
    out["P4"][lab]["tail25"] = rep
    out["P4"][lab]["stable"] = bool(all(v["gap_test_pp"] > 0 and v["p"] <= 0.05 for k, v in out["P4"][lab].items() if k.startswith("tail")))
    print(lab, "P4", {k: (round(v["gap_test_pp"], 2), v["p"]) for k, v in out["P4"][lab].items() if k.startswith("tail")}, flush=True)
    # ---------- P3 ----------
    out["P3"][lab] = {"P3c": {}}
    Dte = D[~D.market.isin(train)]
    Ste = ((Dte[F].to_numpy(float) - mp["mu"]) / mp["sd"] - mp["zm"]) @ mp["W"]
    for single in ("cash_rel", "trade_freq"):
        r3 = {}
        r3["P3a_single"], _ = occupancy(D, lambda r, c=single: fit_single(r, c), train, MATCH)
        r3["P3a_map"] = rep
        # P3b: regione della mappa dentro i quintili della misura singola
        qs = np.percentile(D[D.market.isin(train)][single].to_numpy(float), [20, 40, 60, 80])
        cell = np.digitize(D[single].to_numpy(float), qs)
        ind, nm = indicators(D, mp)
        T = pd.DataFrame(ind[MATCH], columns=nm); T["traj"] = D.traj.to_numpy()[MATCH]; T["cell"] = cell[MATCH]
        g2 = T.groupby(["traj", "cell"]); TT = g2[nm].mean(); TT = TT[g2.size() >= 2].reset_index()
        TT["market"] = TT.traj.map(traj_market); TT["res"] = TT.traj.map(traj_res); TT = TT[TT.res != 0]
        trm = TT.market.isin(train).to_numpy(); Vv = TT[nm].to_numpy(); cc = TT.cell.to_numpy()

        def wgap(cols, mask_w, mask_l):
            nw = np.bincount(cc[mask_w], minlength=5); nl = np.bincount(cc[mask_l], minlength=5)
            ok = (nw >= 20) & (nl >= 20)
            if not ok.any(): return np.full(len(cols), np.nan)
            G = np.array([[np.bincount(cc[mask_w], weights=Vv[mask_w, k], minlength=5)[c] / max(nw[c], 1) -
                           np.bincount(cc[mask_l], weights=Vv[mask_l, k], minlength=5)[c] / max(nl[c], 1) for c in range(5)] for k in cols]).T
            w = np.minimum(nw, nl) * ok
            return (G[ok] * w[ok, None]).sum(0) / w[ok].sum()

        def strat(resv):
            gtr = wgap(range(4), trm & (resv == 1), trm & (resv == -1)); jj = int(np.nanargmax(np.abs(gtr))); ss = np.sign(gtr[jj])
            return jj, ss, 100 * ss * wgap([jj], ~trm & (resv == 1), ~trm & (resv == -1))[0]
        resv = TT.res.to_numpy(); mkv = TT.market.to_numpy()
        # permutazione per traiettoria dentro mercato (una traiettoria ha più celle: si permuta l'esito della traiettoria)
        tr_list = TT.traj.to_numpy(); ut, inv = np.unique(tr_list, return_inverse=True)
        tres = pd.Series(resv, index=tr_list).groupby(level=0).first().reindex(ut).to_numpy()
        tmk = traj_market.reindex(ut).to_numpy(); tgroups = [np.where(tmk == m)[0] for m in np.unique(tmk)]
        jj, ss, ob = strat(resv)
        null = []
        for _ in range(PERMS):
            pr = tres.copy()
            for ix in tgroups: pr[ix] = RNG.permutation(pr[ix])
            null.append(strat(pr[inv])[2])
        null = np.array(null)
        r3["P3b_map_within_quintiles"] = dict(region=nm[jj], sign=float(ss), gap_test_pp=float(ob), placebo_p95=float(np.nanpercentile(null, 95)),
                                              p=float(((null >= ob).sum() + 1) / (PERMS + 1)))
        r3["adds"] = bool(ob > 0 and r3["P3b_map_within_quintiles"]["p"] <= 0.05)
        out["P3"][lab][single] = r3
        xs = Dte[single].to_numpy(float)
        out["P3"][lab]["P3c"][single] = dict(corr_PC1=float(np.corrcoef(Ste[:, 0], xs)[0, 1]), corr_PC2=float(np.corrcoef(Ste[:, 1], xs)[0, 1]))
        print(lab, single, {k: (v if not isinstance(v, dict) else {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()}) for k, v in r3.items()}, round(time.time() - t0), flush=True)
    out["P3"][lab]["P3c"]["note"] = "posizioni del test, mappa stimata sul training (divisione di riferimento)"


# ---------- flussi: P2c e P3e ----------
def field_dist_np(cell, v, lab, minc=30, nc=16):
    a, b = lab, ~lab
    na, nb = np.bincount(cell[a], minlength=nc), np.bincount(cell[b], minlength=nc)
    w = np.minimum(na, nb); good = (na >= minc) & (nb >= minc)
    d2 = np.zeros(nc)
    for k in range(v.shape[1]):
        fa = np.bincount(cell[a], weights=v[a, k], minlength=nc) / np.maximum(na, 1)
        fb = np.bincount(cell[b], weights=v[b, k], minlength=nc) / np.maximum(nb, 1)
        d2 += (fa - fb) ** 2
    return float((w[good] * d2[good]).sum() / w[good].sum())


def flow_setup(Dx, F, single=None):
    E = Dx.sort_values(["traj", "period"]).reset_index(drop=True)
    if single is None:
        X = E[F].to_numpy(float); mu, sd = X.mean(0), X.std(0); sd[sd == 0] = 1; Z = (X - mu) / sd; zm = Z.mean(0)
        _, _, vt = np.linalg.svd(Z - zm, full_matrices=False); P = (Z - zm) @ vt[:2].T
    else:
        x = E[single].to_numpy(float); P = ((x - x.mean()) / x.std())[:, None]
    nxt = (E.traj.shift(-1) == E.traj).to_numpy()
    v = np.roll(P, -1, axis=0) - P
    if single is None:
        qx, qy = np.quantile(P[nxt, 0], [.25, .5, .75]), np.quantile(P[nxt, 1], [.25, .5, .75])
        cell = np.digitize(P[:, 0], qx) * 4 + np.digitize(P[:, 1], qy)
    else:
        cell = np.digitize(P[:, 0], np.quantile(P[nxt, 0], np.arange(1, 16) / 16))
    return E[nxt].reset_index(drop=True), cell[nxt], v[nxt]


def flow_test(E, cell, v, labcol, groupcol, perms):
    tl = E.groupby("traj")[labcol].first(); tg = E.groupby("traj")[groupcol].first()
    ut = tl.index.to_numpy(); inv = pd.Index(ut).get_indexer(E.traj)
    lab0 = tl.to_numpy().astype(bool); groups = [np.where(tg.to_numpy() == g)[0] for g in np.unique(tg.to_numpy())]
    obs = field_dist_np(cell, v, lab0[inv])
    null = []
    for _ in range(perms):
        pl = lab0.copy()
        for ix in groups: pl[ix] = RNG.permutation(pl[ix])
        null.append(field_dist_np(cell, v, pl[inv]))
    null = np.array(null)
    return dict(ratio=obs / float(np.median(null)), p=float(((null >= obs).sum() + 1) / (perms + 1)), dist=obs)


D["rep2"] = D.rep == 2
D["pl"] = D.traj.str.split(":").str[0]
for lab, F in SETS.items():
    # P3e: mappa vs misure singole sui contrasti di T3
    out["P3e"][lab] = {}
    for contrast, (lc, gc) in {"skill": ("skill_hi", "market"), "rep": ("rep2", "pl")}.items():
        r = {}
        E, c, v = flow_setup(D, F); r["map"] = flow_test(E, c, v, lc, gc, 300)
        for single in ("cash_rel", "trade_freq"):
            E, c, v = flow_setup(D, F, single); r[single] = flow_test(E, c, v, lc, gc, 300)
        for single in ("cash_rel", "trade_freq"):
            m, s = r["map"], r[single]
            r[f"adds_vs_{single}"] = bool(m["p"] <= 0.05 and (m["ratio"] >= 1.5 * s["ratio"] or s["p"] > 0.05))
        out["P3e"][lab][contrast] = r
        print(lab, "P3e", contrast, {k: (round(v_["ratio"], 2), round(v_["p"], 4)) if isinstance(v_, dict) else v_ for k, v_ in r.items()}, round(time.time() - t0), flush=True)
    # P2c: leave-one-market-out sul flusso abilità (mappa rifatta), 100 permutazioni
    ratios = []
    for m in sorted(D.market.unique()):
        E, c, v = flow_setup(D[D.market != m], F)
        ratios.append(flow_test(E, c, v, "skill_hi", "market", 100)["ratio"])
    ratios = np.array(ratios)
    out["P2"][lab]["P2c_flow_skill_lomo"] = dict(n=len(ratios), min=float(ratios.min()), median=float(np.median(ratios)), max=float(ratios.max()),
                                                 perms=100, holds=bool((ratios > 2).all()))
    print(lab, "P2c", out["P2"][lab]["P2c_flow_skill_lomo"], round(time.time() - t0), flush=True)

out["design"] = dict(seed=20261122, perms_occ=PERMS, boot=2000, split="occ_maps.pkl (analisi_mercati_save.py)", matched="wealth_rel in [0.9, 1.1]",
                     min_obs_traj=3, trade_freq="n_bid + n_ask (log1p)", p3b_min_obs_traj_cell=2)
json.dump(out, open(f"{WORK}/v4_markets.json", "w"), indent=1)
print("FINE", round(time.time() - t0))
