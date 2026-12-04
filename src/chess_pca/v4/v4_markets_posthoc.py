"""POST HOC (dichiarato, dopo la verifica indipendente del 22/11/2026): controlli su P3 mercati.
(a) bootstrap appaiato per mercato della differenza mappa - misura singola (P3a), regioni fissate dal training;
(b) P3b con soglia di 3 periodi per traiettoria x cella (quella di P1a nel piano) e permutazione per trader;
(c) mappe 'pulite': solo comportamento senza n_bid e n_ask (confronto con la frequenza degli ordini) e senza assets_rel (confronto con la cassa)."""
import json, sys
sys.argv = [sys.argv[0], "work/mercati"]
exec(open(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "v4_core.py")).read())
out = {"note": "POST HOC, non nel piano; vedi REGISTRO_V4.md"}

def region_traj_values(rows, mp, keep, train, j=None, s=None):
    R, names = residence(rows, mp, keep)
    res = R.res.to_numpy()
    if j is None:
        j, s, _ = sel_test(R, names, train, res)
    te = ~R.market.isin(train).to_numpy()
    return R[te], names[j], s

def p3b(F, single, split_lab, min_obs=3, perms=2000):
    train = set(SAVE[(split_lab, True)]["tr"])
    mp = fit_map(D[D.market.isin(train)], F)
    qs = np.percentile(D[D.market.isin(train)][single].to_numpy(float), [20, 40, 60, 80])
    cell = np.digitize(D[single].to_numpy(float), qs)
    ind, nm = indicators(D, mp)
    T = pd.DataFrame(ind[MATCH], columns=nm); T["traj"] = D.traj.to_numpy()[MATCH]; T["cell"] = cell[MATCH]
    g2 = T.groupby(["traj", "cell"]); TT = g2[nm].mean(); TT = TT[g2.size() >= min_obs].reset_index()
    TT["market"] = TT.traj.map(traj_market); TT["res"] = TT.traj.map(traj_res); TT = TT[TT.res != 0]
    trm = TT.market.isin(train).to_numpy(); Vv = TT[nm].to_numpy(); cc = TT.cell.to_numpy()
    def wgap(cols, mw, ml):
        nw = np.bincount(cc[mw], minlength=5); nl = np.bincount(cc[ml], minlength=5); ok = (nw >= 20) & (nl >= 20)
        if not ok.any(): return np.full(len(cols), np.nan)
        G = np.array([[np.bincount(cc[mw], weights=Vv[mw, k], minlength=5)[c] / max(nw[c], 1) - np.bincount(cc[ml], weights=Vv[ml, k], minlength=5)[c] / max(nl[c], 1) for c in range(5)] for k in cols]).T
        w = np.minimum(nw, nl) * ok; return (G[ok] * w[ok, None]).sum(0) / w[ok].sum()
    def strat(r):
        gtr = wgap(range(4), trm & (r == 1), trm & (r == -1)); jj = int(np.nanargmax(np.abs(gtr))); ss = np.sign(gtr[jj])
        return jj, ss, 100 * ss * wgap([jj], ~trm & (r == 1), ~trm & (r == -1))[0]
    resv = TT.res.to_numpy(); jj, ss, ob = strat(resv)
    # permutazione per trader dentro mercato: l'esito di ciascuna ripetizione del trader segue il trader
    tr = TT.traj.to_numpy(); pl = pd.Series(tr).str.split(":").str[0].to_numpy()
    tres = pd.Series(resv, index=tr).groupby(level=0).first()
    ptr = pd.Series(tres.index).str.split(":").str[0].to_numpy(); reps = pd.Series(tres.index).str.split(":").str[1].to_numpy()
    pmk = traj_market.reindex(tres.index).to_numpy()
    traders = pd.DataFrame({"pl": ptr, "mk": pmk}).drop_duplicates("pl")
    null = []
    for _ in range(perms):
        newpl = {}
        for m, grp in traders.groupby("mk"):
            a = grp.pl.to_numpy(); newpl.update(dict(zip(a, RNG.permutation(a))))
        # il trader x riceve gli esiti del trader newpl[x], ripetizione per ripetizione
        lookup = tres.to_dict()
        pr = np.array([lookup.get(newpl[p] + ":" + r, np.nan) for p, r in zip(ptr, reps)])
        prmap = dict(zip(tres.index, pr))
        rr = np.array([prmap[t] for t in tr])
        okm = ~np.isnan(rr)
        rr = np.where(okm, rr, 0)
        null.append(strat(rr)[2])
    null = np.array(null)
    return dict(region=nm[jj], sign=float(ss), gap_test_pp=float(ob), p=float(((null >= ob).sum() + 1) / (perms + 1)), placebo_p95=float(np.nanpercentile(null, 95)), min_obs=min_obs, perm_unit="trader")

# (a) bootstrap appaiato della differenza (P3a)
A = {}
for lab, F in SETS.items():
    train = set(SAVE[(lab, True)]["tr"])
    Rm, regm, sm = region_traj_values(D, fit_map(D[D.market.isin(train)], F), MATCH, train)
    for single in ("cash_rel", "trade_freq"):
        Rs, regs, ssg = region_traj_values(D, fit_single(D[D.market.isin(train)], single), MATCH, train)
        J = Rm[[regm, "market", "res"]].rename(columns={regm: "m"}).join(Rs[[regs]].rename(columns={regs: "s"}), how="inner")
        J["m"] *= sm; J["s"] *= ssg
        mk = J.market.to_numpy(); um = np.unique(mk); idx = {m: np.where(mk == m)[0] for m in um}
        def diff(ix):
            w, l = J.res.to_numpy()[ix] == 1, J.res.to_numpy()[ix] == -1
            return 100 * ((J.m.to_numpy()[ix][w].mean() - J.m.to_numpy()[ix][l].mean()) - (J.s.to_numpy()[ix][w].mean() - J.s.to_numpy()[ix][l].mean()))
        obs = diff(np.arange(len(J)))
        bs = np.array([diff(np.concatenate([idx[m] for m in RNG.choice(um, len(um), replace=True)])) for _ in range(2000)])
        A[f"{lab}|{single}"] = dict(diff_pp=float(obs), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], n_traj=int(len(J)))
out["a_paired_bootstrap_difference"] = A
print("a", json.dumps(A, indent=0), flush=True)
# (b) P3b soglia 3, permutazione per trader
out["b_p3b_min3_trader"] = {f"{lab}|{single}": p3b(F, single, lab) for lab, F in SETS.items() for single in ("cash_rel", "trade_freq")}
print("b", json.dumps(out["b_p3b_min3_trader"], indent=0), flush=True)
# (c) mappe pulite (solo comportamento)
CLEAN = {"beh_no_orders|trade_freq": [f for f in BEHAV if f not in ("n_bid", "n_ask")],
         "beh_no_assets|cash_rel": [f for f in BEHAV if f != "assets_rel"]}
C = {}
for key, F2 in CLEAN.items():
    single = key.split("|")[1]
    train = set(SAVE[("solo_comportamento", True)]["tr"])
    occ, _ = occupancy(D, lambda r, F2=F2: fit_map(r, F2), train, MATCH, perms=1000)
    C[key] = dict(features=F2, P3a_map=occ, P3b=p3b(F2, single, "solo_comportamento"))
out["c_clean_maps"] = C
print("c", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "features"} for k, v in C.items()}, indent=0), flush=True)
json.dump(out, open("work/mercati/v4_markets_posthoc.json", "w"), indent=1)
print("FINE")
