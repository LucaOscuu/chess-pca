"""P1 — fase della partita e posizione (PIANO_V4.md, P1a e P1b)."""
import sys, json, time
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np, pandas as pd
import v4lib as L

PERMS = 1000
out = {}
for name in ("full", "depth6"):
    t = time.time()
    d = L.load(name)
    feats = [f for f in L.FEATURES if d[f].std() > 0]
    spf = lambda tr: L.fit_space(tr, feats)
    r = {}
    # P1a gap stratificato mossa x materiale (tutte le posizioni)
    r["P1a_stratified"] = L.stratified_test(d, spf, L.move_material_cell, perms=PERMS)
    # riferimento: gap a materiale appaiato originale
    ref, sp, train = L.occupancy_test(d, spf, rows_filter=L.matched, perms=PERMS)
    r["ref_material_matched"] = ref
    for p in "WB":
        if r["P1a_stratified"][p] and ref[p]:
            r["P1a_stratified"][p]["ratio_to_matched"] = r["P1a_stratified"][p]["signed_gap_test_pp"] / ref[p]["signed_gap_test_pp"]
    # P1b fasi, a materiale appaiato
    phases = {"moves_1_20": (1, 20), "moves_21_40": (21, 40), "moves_41_plus": (41, 10**6)}
    r["P1b_phases"] = {}
    for lab, (a, b) in phases.items():
        filt = lambda x, a=a, b=b: (x["move_num"].between(a, b).to_numpy()) & L.matched(x)
        o, _, _ = L.occupancy_test(d, spf, rows_filter=filt, perms=PERMS)
        r["P1b_phases"][lab] = o
    # Figura: gap per fascia di mossa, regione e segno fissati dal riferimento (training), posizioni appaiate
    rng, train = L.split(d)
    sp = spf(d[d["game_id"].isin(train)])
    wr = L.white_results(d)
    bins = list(zip(L.MOVE_BINS[:-1], L.MOVE_BINS[1:]))
    fig = {}
    rows_all = d[L.matched(d)]
    for p in "WB":
        j = L.REGIONS.index(ref[p]["region"]); s = ref[p]["sign_train"]
        fig[p] = []
        for lo, hi in bins:
            rows = rows_all[(rows_all["move_num"] > lo) & (rows_all["move_num"] <= hi)]
            R, names = L.residence(rows, sp, min_plies=3)
            R = R[R["perspective"] == p]
            te = ~R["game_id"].isin(train).to_numpy()
            def gap(wres):
                res = R["game_id"].map(wres).to_numpy(); res = res if p == "W" else -res
                v = R[names[j]].to_numpy()
                w, l = te & (res == 1), te & (res == -1)
                if min(w.sum(), l.sum()) < 20: return np.nan, int(w.sum()), int(l.sum())
                return 100 * s * (v[w].mean() - v[l].mean()), int(w.sum()), int(l.sum())
            g, nw, nl = gap(wr)
            null = []
            r2 = np.random.default_rng(L.SEED + int(lo if np.isfinite(lo) else 99))
            for _ in range(500):
                null.append(gap(pd.Series(r2.permutation(wr.to_numpy()), index=wr.index))[0])
            null = np.array(null)
            fig[p].append(dict(bin=f"{int(lo)+1}-{'inf' if not np.isfinite(hi) else int(hi)}", gap_pp=None if np.isnan(g) else float(g),
                               n_win=nw, n_loss=nl,
                               null_p2_5=float(np.nanpercentile(null, 2.5)) if np.isfinite(null).any() else None,
                               null_p97_5=float(np.nanpercentile(null, 97.5)) if np.isfinite(null).any() else None,
                               p_one_sided=float((np.sum(null >= g) + 1) / (np.isfinite(null).sum() + 1)) if not np.isnan(g) else None))
    r["fig_by_move_bin_matched"] = fig
    r["n_games"] = int(d["game_id"].nunique())
    out[name] = r
    print(name, "done", round(time.time() - t), "s", flush=True)
out["design"] = dict(perms=PERMS, seed=L.SEED, move_bins=str(L.MOVE_BINS), material_bins=str(L.MAT_BINS),
                     min_pos_cell=3, min_n_cell=20, matched="|material|<=50", fig_perms=500, fig_min_plies=3)
json.dump(out, open("v4_P1_phase.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "design"}, indent=1)[:6000])
