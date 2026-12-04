"""P3 (scacchi) — cosa aggiunge la mappa rispetto alla sola mobilità (PIANO_V4.md, P3a-P3d)."""
import sys, json, time
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np, pandas as pd
import v4lib as L

PERMS = 1000
SINGLE = "mobility"
out = {}
for name in ("full", "depth6"):
    t = time.time()
    d = L.load(name)
    feats = [f for f in L.FEATURES if d[f].std() > 0]
    pca_fn = lambda tr: L.fit_space(tr, feats)
    one_fn = lambda tr: L.fit_single(tr, SINGLE)
    r = {}
    # P3a: mappa a una dimensione vs mappa PCA, stessa divisione, materiale appaiato
    r["P3a_pca"], sp_pca, train = L.occupancy_test(d, pca_fn, rows_filter=L.matched, perms=PERMS)
    r["P3a_single"], sp_one, _ = L.occupancy_test(d, one_fn, rows_filter=L.matched, perms=PERMS)
    # P3b: gap della regione della mappa dentro i quintili di mobilità (soglie dal training), posizioni appaiate
    def mob_quintile(rows, train_rows):
        q = np.percentile(train_rows[SINGLE].to_numpy(float), [20, 40, 60, 80])
        return np.digitize(rows[SINGLE].to_numpy(float), q)
    r["P3b_pca_within_mobility_quintiles"] = L.stratified_test(d, pca_fn, mob_quintile, rows_filter=L.matched, perms=PERMS)
    # variante: quintili di mobilità x fascia di mossa (tutte e due tenute fisse)
    def mob_q_move(rows, train_rows):
        return mob_quintile(rows, train_rows) * 100 + np.digitize(rows["move_num"].to_numpy(), L.MOVE_BINS[1:-1], right=True)
    r["P3b_pca_within_mobility_x_move"] = L.stratified_test(d, pca_fn, mob_q_move, rows_filter=L.matched, perms=PERMS)
    # P3c: quanto la mappa è la mobilità (posizioni del test)
    te = d[~d["game_id"].isin(train)]
    S = L.scores(te, sp_pca)
    m = te[SINGLE].to_numpy(float)
    r["P3c"] = dict(corr_PC1_mobility=float(np.corrcoef(S[:, 0], m)[0, 1]),
                    corr_PC2_mobility=float(np.corrcoef(S[:, 1], m)[0, 1]),
                    r2_PC1_on_mobility=float(np.corrcoef(S[:, 0], m)[0, 1] ** 2),
                    r2_PC2_on_mobility=float(np.corrcoef(S[:, 1], m)[0, 1] ** 2),
                    loading_mobility_PC1=float(sp_pca["W"][feats.index(SINGLE), 0]),
                    loading_mobility_PC2=float(sp_pca["W"][feats.index(SINGLE), 1]),
                    loadings_PC1=dict(zip(feats, np.round(sp_pca["W"][:, 0], 3).tolist())),
                    loadings_PC2=dict(zip(feats, np.round(sp_pca["W"][:, 1], 3).tolist())))
    # overlap fra le due regioni scelte (quota delle posizioni appaiate del test in entrambe)
    rows = te[L.matched(te)]
    ind_p, np_ = L.indicators(rows, sp_pca); ind_s, ns_ = L.indicators(rows, sp_one)
    ov = {}
    for p in "WB":
        a = ind_p[:, np_.index(r["P3a_pca"][p]["region"])].astype(bool)
        b = ind_s[:, ns_.index(r["P3a_single"][p]["region"])].astype(bool)
        mp = rows["perspective"].to_numpy() == p
        ov[p] = dict(share_pca_region=float(a[mp].mean()), share_single_region=float(b[mp].mean()),
                     jaccard=float((a & b)[mp].sum() / max((a | b)[mp].sum(), 1)))
    r["P3c"]["region_overlap_test_matched"] = ov
    # P3d: gap per fascia di mossa, regione fissata dal training (P3a), mappa vs mobilità
    wr = L.white_results(d)
    rows_all = d[L.matched(d)]
    bins = list(zip(L.MOVE_BINS[:-1], L.MOVE_BINS[1:]))
    curve = {}
    for lab, sp, ref in (("pca", sp_pca, r["P3a_pca"]), ("single", sp_one, r["P3a_single"])):
        curve[lab] = {}
        for p in "WB":
            curve[lab][p] = []
            for lo, hi in bins:
                rr = rows_all[(rows_all["move_num"] > lo) & (rows_all["move_num"] <= hi)]
                R, names = L.residence(rr, sp, min_plies=3)
                R = R[R["perspective"] == p]
                tst = ~R["game_id"].isin(train).to_numpy()
                res = R["game_id"].map(wr).to_numpy(); res = res if p == "W" else -res
                v = R[ref[p]["region"]].to_numpy(); s = ref[p]["sign_train"]
                w, l = tst & (res == 1), tst & (res == -1)
                g = 100 * s * (v[w].mean() - v[l].mean()) if min(w.sum(), l.sum()) >= 20 else None
                curve[lab][p].append(dict(bin=f"{int(lo)+1}-{'inf' if not np.isfinite(hi) else int(hi)}",
                                          gap_pp=None if g is None else float(g), n_win=int(w.sum()), n_loss=int(l.sum())))
    r["P3d_by_move_bin"] = curve
    out[name] = r
    print(name, round(time.time() - t), "s", flush=True)
out["design"] = dict(single=SINGLE, perms=PERMS, seed=L.SEED, tails=25, matched="|material|<=50",
                     quintiles="mobility quintiles from training positions (all positions)")
json.dump(out, open("v4_P3_chess.json", "w"), indent=1)
for name in ("full", "depth6"):
    r = out[name]
    for k in ("P3a_pca", "P3a_single", "P3b_pca_within_mobility_quintiles", "P3b_pca_within_mobility_x_move"):
        for p in "WB":
            x = r[k][p]
            print(name, k, p, x and (x["region"], round(x["signed_gap_test_pp"], 2), round(x["placebo_p"], 4), round(x["placebo_p95_pp"], 2)))
    print(name, {k: v for k, v in r["P3c"].items() if not k.startswith("loadings")})
    for lab in ("pca", "single"):
        for p in "WB":
            print(name, lab, p, [(b["bin"], None if b["gap_pp"] is None else round(b["gap_pp"], 1)) for b in r["P3d_by_move_bin"][lab][p]])
