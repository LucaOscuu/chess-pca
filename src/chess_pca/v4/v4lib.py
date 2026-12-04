"""v4lib.py — funzioni comuni per le analisi V4 (piano: paper/v4/PIANO_V4.md).

Riproduce la procedura di src/chess_pca/occupancy_grouped.py (divisione per partita,
PCA e quartili sul training senza esiti, scelta della regione sul training, gap sul
test, placebo che permuta il risultato del Bianco fra partite) e la estende con:
  - soglie delle code diverse dal 25% (P4a),
  - set di feature diversi (P4b),
  - filtri sulle posizioni (fasi della partita, P1b),
  - gap stratificato per celle (P1a, P3b),
  - mappa a una dimensione da una sola coordinata (P3a).
Uso dei dati: BASE = cartella con data/cache*/ (variabile d'ambiente CHESS_BASE).
"""
import os

import numpy as np
import pandas as pd

FEATURES = [
    "material", "mobility", "captures_avail", "checks_avail", "attack_overlap",
    "hanging_diff", "center_core", "center_ext", "king_safety_diff",
    "pawns_doubled_diff", "pawns_isolated_diff", "pawns_passed_diff",
    "cnt_pawn", "cnt_knight", "cnt_bishop", "cnt_rook", "cnt_queen",
    "delta_mobility",
]
REGIONS = ["PC1_low", "PC1_high", "PC2_low", "PC2_high"]
SEED = 20260925
BASE = os.environ.get("CHESS_BASE", "data")
CACHE = {"full": ("cache", "max10000_min10"), "depth6": ("cache_d6", "max2000_min10"),
         "3check": ("cache_3check", "max2000_min10")}
MAP = {"W": 1, "D": 0, "L": -1}


def load(name):
    folder, suf = CACHE[name]
    parts = []
    for p, tag in (("W", "white"), ("B", "black")):
        d = pd.read_parquet(f"{BASE}/{folder}/{tag}_data_{suf}.parquet")
        d["perspective"] = p
        d["result"] = d["result"].astype(str).map(MAP).astype(int)
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d["material_cp"] = d["material"]
    return d.sort_values(["game_id", "perspective", "ply"]).reset_index(drop=True)


def split(df, seed=SEED):
    """Come occupancy_grouped.run: rng nuovo, metà delle partite al training."""
    rng = np.random.default_rng(seed)
    games = df["game_id"].unique()
    train = set(rng.choice(games, size=len(games) // 2, replace=False))
    return rng, train


def white_results(df):
    return df[df["perspective"] == "W"].groupby("game_id")["result"].first()


def fit_space(train_rows, feats, tail=25):
    X = train_rows[feats].to_numpy(float)
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    _, _, vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    W = vt[:2].T
    scores = Z @ W
    q = np.percentile(scores, [tail, 100 - tail], axis=0)
    return dict(mu=mu, sd=sd, W=W, q=q, feats=feats, kind="pca")


def fit_single(train_rows, col, tail=25):
    """Mappa a una dimensione: code della sola coordinata `col` (P3a)."""
    x = train_rows[col].to_numpy(float)
    q = np.percentile(x, [tail, 100 - tail])
    return dict(col=col, q=q, kind="single")


def scores(rows, sp):
    Z = (rows[sp["feats"]].to_numpy(float) - sp["mu"]) / sp["sd"]
    return Z @ sp["W"]


def indicators(rows, sp):
    """Matrice n x R di appartenenza alle regioni."""
    if sp["kind"] == "pca":
        s = scores(rows, sp)
        q = sp["q"]
        return np.column_stack([s[:, 0] < q[0, 0], s[:, 0] > q[1, 0],
                                s[:, 1] < q[0, 1], s[:, 1] > q[1, 1]]).astype(float), REGIONS
    x = rows[sp["col"]].to_numpy(float)
    q = sp["q"]
    return np.column_stack([x < q[0], x > q[1]]).astype(float), [f"{sp['col']}_low", f"{sp['col']}_high"]


def residence(rows, sp, min_plies=5):
    ind, names = indicators(rows, sp)
    tmp = pd.DataFrame(ind, columns=names)
    tmp["game_id"] = rows["game_id"].to_numpy()
    tmp["perspective"] = rows["perspective"].to_numpy()
    g = tmp.groupby(["game_id", "perspective"])
    R = g[names].mean()
    R = R[g.size() >= min_plies]
    return R.reset_index(), names


def rank_biserial(x_win, x_loss):
    from scipy.stats import mannwhitneyu
    u = mannwhitneyu(x_win, x_loss, alternative="two-sided").statistic
    return 2 * u / (len(x_win) * len(x_loss)) - 1


def select_and_test(R, names, white_res, train_games, with_rb=True):
    res = R["game_id"].map(white_res).to_numpy()
    res = np.where(R["perspective"].to_numpy() == "W", res, -res)
    is_train = R["game_id"].isin(train_games).to_numpy()
    V = R[names].to_numpy()
    out = {}
    for p in ("W", "B"):
        m = R["perspective"].to_numpy() == p
        tr_w, tr_l = m & is_train & (res == 1), m & is_train & (res == -1)
        te_w, te_l = m & ~is_train & (res == 1), m & ~is_train & (res == -1)
        if min(tr_w.sum(), tr_l.sum(), te_w.sum(), te_l.sum()) < 10:
            out[p] = None
            continue
        gaps_tr = V[tr_w].mean(0) - V[tr_l].mean(0)
        j = int(np.argmax(np.abs(gaps_tr)))
        sign = np.sign(gaps_tr[j])
        gap_te = V[te_w, j].mean() - V[te_l, j].mean()
        o = dict(region=names[j], sign_train=float(sign), gap_test_pp=100 * float(gap_te),
                 signed_gap_test_pp=100 * float(sign * gap_te),
                 n_test_win=int(te_w.sum()), n_test_loss=int(te_l.sum()))
        if with_rb:
            o["rb_test"] = float(rank_biserial(V[te_w, j], V[te_l, j]))
        out[p] = o
    return out


def occupancy_test(df, sp_fn, rows_filter=None, perms=1000, seed=SEED, min_plies=5):
    """Procedura di occupancy_grouped.run generalizzata.
    sp_fn(train_rows) -> spazio; rows_filter(df) -> maschera booleana delle posizioni usate."""
    rng, train = split(df, seed)
    sp = sp_fn(df[df["game_id"].isin(train)])
    rows = df if rows_filter is None else df[rows_filter(df)]
    R, names = residence(rows, sp, min_plies)
    wr = white_results(df)
    obs = select_and_test(R, names, wr, train)
    stat = {p: (v["signed_gap_test_pp"] if v else None) for p, v in obs.items()}
    exceed = {p: 0 for p in stat}
    null = {p: [] for p in stat}
    vals, idx = wr.to_numpy(), wr.index
    for _ in range(perms):
        perm = pd.Series(rng.permutation(vals), index=idx)
        o = select_and_test(R, names, perm, train, with_rb=False)
        for p in stat:
            if stat[p] is None or o[p] is None:
                continue
            s = o[p]["signed_gap_test_pp"]
            null[p].append(s)
            exceed[p] += s >= stat[p]
    for p in obs:
        if obs[p]:
            obs[p]["placebo_p"] = (exceed[p] + 1) / (len(null[p]) + 1)
            obs[p]["placebo_p95_pp"] = float(np.percentile(null[p], 95))
            obs[p]["placebo_n"] = len(null[p])
    return obs, sp, train


matched = lambda d: d["material_cp"].abs().to_numpy() <= 50


# ---------- gap stratificato per celle (P1a, P3b) ----------

def cell_table(rows, sp, cell, min_pos=3):
    """Occupazione per (traiettoria, cella). cell: array di etichette di cella per riga."""
    ind, names = indicators(rows, sp)
    tmp = pd.DataFrame(ind, columns=names)
    tmp["game_id"] = rows["game_id"].to_numpy()
    tmp["perspective"] = rows["perspective"].to_numpy()
    tmp["cell"] = cell
    g = tmp.groupby(["game_id", "perspective", "cell"])
    T = g[names].mean()
    T = T[g.size() >= min_pos].reset_index()
    return T, names


def _weighted_gap(V, cell_codes, ncell, win, loss, min_n):
    """Media dei gap di cella pesata con min(n_win, n_loss); celle con >= min_n per lato."""
    nw = np.bincount(cell_codes[win], minlength=ncell)
    nl = np.bincount(cell_codes[loss], minlength=ncell)
    ok = (nw >= min_n) & (nl >= min_n)
    if ok.sum() == 0:
        return np.full(V.shape[1], np.nan), 0, 0
    gaps = np.zeros((ncell, V.shape[1]))
    for r in range(V.shape[1]):
        sw = np.bincount(cell_codes[win], weights=V[win, r], minlength=ncell)
        sl = np.bincount(cell_codes[loss], weights=V[loss, r], minlength=ncell)
        with np.errstate(invalid="ignore", divide="ignore"):
            gaps[:, r] = sw / nw - sl / nl
    w = np.minimum(nw, nl) * ok
    return (gaps[ok] * w[ok, None]).sum(0) / w[ok].sum(), int(ok.sum()), int(w[ok].sum())


def stratified_select_test(T, names, white_res, train_games, min_n=20):
    res = T["game_id"].map(white_res).to_numpy()
    res = np.where(T["perspective"].to_numpy() == "W", res, -res)
    is_train = T["game_id"].isin(train_games).to_numpy()
    codes, uniq = pd.factorize(T["cell"])
    V = T[names].to_numpy()
    out = {}
    for p in ("W", "B"):
        m = T["perspective"].to_numpy() == p
        g_tr, _, _ = _weighted_gap(V, codes, len(uniq), m & is_train & (res == 1), m & is_train & (res == -1), min_n)
        if np.all(np.isnan(g_tr)):
            out[p] = None
            continue
        j = int(np.nanargmax(np.abs(g_tr)))
        sign = np.sign(g_tr[j])
        g_te, ncell, wsum = _weighted_gap(V[:, [j]], codes, len(uniq), m & ~is_train & (res == 1),
                                          m & ~is_train & (res == -1), min_n)
        out[p] = dict(region=names[j], sign_train=float(sign), gap_test_pp=100 * float(g_te[0]),
                      signed_gap_test_pp=100 * float(sign * g_te[0]), n_cells_test=ncell, weight_test=wsum)
    return out


def stratified_test(df, sp_fn, cell_fn, rows_filter=None, perms=1000, seed=SEED, min_pos=3, min_n=20):
    rng, train = split(df, seed)
    sp = sp_fn(df[df["game_id"].isin(train)])
    rows = df if rows_filter is None else df[rows_filter(df)]
    cell = cell_fn(rows, df[df["game_id"].isin(train)])
    T, names = cell_table(rows, sp, cell, min_pos)
    wr = white_results(df)
    obs = stratified_select_test(T, names, wr, train, min_n)
    for p in obs:   # guardia: gap osservato non calcolabile sul test -> nessun test
        if obs[p] and np.isnan(obs[p]["signed_gap_test_pp"]):
            obs[p] = None
    stat = {p: (v["signed_gap_test_pp"] if v else None) for p, v in obs.items()}
    exceed = {p: 0 for p in stat}
    null = {p: [] for p in stat}
    vals, idx = wr.to_numpy(), wr.index
    for _ in range(perms):
        perm = pd.Series(rng.permutation(vals), index=idx)
        o = stratified_select_test(T, names, perm, train, min_n)
        for p in stat:
            if stat[p] is None or o[p] is None or np.isnan(o[p]["signed_gap_test_pp"]):
                continue
            s = o[p]["signed_gap_test_pp"]
            null[p].append(s)
            exceed[p] += s >= stat[p]
    for p in obs:
        if obs[p]:
            obs[p]["placebo_p"] = (exceed[p] + 1) / (len(null[p]) + 1)
            obs[p]["placebo_p95_pp"] = float(np.percentile(null[p], 95))
            obs[p]["placebo_n"] = len(null[p])
    return obs


MOVE_BINS = [0, 10, 20, 30, 40, 60, np.inf]          # 1-10, 11-20, 21-30, 31-40, 41-60, >60
MAT_BINS = [-np.inf, -150, -50, 50, 150, np.inf]     # <-150, [-150,-50), [-50,50], (50,150], >150


def move_material_cell(rows, _train_rows=None):
    mb = np.digitize(rows["move_num"].to_numpy(), MOVE_BINS[1:-1], right=True)
    m = rows["material_cp"].to_numpy()
    tb = np.select([m < -150, m < -50, m <= 50, m <= 150], [0, 1, 2, 3], 4)
    return mb * 10 + tb
