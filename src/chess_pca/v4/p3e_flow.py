"""P3e — il movimento sulla mappa distingue livelli di razionalità meglio del movimento della sola mobilità?
Criteri fissati in PIANO_V4.md, Correzioni al piano (22/11/2026, 12:20), prima del lancio."""
import sys, json, time
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np, pandas as pd
import v4lib as L

L.CACHE.update({"depth1": ("cache_d1", "max2000_min10"), "depth3": ("cache_d3", "max2000_min10")})
PERMS, MINC, SEED = 300, 30, 20261122


def prep(a, b):
    da, db = L.load(a), L.load(b)
    da["grp"], db["grp"] = 0, 1
    da["gid"] = a + ":" + da["game_id"].astype(str); db["gid"] = b + ":" + db["game_id"].astype(str)
    d = pd.concat([da, db], ignore_index=True).sort_values(["gid", "perspective", "ply"]).reset_index(drop=True)
    feats = [f for f in L.FEATURES if d[f].std() > 0]
    X = d[feats].to_numpy(float); mu, sd = X.mean(0), X.std(0); sd[sd == 0] = 1
    Z = (X - mu) / sd; Z -= Z.mean(0)
    _, s, vt = np.linalg.svd(Z, full_matrices=False)
    P = Z @ vt[:2].T
    m = (d["mobility"].to_numpy(float) - d["mobility"].mean()) / d["mobility"].std()
    key = d["gid"] + "|" + d["perspective"]
    nxt = key.shift(-1) == key
    v2 = np.vstack([np.roll(P[:, 0], -1) - P[:, 0], np.roll(P[:, 1], -1) - P[:, 1]]).T
    v1 = (np.roll(m, -1) - m)[:, None]
    ok = nxt.to_numpy()
    qx, qy = np.quantile(P[ok, 0], [.25, .5, .75]), np.quantile(P[ok, 1], [.25, .5, .75])
    cell2 = np.digitize(P[:, 0], qx) * 4 + np.digitize(P[:, 1], qy)
    cell1 = np.digitize(m, np.quantile(m[ok], np.arange(1, 16) / 16))
    return dict(grp=d["grp"].to_numpy()[ok], gid=d["gid"].to_numpy()[ok],
                map=(cell2[ok], v2[ok]), single=(cell1[ok], v1[ok]), evr=(s[:2] ** 2 / (s ** 2).sum()).tolist())


def field_dist(cell, v, lab):
    a, b = lab == 0, lab == 1
    na, nb = np.bincount(cell[a], minlength=16), np.bincount(cell[b], minlength=16)
    w = np.minimum(na, nb); good = (na >= MINC) & (nb >= MINC)
    d2 = np.zeros(16)
    for k in range(v.shape[1]):
        fa = np.bincount(cell[a], weights=v[a, k], minlength=16) / np.maximum(na, 1)
        fb = np.bincount(cell[b], weights=v[b, k], minlength=16) / np.maximum(nb, 1)
        d2 += (fa - fb) ** 2
    return float((w[good] * d2[good]).sum() / w[good].sum()), int(good.sum())


def test(D, rng):
    games, inv = np.unique(D["gid"], return_inverse=True)
    glab = np.zeros(len(games), int); glab[inv] = D["grp"]
    res = {}
    perms = [rng.permutation(glab) for _ in range(PERMS)]
    for k in ("map", "single"):
        cell, v = D[k]
        obs, nc = field_dist(cell, v, D["grp"])
        null = np.array([field_dist(cell, v, pl[inv])[0] for pl in perms])
        res[k] = dict(dist=obs, cells_used=nc, null_median=float(np.median(null)), null_p95=float(np.percentile(null, 95)),
                      ratio=obs / float(np.median(null)), p=float(((null >= obs).sum() + 1) / (PERMS + 1)))
    m, s = res["map"], res["single"]
    res["criterion_adds"] = bool(m["p"] <= 0.05 and (m["ratio"] >= 1.5 * s["ratio"] or s["p"] > 0.05))
    return res


if __name__ == "__main__":
  out = {}
  for a, b in (("depth1", "depth6"), ("depth3", "depth6")):
      t = time.time()
      D = prep(a, b)
      r = test(D, np.random.default_rng(SEED))
      r["evr_map"] = D["evr"]; r["n_games"] = int(len(np.unique(D["gid"])))
      out[f"{a}_vs_{b}"] = r
      print(a, b, round(time.time() - t), "s", json.dumps(r, indent=1), flush=True)
  out["design"] = dict(perms=PERMS, min_cell=MINC, seed=SEED, grid_map="4x4 quartiles of PC1, PC2 (pooled)",
                       grid_single="16 quantile bins of standardized mobility (pooled)", permutation_unit="game")
  json.dump(out, open("v4_P3e_flow.json", "w"), indent=1)
