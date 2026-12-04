"""P3e controllo POST HOC (dichiarato come tale): il vantaggio della mappa viene dalla PCA o solo dal passare a 2 dimensioni?
Confronti: (i) piano mobilità + materiale (due misure note, standardizzate); (ii) 50 piani casuali ortonormali nello spazio
delle 18 coordinate standardizzate. Stessa griglia 4x4 sui quartili, stessa distanza, 300 permutazioni per (i), 100 per (ii)."""
import sys, json
sys.path.insert(0, "work/v4"); sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np, pandas as pd
import v4lib as L
import p3e_flow as F   # riusa prep/field_dist (il main di p3e_flow non va rieseguito: guardia sotto)


def build(a, b):
    da, db = L.load(a), L.load(b)
    da["grp"], db["grp"] = 0, 1
    da["gid"] = a + ":" + da["game_id"].astype(str); db["gid"] = b + ":" + db["game_id"].astype(str)
    d = pd.concat([da, db], ignore_index=True).sort_values(["gid", "perspective", "ply"]).reset_index(drop=True)
    feats = [f for f in L.FEATURES if d[f].std() > 0]
    X = d[feats].to_numpy(float); mu, sd = X.mean(0), X.std(0); sd[sd == 0] = 1
    Z = (X - mu) / sd; Z -= Z.mean(0)
    key = d["gid"] + "|" + d["perspective"]
    ok = (key.shift(-1) == key).to_numpy()
    return d, Z, feats, ok


def flow_for_plane(Z, ok, Wp):
    P = Z @ Wp
    v = np.roll(P, -1, axis=0) - P
    qx, qy = np.quantile(P[ok, 0], [.25, .5, .75]), np.quantile(P[ok, 1], [.25, .5, .75])
    cell = np.digitize(P[:, 0], qx) * 4 + np.digitize(P[:, 1], qy)
    return cell[ok], v[ok]


def ratio(cell, v, grp, gid, perms, rng):
    games, inv = np.unique(gid, return_inverse=True)
    glab = np.zeros(len(games), int); glab[inv] = grp
    obs, _ = F.field_dist(cell, v, grp)
    null = np.array([F.field_dist(cell, v, rng.permutation(glab)[inv])[0] for _ in range(perms)])
    return dict(ratio=obs / float(np.median(null)), p=float(((null >= obs).sum() + 1) / (perms + 1)))


out = {}
for a, b in (("depth1", "depth6"), ("depth3", "depth6")):
    d, Z, feats, ok = build(a, b)
    grp, gid = d["grp"].to_numpy()[ok], d["gid"].to_numpy()[ok]
    rng = np.random.default_rng(F.SEED + 7)
    r = {}
    _, _, vt = np.linalg.svd(Z, full_matrices=False)
    r["pca_plane"] = ratio(*flow_for_plane(Z, ok, vt[:2].T), grp, gid, 300, rng)
    Wmm = np.zeros((len(feats), 2)); Wmm[feats.index("mobility"), 0] = 1; Wmm[feats.index("material"), 1] = 1
    r["mobility_material_plane"] = ratio(*flow_for_plane(Z, ok, Wmm), grp, gid, 300, rng)
    rnd = []
    for k in range(50):
        Q, _ = np.linalg.qr(rng.standard_normal((len(feats), 2)))
        rnd.append(ratio(*flow_for_plane(Z, ok, Q), grp, gid, 100, rng)["ratio"])
    rnd = np.array(rnd)
    r["random_planes"] = dict(n=50, median_ratio=float(np.median(rnd)), p5=float(np.percentile(rnd, 5)),
                              p95=float(np.percentile(rnd, 95)), max=float(rnd.max()),
                              share_below_pca=float((rnd < r["pca_plane"]["ratio"]).mean()))
    out[f"{a}_vs_{b}"] = r
    print(a, b, json.dumps(r, indent=1), flush=True)
out["note"] = "POST HOC, non nel piano: controllo che il vantaggio non venga solo dal numero di dimensioni."
json.dump(out, open("v4_P3e_posthoc.json", "w"), indent=1)
