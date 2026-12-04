"""P5 controllo POST HOC (dichiarato): il vantaggio viene dalla mappa o dall'usare tutta la traiettoria?
Confronto: k-means sulle scelte (p1, p2, p3) mediate in 10 blocchi da 25 periodi (30 feature: la traiettoria grezza
delle scelte, senza mappa), e sulle 6 variabili di stato in 10 blocchi (60 feature). Stesso k-means e stesso ARI di P5."""
import json, sys
sys.path.insert(0, "work/v4")
import numpy as np
from sklearn.metrics import adjusted_rand_score as ARI
import p5_horse as H
T = np.load("v4_P5_trajs.npy"); y = np.r_[np.zeros(40, int), np.ones(40, int)]
blk = lambda X, cols: X[:, :, cols].reshape(80, 10, 25, len(cols)).mean(2).reshape(80, -1)
out = {}
rng = np.random.default_rng(20261122)
for lab, cols in (("choices_10_blocks", [0, 1, 2]), ("state_10_blocks", [0, 1, 2, 3, 4, 5])):
    X = H.zs(blk(T, cols)); a = ARI(y, H.km(X).labels_)
    null = np.array([ARI(rng.permutation(y), H.km(X).labels_) for _ in range(1000)])
    srng = np.random.default_rng(20261122)
    fit = np.r_[srng.choice(40, 20, replace=False), 40 + srng.choice(40, 20, replace=False)]; test = np.setdiff1d(np.arange(80), fit)
    raw = blk(T, cols); m = H.km(H.zs(raw[fit])); a_te = ARI(y[test], m.predict(H.zs(raw[test], raw[fit])))
    out[lab] = dict(ARI=float(a), p=float(((null >= a).sum() + 1) / 1001), ARI_test=float(a_te), n_features=int(X.shape[1]))
out["note"] = "POST HOC, non nel piano. Confronto con P5: ARI mappa 0,68 (test 0,63), scelte finali 0,27 (test 0,29)."
json.dump(out, open("v4_P5_posthoc.json", "w"), indent=1); print(json.dumps(out, indent=1))
