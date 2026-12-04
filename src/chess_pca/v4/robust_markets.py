"""R3 e C3 (aggiunta del 04/12/2026): mercati, 5.000 permutazioni e calibrazione dei test strutturati con attributi finti.
Riusa le funzioni di final_markets.py (importato con il pannello in WORK)."""
import json, sys, time
import numpy as np
sys.argv = [sys.argv[0], "work/mercati"]
import importlib.util
spec = importlib.util.spec_from_file_location("FM", __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "final_markets_lib.py"))
FM = importlib.util.module_from_spec(spec); spec.loader.exec_module(FM)

t0 = time.time(); out = {"R3": {}, "C3": {}}
rng = np.random.default_rng(20261204)
FM.RNG = rng

# ---- R3: 5.000 permutazioni, schemi strutturati, 8 confronti
for lab, F in (("completo", FM.FULL), ("solo_comportamento", FM.BEHAV)):
    X, cell, Vn, tc_n = FM.prepare(F)
    for contrast, base in (("skill", FM.traj_skill), ("rep", FM.traj_rep2)):
        obsA = FM.angle(X, base[FM.tcode]); obsF = FM.field_dist(cell, Vn, base[tc_n])
        nA, nF = [], []
        for _ in range(5000):
            l = FM.perm_labels(f"{contrast}_new")
            nA.append(FM.angle(X, l[FM.tcode])); nF.append(FM.field_dist(cell, Vn, l[tc_n]))
        out["R3"][f"{lab}|{contrast}"] = {"T1_angle": FM.summarize(obsA, nA), "T3_flow": FM.summarize(obsF, nF)}
        print("R3", lab, contrast, {k: (round(v["ratio"], 2), v["p"]) for k, v in out["R3"][f"{lab}|{contrast}"].items()}, round(time.time() - t0), flush=True)
    json.dump(out, open("v4_final_robust_markets.json", "w"), indent=1)
out["R3_all_hold"] = bool(all(v[t]["p"] <= .05 for v in out["R3"].values() for t in ("T1_angle", "T3_flow")))

# ---- C3: attributi finti, set completo
X, cell, Vn, tc_n = FM.prepare(FM.FULL)
NF, NP = 200, 200
for kind in ("skill", "rep"):
    pA, pF = [], []
    for i in range(NF):
        if kind == "skill":          # attributo finto di trader, meta' e meta' dentro ogni mercato, uguale nelle due ripetizioni
            s = np.zeros(len(FM.tr_keys), bool)
            for ix in FM.mk_groups_trader:
                k = len(ix) // 2; s[rng.permutation(ix)[:k]] = True
            fake = s[FM.tr_code]
        else:                        # "ripetizione" finta: scambio casuale delle due ripetizioni mercato per mercato
            fake = FM.traj_rep2 ^ (rng.random(len(FM.mk_keys)) < .5)[FM.mk_code_traj]
        obsA = FM.angle(X, fake[FM.tcode]); obsF = FM.field_dist(cell, Vn, fake[tc_n])
        nA, nF = [], []
        for _ in range(NP):
            if kind == "skill":
                s2 = s.copy()
                for ix in FM.mk_groups_trader: s2[ix] = rng.permutation(s2[ix])
                l = s2[FM.tr_code]
            else:
                l = FM.traj_rep2 ^ (rng.random(len(FM.mk_keys)) < .5)[FM.mk_code_traj]
            nA.append(FM.angle(X, l[FM.tcode])); nF.append(FM.field_dist(cell, Vn, l[tc_n]))
        pA.append(FM.summarize(obsA, nA)["p"]); pF.append(FM.summarize(obsF, nF)["p"])
        if i % 25 == 0: print("C3", kind, i, round(time.time() - t0), flush=True)
    out["C3"][kind] = {"T1_angle": dict(share_p_le_05=float(np.mean(np.array(pA) <= .05)), mean_p=float(np.mean(pA))),
                       "T3_flow": dict(share_p_le_05=float(np.mean(np.array(pF) <= .05)), mean_p=float(np.mean(pF))),
                       "n_fake": NF, "n_perm": NP}
    print("C3", kind, out["C3"][kind], round(time.time() - t0), flush=True)
    json.dump(out, open("v4_final_robust_markets.json", "w"), indent=1)
out["C3_calibrated"] = {f"{k}|{t}": bool(.02 <= out["C3"][k][t]["share_p_le_05"] <= .09) for k in ("skill", "rep") for t in ("T1_angle", "T3_flow")}
json.dump(out, open("v4_final_robust_markets.json", "w"), indent=1)
print("FINE", out["R3_all_hold"], out["C3_calibrated"], round(time.time() - t0))
