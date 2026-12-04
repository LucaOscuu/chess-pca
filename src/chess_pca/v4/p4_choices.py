"""P4 — soglie delle regioni (15/25/35%) e set di feature (PIANO_V4.md, P4a-P4b), scacchi.
Test: occupazione primaria (full, materiale appaiato) e P1a (gap stratificato mossa x materiale)."""
import sys, json, time
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
import v4lib as L

PERMS = 1000
d = L.load("full")
ALL = [f for f in L.FEATURES if d[f].std() > 0]
FOUR = ["pawns_passed_diff", "cnt_pawn", "mobility", "captures_avail"]
SETS = {"all18": ALL, "no_high_leverage4": [f for f in ALL if f not in FOUR],
        "no_piece_counts": [f for f in ALL if not f.startswith("cnt_")]}
out = {"thresholds": {}, "feature_sets": {}}
for tail in (15, 25, 35):
    t = time.time()
    fn = lambda tr, tail=tail: L.fit_space(tr, ALL, tail=tail)
    o1, _, _ = L.occupancy_test(d, fn, rows_filter=L.matched, perms=PERMS)
    o2 = L.stratified_test(d, fn, L.move_material_cell, perms=PERMS)
    out["thresholds"][f"tail{tail}"] = {"occupancy_matched": o1, "P1a_stratified": o2}
    print("tail", tail, round(time.time() - t), flush=True)
for lab, fs in SETS.items():
    fn = lambda tr, fs=fs: L.fit_space(tr, fs)
    o1, _, _ = L.occupancy_test(d, fn, rows_filter=L.matched, perms=PERMS)
    o2 = L.stratified_test(d, fn, L.move_material_cell, perms=PERMS)
    out["feature_sets"][lab] = {"features": fs, "occupancy_matched": o1, "P1a_stratified": o2}
    print("set", lab, flush=True)
out["design"] = dict(perms=PERMS, seed=L.SEED, corpus="full", criterion_stable="same sign as selected on training and p<=0.05 in all specs, both perspectives")
def ok(x): return bool(x and x["signed_gap_test_pp"] > 0 and x["placebo_p"] <= 0.05)
summ = {}
for test in ("occupancy_matched", "P1a_stratified"):
    specs = {**{k: v[test] for k, v in out["thresholds"].items()}, **{k: v[test] for k, v in out["feature_sets"].items()}}
    summ[test] = dict(cells={k: {p: (None if v[p] is None else [round(v[p]["signed_gap_test_pp"], 2), round(v[p]["placebo_p"], 4), v[p]["region"]]) for p in "WB"} for k, v in specs.items()},
                      stable=all(ok(v[p]) for v in specs.values() for p in "WB"))
out["summary"] = summ
json.dump(out, open("v4_P4_choices.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
