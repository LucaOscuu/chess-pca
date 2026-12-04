import sys, json, time
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import v4lib as L
t=time.time()
d = L.load("full")
d.to_parquet("work/v4/full_combined.parquet")
obs, sp, train = L.occupancy_test(d, lambda tr: L.fit_space(tr, [f for f in L.FEATURES if d[f].std() > 0]), rows_filter=L.matched, perms=1000)
print(json.dumps(obs, indent=1)); print(time.time()-t)
json.dump(obs, open("p0_v4lib_full_matched.json","w"), indent=1)

# depth6, traiettorie intere (rif. REGISTRO_OCCUPAZIONE: +4,4 / +3,3 pp)
d6 = L.load("depth6")
o6, _, _ = L.occupancy_test(d6, lambda tr: L.fit_space(tr, [f for f in L.FEATURES if d6[f].std() > 0]), rows_filter=L.matched, perms=1000)
print(json.dumps(o6, indent=1))
json.dump(o6, open("p0_v4lib_depth6_matched.json", "w"), indent=1)
