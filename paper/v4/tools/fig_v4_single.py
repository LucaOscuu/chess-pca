"""Figura P3: (a) gap di occupazione per fascia di mossa, mappa vs sola mobilità (Fishtest, materiale appaiato);
(b) quanto il movimento distingue motori di profondità diversa: mappa vs mobilità vs altri piani (rapporto con il rumore)."""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
c = json.load(open("v4_P3_chess.json"))["full"]["P3d_by_move_bin"]
f = json.load(open("v4_P3e_flow.json")); ph = json.load(open("v4_P3e_posthoc.json"))
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.7))
sty = {"pca": ("#1f4e79", "Map (PCA)"), "single": ("#e0a030", "Mobility only")}
for lab in ("pca", "single"):
    for p, ls in (("W", "-"), ("B", "--")):
        g = [np.nan if r["gap_pp"] is None else r["gap_pp"] for r in c[lab][p]]
        a.plot(range(len(g)), g, ls, marker="o", ms=4, color=sty[lab][0], label=f"{sty[lab][1]}, {'White' if p == 'W' else 'Black'}")
a.axhline(0, color="grey", lw=.8)
a.set_xticks(range(len(c["pca"]["W"]))); a.set_xticklabels([r["bin"].replace("-inf", "+") for r in c["pca"]["W"]])
a.set_xlabel("Move number (per player)"); a.set_ylabel("Occupancy gap, winners - losers (pp)")
a.set_title("(a) Separating wins and losses", fontsize=10); a.legend(frameon=False, fontsize=7)
pairs = [("depth1_vs_depth6", "Depth 1 vs 6"), ("depth3_vs_depth6", "Depth 3 vs 6")]
x = np.arange(len(pairs)); wdt = 0.2
vals = {"Map (PCA)": [f[k]["map"]["ratio"] for k, _ in pairs], "Mobility only": [f[k]["single"]["ratio"] for k, _ in pairs],
        "Mobility + material": [ph[k]["mobility_material_plane"]["ratio"] for k, _ in pairs]}
cols = ["#1f4e79", "#e0a030", "#7f7f7f"]
for i, (lab, v) in enumerate(vals.items()):
    b.bar(x + (i - 1.5) * wdt, v, wdt, color=cols[i], label=lab)
med = [ph[k]["random_planes"]["median_ratio"] for k, _ in pairs]
lo = [ph[k]["random_planes"]["p5"] for k, _ in pairs]; hi = [ph[k]["random_planes"]["p95"] for k, _ in pairs]
b.bar(x + 1.5 * wdt, med, wdt, color="#c9c9c9", label="Random planes (median, 5-95%)")
b.errorbar(x + 1.5 * wdt, med, yerr=[np.array(med) - lo, np.array(hi) - med], fmt="none", ecolor="black", lw=.8, capsize=2)
b.set_xticks(x); b.set_xticklabels([l for _, l in pairs]); b.set_ylabel("Flow difference / placebo median")
b.set_title("(b) Separating engines by how they move", fontsize=10); b.set_ylim(0, 48); b.legend(frameon=False, fontsize=7, loc="upper left", ncol=2)
for ax in (a, b): ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("fig_v4_single.pdf"); fig.savefig("fig_v4_single.png", dpi=200)
