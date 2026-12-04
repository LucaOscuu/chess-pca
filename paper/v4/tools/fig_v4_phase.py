"""Figura P1: gap di occupazione per fascia di mossa (posizioni a materiale appaiato), corpus Fishtest."""
import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
src = sys.argv[1] if len(sys.argv) > 1 else "v4_P1_phase.json"
o = json.load(open(src))["full"]["fig_by_move_bin_matched"]
fig, ax = plt.subplots(figsize=(6.2, 3.6))
cols = {"W": "#1f4e79", "B": "#c0504d"}; lab = {"W": "White perspective", "B": "Black perspective"}
for k, p in enumerate("WB"):
    b = o[p]; x = np.arange(len(b)) + (k - 0.5) * 0.18
    g = [r["gap_pp"] for r in b]; lo = [r["null_p2_5"] for r in b]; hi = [r["null_p97_5"] for r in b]
    ax.vlines(x, lo, hi, color=cols[p], alpha=0.25, lw=6)
    ax.plot(x, g, "o-", color=cols[p], label=lab[p], ms=5)
ax.axhline(0, color="grey", lw=0.8)
ax.set_xticks(np.arange(len(o["W"]))); ax.set_xticklabels([r["bin"].replace("-inf", "+") for r in o["W"]])
ax.set_xlabel("Move number (per player)"); ax.set_ylabel("Occupancy gap, winners - losers (pp)")
ax.set_title("Positions with equal material; shaded bars: 95% placebo range", fontsize=9)
ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("fig_v4_phase.pdf"); fig.savefig("fig_v4_phase.png", dpi=200)
