"""Figure V4 come codice pgfplots (testo, da incollare nel .tex): stessi dati di fig_v4_phase.py e fig_v4_single.py."""
import json
P1 = json.load(open("v4_P1_phase.json"))["full"]["fig_by_move_bin_matched"]
P3 = json.load(open("v4_P3_chess.json"))["full"]["P3d_by_move_bin"]
F = json.load(open("v4_P3e_flow.json")); H = json.load(open("v4_P3e_posthoc.json"))
labs = ["1--10", "11--20", "21--30", "31--40", "41--60", "61+"]
r = lambda v: "nan" if v is None else f"{v:.2f}"
def coords(vals, dx=0.0): return " ".join(f"({i+1+dx:.2f},{r(v)})" for i, v in enumerate(vals))
ticks = ",".join(labs)
# Figura P1
out = []
out.append(r"""\begin{tikzpicture}
\begin{axis}[width=0.85\textwidth,height=6cm,xmin=0.5,xmax=6.5,xtick={1,...,6},xticklabels={%s},
 xlabel={Move number (per player)},ylabel={Occupancy gap, winners $-$ losers (pp)},ymin=-6,ymax=14.5,legend style={draw=none,font=\footnotesize,at={(0.5,-0.25)},anchor=north,legend columns=2},
 tick label style={font=\footnotesize},label style={font=\footnotesize}]""" % ticks)
for p, col, dx in (("W", "blue!60!black", -0.08), ("B", "red!70!black", 0.08)):
    for i, b in enumerate(P1[p]):
        out.append(r"\draw[line width=4pt,%s,opacity=0.2] (axis cs:%.2f,%.2f) -- (axis cs:%.2f,%.2f);" % (col, i+1+dx, b["null_p2_5"], i+1+dx, b["null_p97_5"]))
for p, col, dx, lab in (("W", "blue!60!black", -0.08, "White perspective"), ("B", "red!70!black", 0.08, "Black perspective")):
    out.append(r"\addplot[%s,mark=*,mark size=1.5pt] coordinates {%s}; \addlegendentry{%s}" % (col, coords([b["gap_pp"] for b in P1[p]], dx), lab))
out.append(r"\draw[gray] (axis cs:0.5,0) -- (axis cs:6.5,0);")
out.append(r"\end{axis}\end{tikzpicture}")
fig_phase = "\n".join(out)
# Figura P3: due pannelli
o = []
o.append(r"""\begin{tikzpicture}
\begin{axis}[name=a,width=0.52\textwidth,height=6cm,xmin=0.5,xmax=6.5,xtick={1,...,6},xticklabels={%s},
 xlabel={Move number (per player)},ylabel={Occupancy gap (pp)},title={(a) Separating wins and losses},title style={font=\footnotesize},
 ymin=-1,ymax=19,legend style={draw=none,font=\scriptsize,at={(0.5,-0.25)},anchor=north,legend columns=2},tick label style={font=\scriptsize},label style={font=\footnotesize}]""" % ticks)
for lab, col, name in (("pca", "blue!60!black", "Map"), ("single", "orange!80!black", "Mobility only")):
    for p, sty in (("W", "solid"), ("B", "dashed")):
        o.append(r"\addplot[%s,%s,mark=*,mark size=1.2pt,unbounded coords=jump] coordinates {%s}; \addlegendentry{%s, %s}" % (col, sty, coords([b["gap_pp"] for b in P3[lab][p]]), name, "White" if p == "W" else "Black"))
o.append(r"\end{axis}")
pairs = [("depth1_vs_depth6", "Depth 1 vs 6"), ("depth3_vs_depth6", "Depth 3 vs 6")]
o.append(r"""\begin{axis}[at={(a.east)},anchor=west,xshift=1.6cm,width=0.52\textwidth,height=6cm,ybar,bar width=7pt,ymin=0,ymax=58,xmin=0.5,xmax=2.5,
 xtick={1,2},xticklabels={Depth 1 vs 6,Depth 3 vs 6},ylabel={Flow difference / placebo median},title={(b) Separating engines by how they move},title style={font=\footnotesize},
 legend style={draw=none,font=\scriptsize,at={(0.02,0.98)},anchor=north west,legend columns=2},tick label style={font=\scriptsize},label style={font=\footnotesize}]""")
series = [("blue!60!black", "Map", [F[k]["map"]["ratio"] for k, _ in pairs]),
          ("orange!80!black", "Mobility only", [F[k]["single"]["ratio"] for k, _ in pairs]),
          ("gray!80", "Mobility + material", [H[k]["mobility_material_plane"]["ratio"] for k, _ in pairs]),
          ("gray!30", "Random planes (median)", [H[k]["random_planes"]["median_ratio"] for k, _ in pairs])]
for col, name, v in series:
    o.append(r"\addplot[fill=%s,draw=none] coordinates {(1,%.2f) (2,%.2f)}; \addlegendentry{%s}" % (col, v[0], v[1], name))
o.append(r"\end{axis}\end{tikzpicture}")
fig_single = "\n".join(o)
open("fig_v4_phase_pgf.tex", "w").write(fig_phase); open("fig_v4_single_pgf.tex", "w").write(fig_single)
print(len(fig_phase), len(fig_single))
