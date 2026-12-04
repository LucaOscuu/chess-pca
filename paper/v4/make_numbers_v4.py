"""Genera paper/v4/numbers_v4.tex e paper/v4/numbers_v4_index.md dai JSON di data/outputs/v4/.
Da caricare DOPO numbers.tex (usa la macro \\val definita lì). Nessun numero a mano.
Uso (dalla cartella principale della repo): python paper/v4/make_numbers_v4.py"""
import json, math
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import os
ROOT = Path(os.environ.get("REPO_ROOT", Path(__file__).resolve().parents[2]))
OUT = Path(os.environ.get("V4_OUT", ROOT / "data" / "outputs" / "v4"))
DEST = Path(os.environ.get("V4_DEST", ROOT / "paper" / "v4"))
E = []

def J(name, *path):
    o = json.loads((OUT / name).read_text(encoding="utf-8"))
    for p in path: o = o[p]
    return o

def f(x, d=1):
    if x is None or (isinstance(x, float) and math.isnan(x)): raise ValueError("valore mancante")
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))

def pval(p):
    """come in make_numbers.py: p da permutazioni, mai 0 (1/1001 -> 0.001)."""
    return f(p, 3) if p >= 0.0005 else f"{p:.4f}"

def add(key, val, src, desc): E.append((key, val, src, desc))

P1 = "v4_P1_phase.json"
for c in ("full", "depth6"):
    for p in "WB":
        x = J(P1, c, "P1a_stratified", p)
        add(f"v4.p1a.{c}.{p.lower()}", f(x["signed_gap_test_pp"]), f"{P1}:{c}.P1a_stratified.{p}", "gap stratificato mossa x materiale (pp)")
        add(f"v4.p1a.{c}.{p.lower()}.p", pval(x["placebo_p"]), P1, "p placebo")
        add(f"v4.p1a.{c}.{p.lower()}.p95", f(x["placebo_p95_pp"]), P1, "placebo p95 (pp)")
        if "ratio_to_matched" in x:
            add(f"v4.p1a.{c}.{p.lower()}.ratio", f(100 * x["ratio_to_matched"], 0), P1, "gap stratificato / gap appaiato (%)")
    add(f"v4.p1a.{c}.cells", str(J(P1, c, "P1a_stratified", "W", "n_cells_test")), P1, "celle usate nel test (W)")
add("v4.p1a.cells.total", "30", "design", "celle mossa x materiale (6 x 5)")
for ph in ("moves_1_20", "moves_21_40", "moves_41_plus"):
    for p in "WB":
        x = J(P1, "full", "P1b_phases", ph, p)
        add(f"v4.p1b.{ph}.{p.lower()}", f(x["signed_gap_test_pp"]), P1, f"gap appaiato fase {ph} (pp)")
        add(f"v4.p1b.{ph}.{p.lower()}.p", pval(x["placebo_p"]), P1, "p placebo")
fig = J(P1, "full", "fig_by_move_bin_matched")
add("v4.p1.bin1.w", f(fig["W"][0]["gap_pp"]), P1, "gap mosse 1-10 W (pp)")
add("v4.p1.bin1.b", f(fig["B"][0]["gap_pp"]), P1, "gap mosse 1-10 B (pp)")
mid = [r["gap_pp"] for p in "WB" for r in fig[p][1:5]]
add("v4.p1.mid.min", f(min(mid)), P1, "minimo gap fasce 11-60 (pp)")
add("v4.p1.mid.max", f(max(mid)), P1, "massimo gap fasce 11-60 (pp)")

P3 = "v4_P3_chess.json"
for k, lab in (("P3a_pca", "pca"), ("P3a_single", "mob")):
    for p in "WB":
        x = J(P3, "full", k, p)
        add(f"v4.p3a.{lab}.{p.lower()}", f(x["signed_gap_test_pp"]), P3, f"gap appaiato {lab} (pp)")
        add(f"v4.p3a.{lab}.{p.lower()}.p", pval(x["placebo_p"]), P3, "p placebo")
for p in "WB":
    x = J(P3, "full", "P3b_pca_within_mobility_quintiles", p)
    add(f"v4.p3b.{p.lower()}", f(x["signed_gap_test_pp"]), P3, "gap mappa a parità di mobilità (pp)")
    add(f"v4.p3b.{p.lower()}.p", pval(x["placebo_p"]), P3, "p placebo")
d3 = J(P3, "full", "P3d_by_move_bin")
add("v4.p3d.mob.bin1.w", f(d3["single"]["W"][0]["gap_pp"]), P3, "mobilità, gap mosse 1-10 W (pp)")
add("v4.p3d.mob.bin1.b", f(d3["single"]["B"][0]["gap_pp"]), P3, "mobilità, gap mosse 1-10 B (pp)")
c3 = J(P3, "full", "P3c")
add("v4.p3c.corr1", f(c3["corr_PC1_mobility"], 2), P3, "corr(PC1, mobilità) test")
add("v4.p3c.r2", f(c3["r2_PC1_on_mobility"], 2), P3, "R2 PC1 su mobilità")
E3 = "v4_P3e_flow.json"
for c, lab in (("depth1_vs_depth6", "d1d6"), ("depth3_vs_depth6", "d3d6")):
    for k, l2 in (("map", "map"), ("single", "mob")):
        x = J(E3, c, k)
        add(f"v4.p3e.{lab}.{l2}", f(x["ratio"]), E3, f"flusso {l2}: osservato / mediana placebo")
        add(f"v4.p3e.{lab}.{l2}.p", pval(x["p"]), E3, "p")
    add(f"v4.p3e.{lab}.times", f(J(E3, c, "map", "ratio") / J(E3, c, "single", "ratio")), E3, "rapporto mappa / mobilità")
add("v4.p3e.perms", str(J(E3, "design", "perms")), E3, "permutazioni")
PH = "v4_P3e_posthoc.json"
for c, lab in (("depth1_vs_depth6", "d1d6"), ("depth3_vs_depth6", "d3d6")):
    add(f"v4.p3e.post.{lab}.mm", f(J(PH, c, "mobility_material_plane", "ratio")), PH, "piano mobilità+materiale (post hoc)")
    add(f"v4.p3e.post.{lab}.rnd", f(J(PH, c, "random_planes", "median_ratio")), PH, "piani casuali, mediana (post hoc)")
    add(f"v4.p3e.post.{lab}.share", f(100 * J(PH, c, "random_planes", "share_below_pca"), 0), PH, "% piani casuali sotto la PCA")

P4 = "v4_P4_choices.json"
for spec, path in (("t15", ("thresholds", "tail15")), ("t35", ("thresholds", "tail35")),
                   ("nolev", ("feature_sets", "no_high_leverage4")), ("nocnt", ("feature_sets", "no_piece_counts"))):
    for p in "WB":
        x = J(P4, *path, "occupancy_matched", p)
        add(f"v4.p4.{spec}.{p.lower()}", f(x["signed_gap_test_pp"]), P4, f"gap appaiato {spec} (pp)")
add("v4.p4.pmax", pval(max(v[p][1] for t in ("occupancy_matched", "P1a_stratified") for v in J(P4, "summary", t, "cells").values() for p in "WB")), P4, "p massimo fra le specifiche")

P5 = "v4_P5_horse.json"
add("v4.p5.ari.map", f(J(P5, "full_sample", "ARI_map"), 2), P5, "ARI mappa")
add("v4.p5.ari.map.p", pval(J(P5, "full_sample", "p_map")), P5, "p ARI mappa")
add("v4.p5.ari.map.test", f(J(P5, "out_of_sample", "ARI_map_test"), 2), P5, "ARI mappa fuori campione")
add("v4.p5.ari.simple", f(J(P5, "full_sample", "ARI_simple"), 2), P5, "ARI scelte finali")
add("v4.p5.ari.simple.test", f(J(P5, "out_of_sample", "ARI_simple_test"), 2), P5, "ARI scelte finali fuori campione")
add("v4.p5.diff.lo", f(J(P5, "difference", "ci95")[0], 2), P5, "IC differenza, basso")
add("v4.p5.diff.hi", f(J(P5, "difference", "ci95")[1], 2), P5, "IC differenza, alto")
add("v4.p5.runs", str(len(J(P5, "runs"))), P5, "corse simulate")
add("v4.p5.evr", f(100 * J(P5, "full_sample", "evr_map"), 0), P5, "varianza PC1+PC2 (%)")
P5h = "v4_P5_posthoc.json"
add("v4.p5.post.blocks", f(J(P5h, "choices_10_blocks", "ARI"), 2), P5h, "ARI traiettoria grezza scelte (post hoc)")
add("v4.p5.post.blocks.test", f(J(P5h, "choices_10_blocks", "ARI_test"), 2), P5h, "idem fuori campione")

MK = "v4_markets.json"
if (OUT / MK).exists():
    for lab, l2 in (("completo", "full"), ("solo_comportamento", "beh")):
        a = J(MK, "P2", lab, "P2a_bootstrap_markets")
        add(f"v4.mkt.p2a.{l2}.lo", f(a["ci95"][0]), MK, "P2a IC 95% basso (pp)")
        add(f"v4.mkt.p2a.{l2}.hi", f(a["ci95"][1]), MK, "P2a IC 95% alto (pp)")
        b = J(MK, "P2", lab, "P2b_leave_one_market_out")
        add(f"v4.mkt.p2b.{l2}.min", f(b["min"]), MK, "P2b gap minimo (pp)")
        add(f"v4.mkt.p2b.{l2}.max", f(b["max"]), MK, "P2b gap massimo (pp)")
        add(f"v4.mkt.p2b.{l2}.p95", f(b["placebo_p95_ref"]), MK, "placebo p95 di riferimento (pp)")
        c = J(MK, "P2", lab, "P2c_flow_skill_lomo")
        add(f"v4.mkt.p2c.{l2}.min", f(c["min"]), MK, "P2c rapporto minimo")
        add(f"v4.mkt.p2c.{l2}.max", f(c["max"]), MK, "P2c rapporto massimo")
        for t in ("15", "35"):
            add(f"v4.mkt.p4.{l2}.t{t}", f(J(MK, "P4", lab, f"tail{t}", "gap_test_pp")), MK, f"T2 code {t}% (pp)")
        add(f"v4.mkt.p3a.{l2}.map", f(J(MK, "P3", lab, "cash_rel", "P3a_map", "gap_test_pp")), MK, "T2 mappa (pp)")
        for sg, l3 in (("cash_rel", "cash"), ("trade_freq", "freq")):
            x = J(MK, "P3", lab, sg)
            add(f"v4.mkt.p3a.{l2}.{l3}", f(x["P3a_single"]["gap_test_pp"]), MK, f"mappa 1D {sg} (pp)")
            add(f"v4.mkt.p3a.{l2}.{l3}.p", pval(x["P3a_single"]["p"]), MK, "p")
            add(f"v4.mkt.p3b.{l2}.{l3}", f(x["P3b_map_within_quintiles"]["gap_test_pp"]), MK, f"mappa a parità di {sg} (pp)")
            add(f"v4.mkt.p3b.{l2}.{l3}.p", pval(x["P3b_map_within_quintiles"]["p"]), MK, "p")
            add(f"v4.mkt.p3c.{l2}.{l3}.pc1", f(J(MK, "P3", lab, "P3c", sg, "corr_PC1"), 2), MK, f"corr(PC1, {sg})")
        for ct in ("skill", "rep"):
            for k, l3 in (("map", "map"), ("cash_rel", "cash"), ("trade_freq", "freq")):
                y = J(MK, "P3e", lab, ct, k)
                add(f"v4.mkt.p3e.{l2}.{ct}.{l3}", f(y["ratio"]), MK, f"flusso {ct} {k}: rapporto")
                add(f"v4.mkt.p3e.{l2}.{ct}.{l3}.p", pval(y["p"]), MK, "p")
    add("v4.mkt.p2b.n", str(J(MK, "P2", "completo", "P2b_leave_one_market_out", "n")), MK, "ripetizioni leave-one-market-out")
    add("v4.mkt.p2a.nmk", str(J(MK, "P2", "completo", "P2a_bootstrap_markets", "n_test_markets")), MK, "mercati del test")
    add("v4.mkt.p4.pmax", pval(max(J(MK, "P4", l, f"tail{t}", "p") for l in ("completo", "solo_comportamento") for t in ("15", "35"))), MK, "p massimo P4 mercati")

MP = "v4_markets_posthoc.json"
if (OUT / MP).exists():
    A = J(MP, "a_paired_bootstrap_difference")
    for k, v in A.items():
        lab, sg = k.split("|"); l2 = "full" if lab == "completo" else "beh"; l3 = "cash" if sg == "cash_rel" else "freq"
        add(f"v4.mkt.post.diff.{l2}.{l3}", f(v["diff_pp"]), MP, "differenza mappa - misura singola (pp, post hoc)")
        add(f"v4.mkt.post.diff.{l2}.{l3}.lo", f(v["ci95"][0]), MP, "IC 95% basso")
        add(f"v4.mkt.post.diff.{l2}.{l3}.hi", f(v["ci95"][1]), MP, "IC 95% alto")
    Bq = J(MP, "b_p3b_min3_trader")
    gs = [v["gap_test_pp"] for v in Bq.values()]; ps = [v["p"] for v in Bq.values()]
    add("v4.mkt.post.p3b.min", f(min(gs)), MP, "P3b soglia 3, gap minimo (pp, post hoc)")
    add("v4.mkt.post.p3b.max", f(max(gs)), MP, "P3b soglia 3, gap massimo (pp, post hoc)")
    add("v4.mkt.post.p3b.pmin", pval(min(ps)), MP, "P3b soglia 3, p minimo")
    add("v4.mkt.post.p3b.pmax", pval(max(ps)), MP, "P3b soglia 3, p massimo")
    C = J(MP, "c_clean_maps")
    for k, l3 in (("beh_no_orders|trade_freq", "noord"), ("beh_no_assets|cash_rel", "noass")):
        add(f"v4.mkt.post.clean.{l3}.p3a", f(C[k]["P3a_map"]["gap_test_pp"]), MP, "mappa pulita, gap (pp)")
        add(f"v4.mkt.post.clean.{l3}.p3b", f(C[k]["P3b"]["gap_test_pp"]), MP, "mappa pulita, gap a parità di misura (pp)")
        add(f"v4.mkt.post.clean.{l3}.p3b.p", pval(C[k]["P3b"]["p"]), MP, "p")

tex = ["% FILE GENERATO DA paper/v4/make_numbers_v4.py -- NON MODIFICARE A MANO",
       "% Da caricare dopo numbers.tex (la macro \\val e' definita li').", "\\makeatletter"]
tex += [f"\\expandafter\\def\\csname val@{k}\\endcsname{{{v}}}  % {d} | {s}" for k, v, s, d in E]
tex += ["\\makeatother", ""]
DEST.mkdir(parents=True, exist_ok=True)
(DEST / "numbers_v4.tex").write_text("\n".join(tex), encoding="utf-8")
idx = ["| chiave | valore | descrizione | fonte |", "|---|---|---|---|"] + [f"| `{k}` | {v} | {d} | `{s}` |" for k, v, s, d in E]
(DEST / "numbers_v4_index.md").write_text("# Indice dei numeri V4\n\n" + "\n".join(idx) + "\n", encoding="utf-8")
print(len(E), "valori")
