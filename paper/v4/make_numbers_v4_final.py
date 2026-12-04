"""Genera paper/v4/numbers_v4_final.tex e numbers_v4_final_index.md dai JSON dei controlli finali (mail del 28/11/2026).
Chiavi v4f.*. Da caricare dopo numbers_v4 (stessa macro \\val). Nessun numero a mano."""
import json, math, os
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

OUT = Path(os.environ.get("V4_OUT", "."))
DEST = Path(os.environ.get("V4_DEST", "."))
E = []


def J(name, *path):
    o = json.loads((OUT / name).read_text(encoding="utf-8"))
    for p in path: o = o[p]
    return o


def f(x, d=2):
    if x is None or (isinstance(x, float) and math.isnan(x)): raise ValueError("valore mancante")
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


def pval(p):
    return f(p, 3) if p >= 0.0005 else f"{p:.4f}"


def add(k, v, s, d): E.append((k, v, s, d))


# ---------------- punto 1: cavallo ----------------
H = "v4_final_horse.json"
if (OUT / H).exists():
    add("v4f.h.R", str(J(H, "design", "R")), H, "repliche")
    add("v4f.h.ntrain", str(2 * J(H, "design", "runs_per_rule_train")), H, "corse di training per replica")
    add("v4f.h.ntest", str(2 * J(H, "design", "runs_per_rule_test")), H, "corse di test nuove per replica")
    cc = J(H, "construction_check_P5_split")
    for k, l in (("M1_map_cells", "map"), ("M2_final_choices", "final"), ("M3_raw_choice_path", "raw")):
        add(f"v4f.h.p5.{l}", f(cc[k]["ARI_test"]), H, f"ARI test sulla divisione di P5, {k} (riproduzione)")
    for k, l in (("M1_map_cells", "map"), ("M2_final_choices", "final"), ("M3_raw_choice_path", "raw"),
                 ("M4_raw_state_path", "rawstate"), ("M5_map_path", "mappath")):
        s = J(H, "summary_test", k)
        add(f"v4f.h.{l}.mean", f(s["mean"]), H, f"ARI test medio {k}")
        add(f"v4f.h.{l}.sd", f(s["sd"]), H, f"deviazione standard ARI test {k}")
        add(f"v4f.h.{l}.min", f(s["min"]), H, f"ARI test minimo {k}")
        add(f"v4f.h.{l}.max", f(s["max"]), H, f"ARI test massimo {k}")
        add(f"v4f.h.{l}.share", f(100 * s["share_ge_05"], 0), H, f"% repliche con ARI >= 0,5 {k}")
    for key, l in (("M1_map_cells-M2_final_choices", "mapfinal"), ("M1_map_cells-M3_raw_choice_path", "mapraw"),
                   ("M5_map_path-M3_raw_choice_path", "pathraw"), ("M5_map_path-M1_map_cells", "pathmap")):
        d = J(H, "paired_differences_test", key)
        add(f"v4f.h.d.{l}", f(d["mean"]), H, f"differenza media {key}")
        add(f"v4f.h.d.{l}.lo", f(d["ci95"][0]), H, "IC 95% basso (t, repliche)")
        add(f"v4f.h.d.{l}.hi", f(d["ci95"][1]), H, "IC 95% alto")
        add(f"v4f.h.d.{l}.share", f(100 * d["share_pos"], 0), H, "% repliche con differenza > 0")
        if d.get("wilcoxon_p") is not None:
            add(f"v4f.h.d.{l}.wp", pval(d["wilcoxon_p"]), H, "p test di Wilcoxon (pareggi esclusi)")
        add(f"v4f.h.d.{l}.ties", f(100 * d["share_tie"], 0), H, "% repliche con pareggio")
    add("v4f.h.coh.ir", f(J(H, "coherence_check", "impulse", "got"), 3), H, "controllo coerenza IR (rif. 0,965)")
    add("v4f.h.coh.rl", f(J(H, "coherence_check", "reinforcement", "got"), 3), H, "controllo coerenza RL (rif. 0,207)")

# ---------------- punto 3: scacchi ----------------
C = "v4_final_chess.json"
if (OUT / C).exists():
    for ct, l in (("depth1_vs_depth6", "d1"), ("depth3_vs_depth6", "d3")):
        for m, lm in (("A_pca_map", "map"), ("B_mobility", "mob"), ("C_mobility_material", "mm"),
                      ("AB_map_plus_mobility", "mapmob"), ("AC_map_plus_mob_mat", "mapmm")):
            add(f"v4f.c.{l}.{lm}", f(J(C, ct, "main_split", m, "AUC"), 3), C, f"AUC test {ct} {m}")
            ci = J(C, ct, "bootstrap_ci95", m)
            add(f"v4f.c.{l}.{lm}.lo", f(ci[0], 3), C, "IC 95% bootstrap basso"); add(f"v4f.c.{l}.{lm}.hi", f(ci[1], 3), C, "IC 95% alto")
            r = J(C, ct, "repeated_splits", m)
            add(f"v4f.c.{l}.{lm}.rmean", f(r["mean"], 3), C, "AUC medio su 20 divisioni"); add(f"v4f.c.{l}.{lm}.rsd", f(r["sd"], 3), C, "deviazione standard")
        for k, lk in (("A-B_mobility", "mapmob"), ("A-C_mobility_material", "mapmm"),
                      ("AB_map_plus_mobility-B_mobility", "incmob"), ("AC_map_plus_mob_mat-C_mobility_material", "incmm")):
            d = J(C, ct, "diff_main", k)
            add(f"v4f.c.{l}.d.{lk}", f(d["point"], 3), C, f"differenza AUC {k}")
            add(f"v4f.c.{l}.d.{lk}.lo", f(d["ci95"][0], 3), C, "IC 95% basso"); add(f"v4f.c.{l}.d.{lk}.hi", f(d["ci95"][1], 3), C, "IC 95% alto")
        for o, lo in (("B_mobility", "mob"), ("C_mobility_material", "mm")):
            add(f"v4f.c.{l}.share.{lo}", f(100 * J(C, ct, "repeated_share_A_gt", o), 0), C, f"% divisioni con mappa > {o}")
        for k, lk in (("AB_map_plus_mobility-B_mobility", "incmob"), ("AC_map_plus_mob_mat-C_mobility_material", "incmm")):
            add(f"v4f.c.{l}.share.{lk}", f(100 * J(C, ct, "repeated_increment", k, "share_pos"), 0), C, f"% divisioni con incremento > 0 {k}")
        pl = J(C, ct, "placebo")
        add(f"v4f.c.{l}.plac.p95", f(max(v["p95"] for v in pl.values()), 3), C, "placebo comune: p95 massimo fra i tre metodi")
        add(f"v4f.c.{l}.plac.med", f(sum(v["median"] for v in pl.values()) / 3), C, "placebo: mediana media")
        rp = J(C, ct, "random_planes")
        add(f"v4f.c.{l}.rand.share", f(100 * rp["share_below_pca"], 0), C, "% piani casuali sotto la mappa")
        add(f"v4f.c.{l}.rand.med", f(rp["median"], 3), C, "AUC mediano piani casuali")
        mm = J(C, ct, "main_split")
        best = max(mm["B_mobility"]["AUC"], mm["C_mobility_material"]["AUC"])
        add(f"v4f.c.{l}.ratio.best", f(100 * mm["A_pca_map"]["AUC"] / best, 0), C, "AUC mappa / migliore misura nota (%)")
        add(f"v4f.c.{l}.ngames", str(J(C, ct, "n_games", "total")), C, "partite nei due corpora")
    add("v4f.c.nsplit", str(J(C, "design", "n_splits")), C, "divisioni ripetute")
    add("v4f.c.nplac", str(J(C, "design", "n_placebo")), C, "permutazioni placebo")
    add("v4f.c.nrand", str(J(C, "design", "n_random_planes")), C, "piani casuali")

CX = "v4_final_chess_extra.json"
if (OUT / CX).exists():
    for ct, l in (("depth1_vs_depth6", "d1"), ("depth3_vs_depth6", "d3")):
        x = J(CX, ct)
        add(f"v4f.cx.{l}.len", f(x["main_auc"]["length"], 3), CX, "AUC della sola lunghezza della partita (post hoc)")
        add(f"v4f.cx.{l}.len.lo", f(x["length_ci95"][0], 3), CX, "IC 95% basso"); add(f"v4f.cx.{l}.len.hi", f(x["length_ci95"][1], 3), CX, "IC 95% alto")
        for m, lm in (("A", "map"), ("B", "mob"), ("C", "mm")):
            add(f"v4f.cx.{l}.{lm}len", f(x["main_auc"][f"{m}+length"], 3), CX, f"AUC {m} + lunghezza")
            y = x["increment_over_length"][m]
            add(f"v4f.cx.{l}.inc.{lm}", f(y["point"], 3), CX, f"incremento di {m} sulla lunghezza")
            add(f"v4f.cx.{l}.inc.{lm}.lo", f(y["ci95"][0], 3), CX, "IC 95% basso"); add(f"v4f.cx.{l}.inc.{lm}.hi", f(y["ci95"][1], 3), CX, "IC 95% alto")
            add(f"v4f.cx.{l}.inc.{lm}.share", f(100 * x["repeated_share_increment_pos"][m], 0), CX, "% divisioni con incremento > 0")
        rp = x["random_plane_plus_mm"]
        add(f"v4f.cx.{l}.rpmm.med", f(rp["median"], 3), CX, "AUC mediano piano casuale + mobilita' + materiale")
        add(f"v4f.cx.{l}.rpmm.gain", f(rp["median_gain"], 3), CX, "guadagno mediano del piano casuale su mobilita' + materiale")
        add(f"v4f.cx.{l}.rpmm.mapgain", f(rp["map_gain"], 3), CX, "guadagno della mappa su mobilita' + materiale")
        add(f"v4f.cx.{l}.rpmm.share", f(100 * rp["share_below_map"], 0), CX, "% piani casuali (+ mob + mat) sotto la mappa (+ mob + mat)")

# ---------------- punto 2: mercati ----------------
M = "v4_final_markets.json"
if (OUT / M).exists():
    for lab, l2 in (("completo", "full"), ("solo_comportamento", "beh")):
        for ct in ("skill", "rep"):
            for t, lt in (("T1_angle", "angle"), ("T3_flow", "flow")):
                for sc in ("old", "new"):
                    x = J(M, lab, ct, t, sc)
                    dd = 1 if t == "T1_angle" else 2
                    add(f"v4f.m.{l2}.{ct}.{lt}.{sc}.obs", f(x["obs"], 1 if t == "T1_angle" else 4), M, f"{t} {ct} osservato")
                    add(f"v4f.m.{l2}.{ct}.{lt}.{sc}.ratio", f(x["ratio"], 1), M, f"{t} {ct} rapporto con la mediana del null ({sc})")
                    add(f"v4f.m.{l2}.{ct}.{lt}.{sc}.p95", f(x["null_p95"], dd if t == "T1_angle" else 4), M, f"{t} {ct} null p95 ({sc})")
                    add(f"v4f.m.{l2}.{ct}.{lt}.{sc}.p", pval(x["p"]), M, f"{t} {ct} p ({sc})")
    ps = [J(M, lab, ct, t, "new", "p") for lab in ("completo", "solo_comportamento") for ct in ("skill", "rep") for t in ("T1_angle", "T3_flow")]
    add("v4f.m.pmax.new", pval(max(ps)), M, "p massimo con gli schemi nuovi")
    rs = [J(M, lab, ct, t, "new", "ratio") for lab in ("completo", "solo_comportamento") for ct in ("skill", "rep") for t in ("T1_angle", "T3_flow")]
    add("v4f.m.ratio.min.new", f(min(rs), 1), M, "rapporto minimo con gli schemi nuovi")
    add("v4f.m.ratio.max.new", f(max(rs), 1), M, "rapporto massimo con gli schemi nuovi")
    add("v4f.m.nheld", str(sum(J(M, lab, ct, "holds_new", t) for lab in ("completo", "solo_comportamento") for ct in ("skill", "rep") for t in ("T1_angle", "T3_flow"))), M, "confronti che reggono (su 8)")
    add("v4f.m.sametraders", f(100 * J(M, "structure", "same_traders_both_reps_share"), 0), M, "% mercati con gli stessi trader nelle due ripetizioni")
    add("v4f.m.nperm", f"{J(M, 'design', 'perms'):,}", M, "permutazioni")
    add("v4f.m.nmk", str(J(M, "structure", "n_markets")), M, "mercati")

# ---------------- aggiunta del 04/12/2026: robustezza, controesempi, learning direction a parita' di stimatore ----------------
RH = "v4_final_robust_horse.json"
if (OUT / RH).exists():
    S_ = J(RH, "summary")
    for g in ("3x3", "5x5"):
        add(f"v4f.rh.map{g[0]}.mean", f(S_[f"map_{g}"]["mean"]), RH, f"ARI medio mappa griglia {g}")
        add(f"v4f.rh.map{g[0]}.share", f(100 * S_[f"map_{g}"]["share_ge_05"], 0), RH, f"% repliche ARI >= 0,5, griglia {g}")
    import numpy as _np
    R_ = J(RH, "replications")
    for g in ("3x3", "5x5"):
        add(f"v4f.rh.map{g[0]}.gtraw", f(100 * _np.mean([e[f"map_{g}"] > e["raw_choice_path"] for e in R_]), 0), RH, f"% repliche mappa {g} > traiettoria grezza")
    add("v4f.rh.c1.map", f(S_["C1_map"]["mean"]), RH, "controesempio: ARI medio mappa, gruppi finti"); add("v4f.rh.c1.raw", f(S_["C1_raw"]["mean"]), RH, "controesempio: ARI medio grezza")
RC = "v4_final_robust_chess.json"
if (OUT / RC).exists():
    for ct, l in (("depth1_vs_depth6", "d1"), ("depth3_vs_depth6", "d3")):
        for g in ("3x3", "5x5"):
            for m, lm in (("A_pca_map", "map"), ("B_mobility", "mob"), ("C_mobility_material", "mm")):
                add(f"v4f.rc.{l}.g{g[0]}.{lm}", f(J(RC, "R2", ct, g, "main", m), 3), RC, f"AUC {ct} griglia {g} {m}")
    for m, lm in (("A_pca_map", "map"), ("B_mobility", "mob"), ("C_mobility_material", "mm")):
        add(f"v4f.rc.c2.{lm}", f(J(RC, "C2", "mean", m), 2), RC, f"controesempio depth6 vs depth6: AUC medio {m}")
RM = "v4_final_robust_markets.json"
if (OUT / RM).exists():
    add("v4f.rm.pmax", pval(max(v[t]["p"] for v in J(RM, "R3").values() for t in ("T1_angle", "T3_flow"))), RM, "p massimo con 5.000 permutazioni")
    add("v4f.rm.nperm", "5,000", RM, "permutazioni R3")
LG = "risultati_ldt_grezzo_vs_cella.json"
if (OUT / LG).exists():
    for k, lk in (("completo|proj~err", "proj"), ("completo|dbid~over", "bid")):
        x = J(LG, k)
        add(f"v4f.l.{lk}.raw", f(x["beta_grezzo"]), LG, f"stima grezza aggregata {k}")
        add(f"v4f.l.{lk}.raw.lo", f(x["ic95_grezzo"][0]), LG, "IC 95% basso"); add(f"v4f.l.{lk}.raw.hi", f(x["ic95_grezzo"][1]), LG, "IC 95% alto")

tex = ["% FILE GENERATO DA paper/v4/make_numbers_v4_final.py -- NON MODIFICARE A MANO",
       "% Controlli finali (mail del prof. Ghiaie del 28/11/2026). Da caricare dopo numbers_v4.", "\\makeatletter"]
tex += [f"\\expandafter\\def\\csname val@{k}\\endcsname{{{v}}}  % {d} | {s}" for k, v, s, d in E]
tex += ["\\makeatother", ""]
(DEST / "numbers_v4_final.tex").write_text("\n".join(tex), encoding="utf-8")
idx = ["| chiave | valore | descrizione | fonte |", "|---|---|---|---|"] + [f"| `{k}` | {v} | {d} | `{s}` |" for k, v, s, d in E]
(DEST / "numbers_v4_final_index.md").write_text("# Indice dei numeri dei controlli finali V4\n\n" + "\n".join(idx) + "\n", encoding="utf-8")
print(len(E), "valori")
