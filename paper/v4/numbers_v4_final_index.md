# Indice dei numeri dei controlli finali V4

| chiave | valore | descrizione | fonte |
|---|---|---|---|
| `v4f.h.R` | 20 | repliche | `v4_final_horse.json` |
| `v4f.h.ntrain` | 80 | corse di training per replica | `v4_final_horse.json` |
| `v4f.h.ntest` | 80 | corse di test nuove per replica | `v4_final_horse.json` |
| `v4f.h.p5.map` | 0.63 | ARI test sulla divisione di P5, M1_map_cells (riproduzione) | `v4_final_horse.json` |
| `v4f.h.p5.final` | 0.29 | ARI test sulla divisione di P5, M2_final_choices (riproduzione) | `v4_final_horse.json` |
| `v4f.h.p5.raw` | 0.81 | ARI test sulla divisione di P5, M3_raw_choice_path (riproduzione) | `v4_final_horse.json` |
| `v4f.h.map.mean` | 0.54 | ARI test medio M1_map_cells | `v4_final_horse.json` |
| `v4f.h.map.sd` | 0.13 | deviazione standard ARI test M1_map_cells | `v4_final_horse.json` |
| `v4f.h.map.min` | 0.32 | ARI test minimo M1_map_cells | `v4_final_horse.json` |
| `v4f.h.map.max` | 0.76 | ARI test massimo M1_map_cells | `v4_final_horse.json` |
| `v4f.h.map.share` | 65 | % repliche con ARI >= 0,5 M1_map_cells | `v4_final_horse.json` |
| `v4f.h.final.mean` | 0.15 | ARI test medio M2_final_choices | `v4_final_horse.json` |
| `v4f.h.final.sd` | 0.07 | deviazione standard ARI test M2_final_choices | `v4_final_horse.json` |
| `v4f.h.final.min` | 0.08 | ARI test minimo M2_final_choices | `v4_final_horse.json` |
| `v4f.h.final.max` | 0.35 | ARI test massimo M2_final_choices | `v4_final_horse.json` |
| `v4f.h.final.share` | 0 | % repliche con ARI >= 0,5 M2_final_choices | `v4_final_horse.json` |
| `v4f.h.raw.mean` | 0.36 | ARI test medio M3_raw_choice_path | `v4_final_horse.json` |
| `v4f.h.raw.sd` | 0.20 | deviazione standard ARI test M3_raw_choice_path | `v4_final_horse.json` |
| `v4f.h.raw.min` | 0.15 | ARI test minimo M3_raw_choice_path | `v4_final_horse.json` |
| `v4f.h.raw.max` | 1.00 | ARI test massimo M3_raw_choice_path | `v4_final_horse.json` |
| `v4f.h.raw.share` | 15 | % repliche con ARI >= 0,5 M3_raw_choice_path | `v4_final_horse.json` |
| `v4f.h.rawstate.mean` | 0.30 | ARI test medio M4_raw_state_path | `v4_final_horse.json` |
| `v4f.h.rawstate.sd` | 0.20 | deviazione standard ARI test M4_raw_state_path | `v4_final_horse.json` |
| `v4f.h.rawstate.min` | 0.10 | ARI test minimo M4_raw_state_path | `v4_final_horse.json` |
| `v4f.h.rawstate.max` | 1.00 | ARI test massimo M4_raw_state_path | `v4_final_horse.json` |
| `v4f.h.rawstate.share` | 5 | % repliche con ARI >= 0,5 M4_raw_state_path | `v4_final_horse.json` |
| `v4f.h.mappath.mean` | 0.49 | ARI test medio M5_map_path | `v4_final_horse.json` |
| `v4f.h.mappath.sd` | 0.24 | deviazione standard ARI test M5_map_path | `v4_final_horse.json` |
| `v4f.h.mappath.min` | 0.22 | ARI test minimo M5_map_path | `v4_final_horse.json` |
| `v4f.h.mappath.max` | 1.00 | ARI test massimo M5_map_path | `v4_final_horse.json` |
| `v4f.h.mappath.share` | 45 | % repliche con ARI >= 0,5 M5_map_path | `v4_final_horse.json` |
| `v4f.h.d.mapfinal` | 0.39 | differenza media M1_map_cells-M2_final_choices | `v4_final_horse.json` |
| `v4f.h.d.mapfinal.lo` | 0.32 | IC 95% basso (t, repliche) | `v4_final_horse.json` |
| `v4f.h.d.mapfinal.hi` | 0.45 | IC 95% alto | `v4_final_horse.json` |
| `v4f.h.d.mapfinal.share` | 100 | % repliche con differenza > 0 | `v4_final_horse.json` |
| `v4f.h.d.mapfinal.wp` | 0.0001 | p test di Wilcoxon (pareggi esclusi) | `v4_final_horse.json` |
| `v4f.h.d.mapfinal.ties` | 0 | % repliche con pareggio | `v4_final_horse.json` |
| `v4f.h.d.mapraw` | 0.18 | differenza media M1_map_cells-M3_raw_choice_path | `v4_final_horse.json` |
| `v4f.h.d.mapraw.lo` | 0.07 | IC 95% basso (t, repliche) | `v4_final_horse.json` |
| `v4f.h.d.mapraw.hi` | 0.28 | IC 95% alto | `v4_final_horse.json` |
| `v4f.h.d.mapraw.share` | 85 | % repliche con differenza > 0 | `v4_final_horse.json` |
| `v4f.h.d.mapraw.wp` | 0.006 | p test di Wilcoxon (pareggi esclusi) | `v4_final_horse.json` |
| `v4f.h.d.mapraw.ties` | 0 | % repliche con pareggio | `v4_final_horse.json` |
| `v4f.h.d.pathraw` | 0.13 | differenza media M5_map_path-M3_raw_choice_path | `v4_final_horse.json` |
| `v4f.h.d.pathraw.lo` | 0.05 | IC 95% basso (t, repliche) | `v4_final_horse.json` |
| `v4f.h.d.pathraw.hi` | 0.21 | IC 95% alto | `v4_final_horse.json` |
| `v4f.h.d.pathraw.share` | 90 | % repliche con differenza > 0 | `v4_final_horse.json` |
| `v4f.h.d.pathraw.wp` | 0.0000 | p test di Wilcoxon (pareggi esclusi) | `v4_final_horse.json` |
| `v4f.h.d.pathraw.ties` | 10 | % repliche con pareggio | `v4_final_horse.json` |
| `v4f.h.d.pathmap` | -0.05 | differenza media M5_map_path-M1_map_cells | `v4_final_horse.json` |
| `v4f.h.d.pathmap.lo` | -0.17 | IC 95% basso (t, repliche) | `v4_final_horse.json` |
| `v4f.h.d.pathmap.hi` | 0.08 | IC 95% alto | `v4_final_horse.json` |
| `v4f.h.d.pathmap.share` | 25 | % repliche con differenza > 0 | `v4_final_horse.json` |
| `v4f.h.d.pathmap.wp` | 0.332 | p test di Wilcoxon (pareggi esclusi) | `v4_final_horse.json` |
| `v4f.h.d.pathmap.ties` | 0 | % repliche con pareggio | `v4_final_horse.json` |
| `v4f.h.coh.ir` | 0.987 | controllo coerenza IR (rif. 0,965) | `v4_final_horse.json` |
| `v4f.h.coh.rl` | 0.229 | controllo coerenza RL (rif. 0,207) | `v4_final_horse.json` |
| `v4f.c.d1.map` | 0.661 | AUC test depth1_vs_depth6 A_pca_map | `v4_final_chess.json` |
| `v4f.c.d1.map.lo` | 0.637 | IC 95% bootstrap basso | `v4_final_chess.json` |
| `v4f.c.d1.map.hi` | 0.684 | IC 95% alto | `v4_final_chess.json` |
| `v4f.c.d1.map.rmean` | 0.666 | AUC medio su 20 divisioni | `v4_final_chess.json` |
| `v4f.c.d1.map.rsd` | 0.008 | deviazione standard | `v4_final_chess.json` |
| `v4f.c.d1.mob` | 0.685 | AUC test depth1_vs_depth6 B_mobility | `v4_final_chess.json` |
| `v4f.c.d1.mob.lo` | 0.662 | IC 95% bootstrap basso | `v4_final_chess.json` |
| `v4f.c.d1.mob.hi` | 0.708 | IC 95% alto | `v4_final_chess.json` |
| `v4f.c.d1.mob.rmean` | 0.685 | AUC medio su 20 divisioni | `v4_final_chess.json` |
| `v4f.c.d1.mob.rsd` | 0.006 | deviazione standard | `v4_final_chess.json` |
| `v4f.c.d1.mm` | 0.695 | AUC test depth1_vs_depth6 C_mobility_material | `v4_final_chess.json` |
| `v4f.c.d1.mm.lo` | 0.672 | IC 95% bootstrap basso | `v4_final_chess.json` |
| `v4f.c.d1.mm.hi` | 0.717 | IC 95% alto | `v4_final_chess.json` |
| `v4f.c.d1.mm.rmean` | 0.703 | AUC medio su 20 divisioni | `v4_final_chess.json` |
| `v4f.c.d1.mm.rsd` | 0.010 | deviazione standard | `v4_final_chess.json` |
| `v4f.c.d1.mapmob` | 0.691 | AUC test depth1_vs_depth6 AB_map_plus_mobility | `v4_final_chess.json` |
| `v4f.c.d1.mapmob.lo` | 0.668 | IC 95% bootstrap basso | `v4_final_chess.json` |
| `v4f.c.d1.mapmob.hi` | 0.712 | IC 95% alto | `v4_final_chess.json` |
| `v4f.c.d1.mapmob.rmean` | 0.691 | AUC medio su 20 divisioni | `v4_final_chess.json` |
| `v4f.c.d1.mapmob.rsd` | 0.006 | deviazione standard | `v4_final_chess.json` |
| `v4f.c.d1.mapmm` | 0.714 | AUC test depth1_vs_depth6 AC_map_plus_mob_mat | `v4_final_chess.json` |
| `v4f.c.d1.mapmm.lo` | 0.692 | IC 95% bootstrap basso | `v4_final_chess.json` |
| `v4f.c.d1.mapmm.hi` | 0.735 | IC 95% alto | `v4_final_chess.json` |
| `v4f.c.d1.mapmm.rmean` | 0.716 | AUC medio su 20 divisioni | `v4_final_chess.json` |
| `v4f.c.d1.mapmm.rsd` | 0.010 | deviazione standard | `v4_final_chess.json` |
| `v4f.c.d1.d.mapmob` | -0.024 | differenza AUC A-B_mobility | `v4_final_chess.json` |
| `v4f.c.d1.d.mapmob.lo` | -0.042 | IC 95% basso | `v4_final_chess.json` |
| `v4f.c.d1.d.mapmob.hi` | -0.009 | IC 95% alto | `v4_final_chess.json` |
| `v4f.c.d1.d.mapmm` | -0.034 | differenza AUC A-C_mobility_material | `v4_final_chess.json` |
| `v4f.c.d1.d.mapmm.lo` | -0.053 | IC 95% basso | `v4_final_chess.json` |
| `v4f.c.d1.d.mapmm.hi` | -0.015 | IC 95% alto | `v4_final_chess.json` |
| `v4f.c.d1.d.incmob` | 0.005 | differenza AUC AB_map_plus_mobility-B_mobility | `v4_final_chess.json` |
| `v4f.c.d1.d.incmob.lo` | -0.004 | IC 95% basso | `v4_final_chess.json` |
| `v4f.c.d1.d.incmob.hi` | 0.014 | IC 95% alto | `v4_final_chess.json` |
| `v4f.c.d1.d.incmm` | 0.019 | differenza AUC AC_map_plus_mob_mat-C_mobility_material | `v4_final_chess.json` |
| `v4f.c.d1.d.incmm.lo` | 0.009 | IC 95% basso | `v4_final_chess.json` |
| `v4f.c.d1.d.incmm.hi` | 0.029 | IC 95% alto | `v4_final_chess.json` |
| `v4f.c.d1.share.mob` | 0 | % divisioni con mappa > B_mobility | `v4_final_chess.json` |
| `v4f.c.d1.share.mm` | 0 | % divisioni con mappa > C_mobility_material | `v4_final_chess.json` |
| `v4f.c.d1.share.incmob` | 85 | % divisioni con incremento > 0 AB_map_plus_mobility-B_mobility | `v4_final_chess.json` |
| `v4f.c.d1.share.incmm` | 100 | % divisioni con incremento > 0 AC_map_plus_mob_mat-C_mobility_material | `v4_final_chess.json` |
| `v4f.c.d1.plac.p95` | 0.577 | placebo comune: p95 massimo fra i tre metodi | `v4_final_chess.json` |
| `v4f.c.d1.plac.med` | 0.50 | placebo: mediana media | `v4_final_chess.json` |
| `v4f.c.d1.rand.share` | 72 | % piani casuali sotto la mappa | `v4_final_chess.json` |
| `v4f.c.d1.rand.med` | 0.649 | AUC mediano piani casuali | `v4_final_chess.json` |
| `v4f.c.d1.ratio.best` | 95 | AUC mappa / migliore misura nota (%) | `v4_final_chess.json` |
| `v4f.c.d1.ngames` | 3950 | partite nei due corpora | `v4_final_chess.json` |
| `v4f.c.d3.map` | 0.595 | AUC test depth3_vs_depth6 A_pca_map | `v4_final_chess.json` |
| `v4f.c.d3.map.lo` | 0.571 | IC 95% bootstrap basso | `v4_final_chess.json` |
| `v4f.c.d3.map.hi` | 0.620 | IC 95% alto | `v4_final_chess.json` |
| `v4f.c.d3.map.rmean` | 0.601 | AUC medio su 20 divisioni | `v4_final_chess.json` |
| `v4f.c.d3.map.rsd` | 0.009 | deviazione standard | `v4_final_chess.json` |
| `v4f.c.d3.mob` | 0.589 | AUC test depth3_vs_depth6 B_mobility | `v4_final_chess.json` |
| `v4f.c.d3.mob.lo` | 0.565 | IC 95% bootstrap basso | `v4_final_chess.json` |
| `v4f.c.d3.mob.hi` | 0.615 | IC 95% alto | `v4_final_chess.json` |
| `v4f.c.d3.mob.rmean` | 0.588 | AUC medio su 20 divisioni | `v4_final_chess.json` |
| `v4f.c.d3.mob.rsd` | 0.007 | deviazione standard | `v4_final_chess.json` |
| `v4f.c.d3.mm` | 0.624 | AUC test depth3_vs_depth6 C_mobility_material | `v4_final_chess.json` |
| `v4f.c.d3.mm.lo` | 0.599 | IC 95% bootstrap basso | `v4_final_chess.json` |
| `v4f.c.d3.mm.hi` | 0.649 | IC 95% alto | `v4_final_chess.json` |
| `v4f.c.d3.mm.rmean` | 0.638 | AUC medio su 20 divisioni | `v4_final_chess.json` |
| `v4f.c.d3.mm.rsd` | 0.008 | deviazione standard | `v4_final_chess.json` |
| `v4f.c.d3.mapmob` | 0.592 | AUC test depth3_vs_depth6 AB_map_plus_mobility | `v4_final_chess.json` |
| `v4f.c.d3.mapmob.lo` | 0.568 | IC 95% bootstrap basso | `v4_final_chess.json` |
| `v4f.c.d3.mapmob.hi` | 0.618 | IC 95% alto | `v4_final_chess.json` |
| `v4f.c.d3.mapmob.rmean` | 0.598 | AUC medio su 20 divisioni | `v4_final_chess.json` |
| `v4f.c.d3.mapmob.rsd` | 0.008 | deviazione standard | `v4_final_chess.json` |
| `v4f.c.d3.mapmm` | 0.618 | AUC test depth3_vs_depth6 AC_map_plus_mob_mat | `v4_final_chess.json` |
| `v4f.c.d3.mapmm.lo` | 0.593 | IC 95% bootstrap basso | `v4_final_chess.json` |
| `v4f.c.d3.mapmm.hi` | 0.643 | IC 95% alto | `v4_final_chess.json` |
| `v4f.c.d3.mapmm.rmean` | 0.628 | AUC medio su 20 divisioni | `v4_final_chess.json` |
| `v4f.c.d3.mapmm.rsd` | 0.009 | deviazione standard | `v4_final_chess.json` |
| `v4f.c.d3.d.mapmob` | 0.006 | differenza AUC A-B_mobility | `v4_final_chess.json` |
| `v4f.c.d3.d.mapmob.lo` | -0.016 | IC 95% basso | `v4_final_chess.json` |
| `v4f.c.d3.d.mapmob.hi` | 0.029 | IC 95% alto | `v4_final_chess.json` |
| `v4f.c.d3.d.mapmm` | -0.029 | differenza AUC A-C_mobility_material | `v4_final_chess.json` |
| `v4f.c.d3.d.mapmm.lo` | -0.050 | IC 95% basso | `v4_final_chess.json` |
| `v4f.c.d3.d.mapmm.hi` | -0.008 | IC 95% alto | `v4_final_chess.json` |
| `v4f.c.d3.d.incmob` | 0.002 | differenza AUC AB_map_plus_mobility-B_mobility | `v4_final_chess.json` |
| `v4f.c.d3.d.incmob.lo` | -0.014 | IC 95% basso | `v4_final_chess.json` |
| `v4f.c.d3.d.incmob.hi` | 0.020 | IC 95% alto | `v4_final_chess.json` |
| `v4f.c.d3.d.incmm` | -0.006 | differenza AUC AC_map_plus_mob_mat-C_mobility_material | `v4_final_chess.json` |
| `v4f.c.d3.d.incmm.lo` | -0.014 | IC 95% basso | `v4_final_chess.json` |
| `v4f.c.d3.d.incmm.hi` | 0.001 | IC 95% alto | `v4_final_chess.json` |
| `v4f.c.d3.share.mob` | 85 | % divisioni con mappa > B_mobility | `v4_final_chess.json` |
| `v4f.c.d3.share.mm` | 0 | % divisioni con mappa > C_mobility_material | `v4_final_chess.json` |
| `v4f.c.d3.share.incmob` | 85 | % divisioni con incremento > 0 AB_map_plus_mobility-B_mobility | `v4_final_chess.json` |
| `v4f.c.d3.share.incmm` | 0 | % divisioni con incremento > 0 AC_map_plus_mob_mat-C_mobility_material | `v4_final_chess.json` |
| `v4f.c.d3.plac.p95` | 0.554 | placebo comune: p95 massimo fra i tre metodi | `v4_final_chess.json` |
| `v4f.c.d3.plac.med` | 0.50 | placebo: mediana media | `v4_final_chess.json` |
| `v4f.c.d3.rand.share` | 78 | % piani casuali sotto la mappa | `v4_final_chess.json` |
| `v4f.c.d3.rand.med` | 0.578 | AUC mediano piani casuali | `v4_final_chess.json` |
| `v4f.c.d3.ratio.best` | 95 | AUC mappa / migliore misura nota (%) | `v4_final_chess.json` |
| `v4f.c.d3.ngames` | 3985 | partite nei due corpora | `v4_final_chess.json` |
| `v4f.c.nsplit` | 20 | divisioni ripetute | `v4_final_chess.json` |
| `v4f.c.nplac` | 200 | permutazioni placebo | `v4_final_chess.json` |
| `v4f.c.nrand` | 50 | piani casuali | `v4_final_chess.json` |
| `v4f.cx.d1.len` | 0.748 | AUC della sola lunghezza della partita (post hoc) | `v4_final_chess_extra.json` |
| `v4f.cx.d1.len.lo` | 0.727 | IC 95% basso | `v4_final_chess_extra.json` |
| `v4f.cx.d1.len.hi` | 0.769 | IC 95% alto | `v4_final_chess_extra.json` |
| `v4f.cx.d1.maplen` | 0.767 | AUC A + lunghezza | `v4_final_chess_extra.json` |
| `v4f.cx.d1.inc.map` | 0.019 | incremento di A sulla lunghezza | `v4_final_chess_extra.json` |
| `v4f.cx.d1.inc.map.lo` | 0.010 | IC 95% basso | `v4_final_chess_extra.json` |
| `v4f.cx.d1.inc.map.hi` | 0.028 | IC 95% alto | `v4_final_chess_extra.json` |
| `v4f.cx.d1.inc.map.share` | 100 | % divisioni con incremento > 0 | `v4_final_chess_extra.json` |
| `v4f.cx.d1.moblen` | 0.772 | AUC B + lunghezza | `v4_final_chess_extra.json` |
| `v4f.cx.d1.inc.mob` | 0.024 | incremento di B sulla lunghezza | `v4_final_chess_extra.json` |
| `v4f.cx.d1.inc.mob.lo` | 0.018 | IC 95% basso | `v4_final_chess_extra.json` |
| `v4f.cx.d1.inc.mob.hi` | 0.031 | IC 95% alto | `v4_final_chess_extra.json` |
| `v4f.cx.d1.inc.mob.share` | 100 | % divisioni con incremento > 0 | `v4_final_chess_extra.json` |
| `v4f.cx.d1.mmlen` | 0.811 | AUC C + lunghezza | `v4_final_chess_extra.json` |
| `v4f.cx.d1.inc.mm` | 0.063 | incremento di C sulla lunghezza | `v4_final_chess_extra.json` |
| `v4f.cx.d1.inc.mm.lo` | 0.049 | IC 95% basso | `v4_final_chess_extra.json` |
| `v4f.cx.d1.inc.mm.hi` | 0.078 | IC 95% alto | `v4_final_chess_extra.json` |
| `v4f.cx.d1.inc.mm.share` | 100 | % divisioni con incremento > 0 | `v4_final_chess_extra.json` |
| `v4f.cx.d1.rpmm.med` | 0.705 | AUC mediano piano casuale + mobilita' + materiale | `v4_final_chess_extra.json` |
| `v4f.cx.d1.rpmm.gain` | 0.010 | guadagno mediano del piano casuale su mobilita' + materiale | `v4_final_chess_extra.json` |
| `v4f.cx.d1.rpmm.mapgain` | 0.019 | guadagno della mappa su mobilita' + materiale | `v4_final_chess_extra.json` |
| `v4f.cx.d1.rpmm.share` | 82 | % piani casuali (+ mob + mat) sotto la mappa (+ mob + mat) | `v4_final_chess_extra.json` |
| `v4f.cx.d3.len` | 0.587 | AUC della sola lunghezza della partita (post hoc) | `v4_final_chess_extra.json` |
| `v4f.cx.d3.len.lo` | 0.561 | IC 95% basso | `v4_final_chess_extra.json` |
| `v4f.cx.d3.len.hi` | 0.612 | IC 95% alto | `v4_final_chess_extra.json` |
| `v4f.cx.d3.maplen` | 0.618 | AUC A + lunghezza | `v4_final_chess_extra.json` |
| `v4f.cx.d3.inc.map` | 0.031 | incremento di A sulla lunghezza | `v4_final_chess_extra.json` |
| `v4f.cx.d3.inc.map.lo` | 0.011 | IC 95% basso | `v4_final_chess_extra.json` |
| `v4f.cx.d3.inc.map.hi` | 0.052 | IC 95% alto | `v4_final_chess_extra.json` |
| `v4f.cx.d3.inc.map.share` | 100 | % divisioni con incremento > 0 | `v4_final_chess_extra.json` |
| `v4f.cx.d3.moblen` | 0.601 | AUC B + lunghezza | `v4_final_chess_extra.json` |
| `v4f.cx.d3.inc.mob` | 0.014 | incremento di B sulla lunghezza | `v4_final_chess_extra.json` |
| `v4f.cx.d3.inc.mob.lo` | -0.000 | IC 95% basso | `v4_final_chess_extra.json` |
| `v4f.cx.d3.inc.mob.hi` | 0.029 | IC 95% alto | `v4_final_chess_extra.json` |
| `v4f.cx.d3.inc.mob.share` | 100 | % divisioni con incremento > 0 | `v4_final_chess_extra.json` |
| `v4f.cx.d3.mmlen` | 0.647 | AUC C + lunghezza | `v4_final_chess_extra.json` |
| `v4f.cx.d3.inc.mm` | 0.060 | incremento di C sulla lunghezza | `v4_final_chess_extra.json` |
| `v4f.cx.d3.inc.mm.lo` | 0.037 | IC 95% basso | `v4_final_chess_extra.json` |
| `v4f.cx.d3.inc.mm.hi` | 0.086 | IC 95% alto | `v4_final_chess_extra.json` |
| `v4f.cx.d3.inc.mm.share` | 100 | % divisioni con incremento > 0 | `v4_final_chess_extra.json` |
| `v4f.cx.d3.rpmm.med` | 0.623 | AUC mediano piano casuale + mobilita' + materiale | `v4_final_chess_extra.json` |
| `v4f.cx.d3.rpmm.gain` | -0.001 | guadagno mediano del piano casuale su mobilita' + materiale | `v4_final_chess_extra.json` |
| `v4f.cx.d3.rpmm.mapgain` | -0.006 | guadagno della mappa su mobilita' + materiale | `v4_final_chess_extra.json` |
| `v4f.cx.d3.rpmm.share` | 6 | % piani casuali (+ mob + mat) sotto la mappa (+ mob + mat) | `v4_final_chess_extra.json` |
| `v4f.m.full.skill.angle.old.obs` | 22.6 | T1_angle skill osservato | `v4_final_markets.json` |
| `v4f.m.full.skill.angle.old.ratio` | 5.5 | T1_angle skill rapporto con la mediana del null (old) | `v4_final_markets.json` |
| `v4f.m.full.skill.angle.old.p95` | 7.4 | T1_angle skill null p95 (old) | `v4_final_markets.json` |
| `v4f.m.full.skill.angle.old.p` | 0.001 | T1_angle skill p (old) | `v4_final_markets.json` |
| `v4f.m.full.skill.angle.new.obs` | 22.6 | T1_angle skill osservato | `v4_final_markets.json` |
| `v4f.m.full.skill.angle.new.ratio` | 4.7 | T1_angle skill rapporto con la mediana del null (new) | `v4_final_markets.json` |
| `v4f.m.full.skill.angle.new.p95` | 9.0 | T1_angle skill null p95 (new) | `v4_final_markets.json` |
| `v4f.m.full.skill.angle.new.p` | 0.001 | T1_angle skill p (new) | `v4_final_markets.json` |
| `v4f.m.full.skill.flow.old.obs` | 0.0443 | T3_flow skill osservato | `v4_final_markets.json` |
| `v4f.m.full.skill.flow.old.ratio` | 8.1 | T3_flow skill rapporto con la mediana del null (old) | `v4_final_markets.json` |
| `v4f.m.full.skill.flow.old.p95` | 0.0083 | T3_flow skill null p95 (old) | `v4_final_markets.json` |
| `v4f.m.full.skill.flow.old.p` | 0.001 | T3_flow skill p (old) | `v4_final_markets.json` |
| `v4f.m.full.skill.flow.new.obs` | 0.0443 | T3_flow skill osservato | `v4_final_markets.json` |
| `v4f.m.full.skill.flow.new.ratio` | 7.3 | T3_flow skill rapporto con la mediana del null (new) | `v4_final_markets.json` |
| `v4f.m.full.skill.flow.new.p95` | 0.0091 | T3_flow skill null p95 (new) | `v4_final_markets.json` |
| `v4f.m.full.skill.flow.new.p` | 0.001 | T3_flow skill p (new) | `v4_final_markets.json` |
| `v4f.m.full.rep.angle.old.obs` | 7.5 | T1_angle rep osservato | `v4_final_markets.json` |
| `v4f.m.full.rep.angle.old.ratio` | 2.4 | T1_angle rep rapporto con la mediana del null (old) | `v4_final_markets.json` |
| `v4f.m.full.rep.angle.old.p95` | 5.4 | T1_angle rep null p95 (old) | `v4_final_markets.json` |
| `v4f.m.full.rep.angle.old.p` | 0.002 | T1_angle rep p (old) | `v4_final_markets.json` |
| `v4f.m.full.rep.angle.new.obs` | 7.5 | T1_angle rep osservato | `v4_final_markets.json` |
| `v4f.m.full.rep.angle.new.ratio` | 2.5 | T1_angle rep rapporto con la mediana del null (new) | `v4_final_markets.json` |
| `v4f.m.full.rep.angle.new.p95` | 5.6 | T1_angle rep null p95 (new) | `v4_final_markets.json` |
| `v4f.m.full.rep.angle.new.p` | 0.006 | T1_angle rep p (new) | `v4_final_markets.json` |
| `v4f.m.full.rep.flow.old.obs` | 0.0380 | T3_flow rep osservato | `v4_final_markets.json` |
| `v4f.m.full.rep.flow.old.ratio` | 7.7 | T3_flow rep rapporto con la mediana del null (old) | `v4_final_markets.json` |
| `v4f.m.full.rep.flow.old.p95` | 0.0076 | T3_flow rep null p95 (old) | `v4_final_markets.json` |
| `v4f.m.full.rep.flow.old.p` | 0.001 | T3_flow rep p (old) | `v4_final_markets.json` |
| `v4f.m.full.rep.flow.new.obs` | 0.0380 | T3_flow rep osservato | `v4_final_markets.json` |
| `v4f.m.full.rep.flow.new.ratio` | 6.8 | T3_flow rep rapporto con la mediana del null (new) | `v4_final_markets.json` |
| `v4f.m.full.rep.flow.new.p95` | 0.0088 | T3_flow rep null p95 (new) | `v4_final_markets.json` |
| `v4f.m.full.rep.flow.new.p` | 0.001 | T3_flow rep p (new) | `v4_final_markets.json` |
| `v4f.m.beh.skill.angle.old.obs` | 10.5 | T1_angle skill osservato | `v4_final_markets.json` |
| `v4f.m.beh.skill.angle.old.ratio` | 2.6 | T1_angle skill rapporto con la mediana del null (old) | `v4_final_markets.json` |
| `v4f.m.beh.skill.angle.old.p95` | 6.6 | T1_angle skill null p95 (old) | `v4_final_markets.json` |
| `v4f.m.beh.skill.angle.old.p` | 0.003 | T1_angle skill p (old) | `v4_final_markets.json` |
| `v4f.m.beh.skill.angle.new.obs` | 10.5 | T1_angle skill osservato | `v4_final_markets.json` |
| `v4f.m.beh.skill.angle.new.ratio` | 2.2 | T1_angle skill rapporto con la mediana del null (new) | `v4_final_markets.json` |
| `v4f.m.beh.skill.angle.new.p95` | 8.3 | T1_angle skill null p95 (new) | `v4_final_markets.json` |
| `v4f.m.beh.skill.angle.new.p` | 0.002 | T1_angle skill p (new) | `v4_final_markets.json` |
| `v4f.m.beh.skill.flow.old.obs` | 0.0223 | T3_flow skill osservato | `v4_final_markets.json` |
| `v4f.m.beh.skill.flow.old.ratio` | 3.6 | T3_flow skill rapporto con la mediana del null (old) | `v4_final_markets.json` |
| `v4f.m.beh.skill.flow.old.p95` | 0.0093 | T3_flow skill null p95 (old) | `v4_final_markets.json` |
| `v4f.m.beh.skill.flow.old.p` | 0.001 | T3_flow skill p (old) | `v4_final_markets.json` |
| `v4f.m.beh.skill.flow.new.obs` | 0.0223 | T3_flow skill osservato | `v4_final_markets.json` |
| `v4f.m.beh.skill.flow.new.ratio` | 3.2 | T3_flow skill rapporto con la mediana del null (new) | `v4_final_markets.json` |
| `v4f.m.beh.skill.flow.new.p95` | 0.0106 | T3_flow skill null p95 (new) | `v4_final_markets.json` |
| `v4f.m.beh.skill.flow.new.p` | 0.001 | T3_flow skill p (new) | `v4_final_markets.json` |
| `v4f.m.beh.rep.angle.old.obs` | 10.1 | T1_angle rep osservato | `v4_final_markets.json` |
| `v4f.m.beh.rep.angle.old.ratio` | 3.2 | T1_angle rep rapporto con la mediana del null (old) | `v4_final_markets.json` |
| `v4f.m.beh.rep.angle.old.p95` | 5.3 | T1_angle rep null p95 (old) | `v4_final_markets.json` |
| `v4f.m.beh.rep.angle.old.p` | 0.001 | T1_angle rep p (old) | `v4_final_markets.json` |
| `v4f.m.beh.rep.angle.new.obs` | 10.1 | T1_angle rep osservato | `v4_final_markets.json` |
| `v4f.m.beh.rep.angle.new.ratio` | 3.0 | T1_angle rep rapporto con la mediana del null (new) | `v4_final_markets.json` |
| `v4f.m.beh.rep.angle.new.p95` | 5.9 | T1_angle rep null p95 (new) | `v4_final_markets.json` |
| `v4f.m.beh.rep.angle.new.p` | 0.001 | T1_angle rep p (new) | `v4_final_markets.json` |
| `v4f.m.beh.rep.flow.old.obs` | 0.0183 | T3_flow rep osservato | `v4_final_markets.json` |
| `v4f.m.beh.rep.flow.old.ratio` | 3.3 | T3_flow rep rapporto con la mediana del null (old) | `v4_final_markets.json` |
| `v4f.m.beh.rep.flow.old.p95` | 0.0082 | T3_flow rep null p95 (old) | `v4_final_markets.json` |
| `v4f.m.beh.rep.flow.old.p` | 0.001 | T3_flow rep p (old) | `v4_final_markets.json` |
| `v4f.m.beh.rep.flow.new.obs` | 0.0183 | T3_flow rep osservato | `v4_final_markets.json` |
| `v4f.m.beh.rep.flow.new.ratio` | 3.3 | T3_flow rep rapporto con la mediana del null (new) | `v4_final_markets.json` |
| `v4f.m.beh.rep.flow.new.p95` | 0.0085 | T3_flow rep null p95 (new) | `v4_final_markets.json` |
| `v4f.m.beh.rep.flow.new.p` | 0.001 | T3_flow rep p (new) | `v4_final_markets.json` |
| `v4f.m.pmax.new` | 0.006 | p massimo con gli schemi nuovi | `v4_final_markets.json` |
| `v4f.m.ratio.min.new` | 2.2 | rapporto minimo con gli schemi nuovi | `v4_final_markets.json` |
| `v4f.m.ratio.max.new` | 7.3 | rapporto massimo con gli schemi nuovi | `v4_final_markets.json` |
| `v4f.m.nheld` | 8 | confronti che reggono (su 8) | `v4_final_markets.json` |
| `v4f.m.sametraders` | 100 | % mercati con gli stessi trader nelle due ripetizioni | `v4_final_markets.json` |
| `v4f.m.nperm` | 1,000 | permutazioni | `v4_final_markets.json` |
| `v4f.m.nmk` | 166 | mercati | `v4_final_markets.json` |
| `v4f.rh.map3.mean` | 0.66 | ARI medio mappa griglia 3x3 | `v4_final_robust_horse.json` |
| `v4f.rh.map3.share` | 95 | % repliche ARI >= 0,5, griglia 3x3 | `v4_final_robust_horse.json` |
| `v4f.rh.map5.mean` | 0.68 | ARI medio mappa griglia 5x5 | `v4_final_robust_horse.json` |
| `v4f.rh.map5.share` | 90 | % repliche ARI >= 0,5, griglia 5x5 | `v4_final_robust_horse.json` |
| `v4f.rh.map3.gtraw` | 95 | % repliche mappa 3x3 > traiettoria grezza | `v4_final_robust_horse.json` |
| `v4f.rh.map5.gtraw` | 95 | % repliche mappa 5x5 > traiettoria grezza | `v4_final_robust_horse.json` |
| `v4f.rh.c1.map` | 0.00 | controesempio: ARI medio mappa, gruppi finti | `v4_final_robust_horse.json` |
| `v4f.rh.c1.raw` | 0.01 | controesempio: ARI medio grezza | `v4_final_robust_horse.json` |
| `v4f.rc.d1.g3.map` | 0.673 | AUC depth1_vs_depth6 griglia 3x3 A_pca_map | `v4_final_robust_chess.json` |
| `v4f.rc.d1.g3.mob` | 0.678 | AUC depth1_vs_depth6 griglia 3x3 B_mobility | `v4_final_robust_chess.json` |
| `v4f.rc.d1.g3.mm` | 0.674 | AUC depth1_vs_depth6 griglia 3x3 C_mobility_material | `v4_final_robust_chess.json` |
| `v4f.rc.d1.g5.map` | 0.677 | AUC depth1_vs_depth6 griglia 5x5 A_pca_map | `v4_final_robust_chess.json` |
| `v4f.rc.d1.g5.mob` | 0.692 | AUC depth1_vs_depth6 griglia 5x5 B_mobility | `v4_final_robust_chess.json` |
| `v4f.rc.d1.g5.mm` | 0.729 | AUC depth1_vs_depth6 griglia 5x5 C_mobility_material | `v4_final_robust_chess.json` |
| `v4f.rc.d3.g3.map` | 0.605 | AUC depth3_vs_depth6 griglia 3x3 A_pca_map | `v4_final_robust_chess.json` |
| `v4f.rc.d3.g3.mob` | 0.596 | AUC depth3_vs_depth6 griglia 3x3 B_mobility | `v4_final_robust_chess.json` |
| `v4f.rc.d3.g3.mm` | 0.610 | AUC depth3_vs_depth6 griglia 3x3 C_mobility_material | `v4_final_robust_chess.json` |
| `v4f.rc.d3.g5.map` | 0.595 | AUC depth3_vs_depth6 griglia 5x5 A_pca_map | `v4_final_robust_chess.json` |
| `v4f.rc.d3.g5.mob` | 0.588 | AUC depth3_vs_depth6 griglia 5x5 B_mobility | `v4_final_robust_chess.json` |
| `v4f.rc.d3.g5.mm` | 0.637 | AUC depth3_vs_depth6 griglia 5x5 C_mobility_material | `v4_final_robust_chess.json` |
| `v4f.rc.c2.map` | 0.49 | controesempio depth6 vs depth6: AUC medio A_pca_map | `v4_final_robust_chess.json` |
| `v4f.rc.c2.mob` | 0.51 | controesempio depth6 vs depth6: AUC medio B_mobility | `v4_final_robust_chess.json` |
| `v4f.rc.c2.mm` | 0.49 | controesempio depth6 vs depth6: AUC medio C_mobility_material | `v4_final_robust_chess.json` |
| `v4f.rm.pmax` | 0.008 | p massimo con 5.000 permutazioni | `v4_final_robust_markets.json` |
| `v4f.rm.nperm` | 5,000 | permutazioni R3 | `v4_final_robust_markets.json` |
| `v4f.l.proj.raw` | 0.30 | stima grezza aggregata completo|proj~err | `risultati_ldt_grezzo_vs_cella.json` |
| `v4f.l.proj.raw.lo` | 0.25 | IC 95% basso | `risultati_ldt_grezzo_vs_cella.json` |
| `v4f.l.proj.raw.hi` | 0.34 | IC 95% alto | `risultati_ldt_grezzo_vs_cella.json` |
| `v4f.l.bid.raw` | -0.04 | stima grezza aggregata completo|dbid~over | `risultati_ldt_grezzo_vs_cella.json` |
| `v4f.l.bid.raw.lo` | -0.06 | IC 95% basso | `risultati_ldt_grezzo_vs_cella.json` |
| `v4f.l.bid.raw.hi` | -0.01 | IC 95% alto | `risultati_ldt_grezzo_vs_cella.json` |
