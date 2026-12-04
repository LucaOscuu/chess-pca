# Stato della revisione (aggiornato al 04/12/2026)

Documento principale su Overleaf: `Paper/Version_6.tex` (41 pagine, compila senza errori).

## Richieste del prof (mail del 01/12) e dove sono state gestite

| Punto | Stato | Dove / come |
|---|---|---|
| 2.4 selezione della regione | fatto | 4 code candidate, scarto assoluto più grande sulla metà di training, segno registrato; se il segno è negativo la regione è il complemento (come `eab_profilo.py`) |
| 2.5 distanza tra flussi | fatto | media pesata delle distanze euclidee al quadrato, peso min(n_a, n_b), celle con meno di 30 stati escluse; griglia 6×6 umani, 4×4 motori e mercati |
| 2.6 invarianza temporale (A1) | fatto | testo sfumato: alcune variabili dipendono da stati precedenti |
| 3.2.1 random mover | fatto | mosse legali uniformi; circa 60% delle partite troncate a 300 ply |
| 3.2.4 partite umane decisive | fatto | rapporto 1.4, p = 0.026; finestra 10–40: p = 0.058 |
| 3.3.2 Figura 8, Panel C | fatto | valori critici da permutazioni strutturate, didascalia aggiornata (`fig5_markets_oar.pdf`) |
| 3.3.5 risultati condizionati | fatto | aggiunte le stime pooled (0.30 [0.25, 0.34]; −0.04 [−0.06, −0.01]); didascalia Fig. 9 corretta |
| Appendice A, pareggi | fatto | pareggi contati come non positivi |
| Online Appendix nell'Appendice | fatto | sezioni app:chess … app:markets; riferimenti incrociati controllati |
| Figura 7 | fatto | ridisegnata, entra nei margini |
| EAB → OAR | fatto | "outcome-associated region" in testo e figure (`fig6_markets_oar.pdf`) |
| Numeri vs analisi originali | fatto | tutti i `\val{}` controllati; vedi nota sotto |
| Cover letter | controllata | titolo coerente, nessuna modifica |

## Controlli aggiunti il 04/12 (criteri scritti prima: `data/outputs/v4/PREREG_V4_CONTROLLI_FINALI.md`)

- Cavallo, griglie 3×3 e 5×5: ARI medio 0.66 e 0.68; ≥ 0.5 nel 95% e 90% delle repliche; mappa > traiettorie grezze nel 95%. Controllo negativo (gruppi arbitrari): 0.00 mappa, 0.01 grezze.
- Scacchi per profondità, griglie 3×3 e 5×5: stesso ordinamento della griglia 4×4. Controllo negativo depth 6 vs depth 6: AUC 0.49 / 0.51 / 0.49.
- Mercati, 5,000 permutazioni strutturate: p massimo 0.008.

## Punti aperti da segnalare al prof

1. Alcuni numeri dell'appendice scacchi (6.1/7.4, 8.1/7.1, 14 cp, 32%/90% di 2,000 piani, 10.5 vs 7.0, 768) sono scritti a mano: coincidono con la vecchia Online Appendix ma lo script che li produce non è nel repository.
2. Nei mercati "esperienza" mescola apprendimento, cambio dei co-trader e tempo.
3. Lo strumento completo dei mercati include variabili vicine all'esito (ricchezza, cassa).
4. I p-value Monte Carlo hanno un minimo (0.001 con 1,000 permutazioni).
