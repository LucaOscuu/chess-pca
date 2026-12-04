# Pre-registrazione — controlli finali per la Version_4 (mail del prof. Ghiaie, 28/11/2026)

Scritta il 28/11/2026 prima di calcolare qualunque numero nuovo. I criteri non si cambiano dopo. Ogni deviazione va in fondo, datata, e nel testo si dichiara come post hoc.
Script: `src/chess_pca/v4/final_horse.py`, `final_markets.py`, `final_chess.py`. Risultati: `data/outputs/v4/v4_final_*.json`.

## Punto 1 — Cavallo di Selten: impulse response contro reinforcement learning

**Domanda.** La separazione delle due regole con la mappa (ARI 0,63 fuori campione in P5) è stabile? Come si confronta con le scelte finali e con le traiettorie grezze delle scelte, se tutto (standardizzazione, PCA, griglia, k-means) è stimato solo sulle corse di training?

**Controllo di costruzione.** Si riproducono con le traiettorie salvate di P5 (`v4_P5_trajs.npy`) i numeri fuori campione già nel paper (mappa 0,63; scelte finali 0,29; scelte in 10 blocchi 0,81) e si verifica nel codice che le corse di test non entrano in nessuna stima.

**Simulazione.** Dinamica di P5 vettorizzata su gruppi e incontri (`horse_fast.py`; stesse regole e payoff, ordine delle estrazioni diverso). Controllo di coerenza bloccante: con i parametri di `horse.py` la quota vicino all'equilibrio perfetto nei periodi 150-249 deve stare entro ±0,05 dai valori di riferimento (IR 0,9646; RL 0,2068).
- R = 20 repliche. Replica r: seme base 20261128 + 1000·r; parametri estratti a caso per corsa come in P5 (IR passo ∈ [0,01; 0,06]; RL dimenticanza ∈ [0,90; 0,99]; rumore ∈ [0,01; 0,04]).
- Ogni replica: 80 corse di training (40 IR + 40 RL) e **80 corse di test nuove** (40 + 40, semi diversi), simulate a parte e mai usate in nessuna stima.

**Metodi (tutti stimati solo sulle corse di training, poi applicati alle corse di test).**
- M1 mappa: PCA a due dimensioni sulle 6 variabili di stato (p1, p2, p3, u1, u2, u3) standardizzate; griglia 4×4 sui quartili; per corsa occupazione delle 16 celle e velocità media per cella (48 feature). Come P5.
- M2 scelte finali: frequenze medie (p1, p2, p3) nei periodi 150-249.
- M3 traiettoria grezza delle scelte: (p1, p2, p3) mediate in 10 blocchi da 25 periodi (30 feature). Come il controllo post hoc di P5.
- M4 traiettoria grezza dello stato: le 6 variabili in 10 blocchi (60 feature).
- M5 traiettoria sulla mappa: (PC1, PC2) della stessa PCA di M1 mediate in 10 blocchi (20 feature). Serve a separare due cose: l'effetto della compressione (PCA) e l'effetto del riassunto in celle.
- Per tutti: feature standardizzate con media e deviazione del training; k-means con k = 2, 20 inizializzazioni, random_state 0, stimato sul training; corse di test assegnate al centroide più vicino. Metrica: Adjusted Rand Index (ARI) sul test. Si riporta anche l'ARI sul training.

**Sintesi.** Per ogni metodo: media, deviazione standard, minimo, massimo dell'ARI di test sulle 20 repliche; quota di repliche con ARI ≥ 0,5. Differenze appaiate per replica M1 − M2, M1 − M3, M5 − M3, M5 − M1: media, deviazione standard, IC 95% (t di Student su 20 repliche), quota di repliche con differenza > 0.

**Criteri.**
1. La mappa SEPARA le regole in modo stabile se l'ARI medio di test di M1 è ≥ 0,5 e l'ARI di test è ≥ 0,5 in almeno l'80% delle repliche.
2. La mappa AGGIUNGE rispetto alle scelte finali se l'IC 95% di M1 − M2 è tutto sopra 0.
3. Mappa contro traiettoria grezza: nessun criterio di vittoria, è descrittivo.

**Attesa scritta prima.** Nel cavallo lo stato ha solo tre coordinate di scelta: la traiettoria grezza è già una mappa a bassa dimensione, quindi può pareggiare o battere la mappa a celle. Se M5 ≈ M3, la differenza con M1 viene dal riassunto in celle, non dalla compressione.

## Punto 2 — Mercati: test che rispettano la struttura per mercato e per trader

**Risultati da ripetere.** T1 (angolo fra le mappe) e T3 (distanza fra i campi di flusso) per i due contrasti, abilità alta contro bassa e ripetizione 1 contro 2, con i due set di feature (completo, solo comportamento). Statistiche osservate identiche all'originale (`analisi_mercati_save.py`); cambia solo lo schema di permutazione.

**Controllo bloccante.** Prima si riproducono le statistiche osservate di `risultati_mercati.json` (angolo e distanza osservati) con il pannello ricostruito dal kit OSF.

**Schemi nuovi.**
- Abilità: l'etichetta (sopra/sotto la mediana di abilità del mercato) si permuta **fra trader dentro lo stesso mercato**; le due ripetizioni di un trader ricevono sempre la stessa etichetta. Se in un mercato i trader vedono il mercato in entrambe le ripetizioni, il blocco resta il mercato.
- Ripetizione: lo scambio rep1/rep2 si fa **per mercato**: in ogni mercato o tutti i trader scambiano le due ripetizioni o nessuno (permutazione appaiata con un solo segno per mercato). Questo tiene insieme le due ripetizioni del trader e i trader che condividono un mercato. Se un mercato non contiene entrambe le ripetizioni, lo scambio si fa al livello più piccolo che le contiene e lo si scrive.
- 1.000 permutazioni per T1 e T3. p = (b + 1)/(m + 1).
- Si riporta accanto il risultato con lo schema originale (stesso numero di permutazioni, seme nuovo), per confronto.

**Criterio.** Un risultato REGGE se p ≤ 0,05 con lo schema nuovo. Se un risultato non regge, si scrive.

## Punto 3 — Scacchi: confronto diretto fra mappa, mobilità e mobilità + materiale sulle stesse partite

**Domanda.** Sulle stesse partite tenute fuori, quanto bene il flusso sulla mappa PCA, il flusso della sola mobilità e il flusso del piano mobilità + materiale distinguono motori di profondità diversa, con la stessa procedura per tutti e tre?

**Dati.** Corpora Stockfish profondità 1, 3 e 6 (stesse regole di generazione). Contrasto primario: profondità 1 contro 6. Secondario: 3 contro 6. Unità: la partita (le due prospettive della stessa partita stanno sempre dalla stessa parte).

**Divisione.** Metà delle partite di ciascun corpus al training, metà al test (seme 20261128). Divisione principale + 20 divisioni ripetute (semi 20261128 + k) per la stabilità.

**Rappresentazioni (stimate solo sulle posizioni delle partite di training dei due corpora insieme, senza etichette).**
- A. Mappa PCA: 18 coordinate standardizzate (quelle con varianza > 0), PCA a due dimensioni; griglia 4×4 sui quartili di PC1 e PC2.
- B. Mobilità: mobilità standardizzata; 16 celle sui sedicesimi.
- C. Mobilità + materiale: le due coordinate standardizzate; griglia 4×4 sui quartili di ciascuna.

**Feature per traiettoria (identiche per A, B, C).** Occupazione delle 16 celle + velocità media (differenza fra posizioni consecutive della stessa traiettoria) per cella e per dimensione; 0 se la cella non è visitata. Traiettorie con almeno 5 posizioni.

**Classificatore (identico per A, B, C).** Regressione logistica con penalità L2 (C = 1, lbfgs), feature standardizzate sul training, stimata sulle traiettorie di training. Probabilità della traiettoria; probabilità della partita = media delle due prospettive. Metrica: AUC sulle partite di test.

**Riferimenti comuni.**
- Placebo con la stessa procedura: etichette di profondità permutate fra partite di training (200 permutazioni sulla divisione principale), AUC sul test con etichette vere. Uguale per A, B, C: una sola distribuzione di riferimento.
- Piani casuali: 50 piani ortonormali casuali nello spazio delle coordinate standardizzate, stessa griglia e stessa procedura (divisione principale). Si riporta la quota di piani casuali con AUC inferiore alla mappa.

**Sintesi.** AUC di test di A, B, C sulla divisione principale con IC 95% bootstrap (2.000 ricampionamenti delle partite di test, stratificati per corpus); differenze A − B e A − C con IC bootstrap appaiato. Sulle 20 divisioni: media e deviazione standard dell'AUC e quota di divisioni con A > B e A > C.

**Criterio.** La mappa AGGIUNGE rispetto a un confronto (B o C) se l'IC 95% bootstrap della differenza sulla divisione principale è tutto sopra 0 e la differenza è positiva in almeno l'80% delle 20 divisioni. Se la differenza ha IC tutto sotto 0, il confronto fa meglio della mappa; altrimenti sono indistinguibili. Si scrive in ogni caso.

**Limite da scrivere.** La classificazione delle profondità è una misura di quanto la rappresentazione conserva la differenza fra livelli di calcolo; non è un obiettivo del metodo.

## Deviazioni
(solo aggiunte datate)

- **28/11/2026, prima di lanciare `final_chess.py` completo — D1, Punto 3 (post hoc, dichiarata).** In una prova sulla divisione principale (profondità 1 contro 6) la mappa ha AUC più basso di mobilità e di mobilità + materiale. La domanda del prof è anche se la PCA aggiunge informazione oltre queste misure. Si aggiunge quindi un test di informazione incrementale con la stessa procedura: feature della mappa **insieme** a quelle di B (A+B) e di C (A+C), contro B e C da soli. Stesso bootstrap appaiato e stesse 20 divisioni. Lettura: la mappa aggiunge informazione se l'IC 95% di AUC(A+C) − AUC(C) è tutto sopra 0 e la differenza è positiva in almeno l'80% delle divisioni (stesso per A+B contro B). Il confronto diretto A contro B e C resta il risultato pre-registrato e si riporta per primo.

- **28/11/2026, dopo la verifica indipendente — D2 (dichiarata).** (i) Cavallo: `horse_fast.py` registrava le probabilità di scelta prima dell'aggiornamento del periodo, `p5_horse.py` dopo. Corretto per allinearsi a P5 e rilanciate le 20 repliche; il risultato della prima versione resta in `v4_final_horse_v1_prima_correzione.json`. Aggiunto il test di Wilcoxon sulle differenze appaiate (i pareggi sono esclusi dal test e contano come "non positivi" nelle quote). (ii) Scacchi, post hoc: la regola di decisione di D1 viene calcolata nel codice; D1 ha un riferimento con piani casuali (piano casuale + mobilità + materiale, 50 piani); la sola lunghezza della partita viene usata come riferimento, e si misura quanto ciascuna rappresentazione aggiunge alla lunghezza (stesso bootstrap appaiato, 20 divisioni). Script `final_chess_extra.py`. (iii) Il placebo comune usa le stesse permutazioni per i tre metodi; nel testo si riporta il 95° percentile più alto dei tre.

## Aggiunta del 04/12/2026 — robustezza e controesempi (scritta prima di calcolare)

Scopo: mostrare che i risultati dei tre punti non dipendono da scelte arbitrarie (robustezza) e che i test non trovano differenze dove non ce ne sono (controesempi). Script: `final_robust.py`. Risultati: `v4_final_robust.json`. Nessun numero esistente viene sostituito: si aggiungono righe in appendice.

**R1 Cavallo — griglia.** Stesse 20 repliche (stessi semi, quindi stesse corse) e stessa procedura di M1, con griglia 3×3 e 5×5 al posto di 4×4. Lettura: robusto se l'ARI medio di test della mappa resta sopra quello della traiettoria grezza delle scelte con entrambe le griglie.
**C1 Cavallo — controesempio.** Nelle stesse repliche, solo corse impulse response divise a caso in due gruppi finti (20 + 20 nel training, 20 + 20 nel test): l'ARI di test medio deve essere vicino a 0 (|media| < 0,05) per mappa e traiettoria grezza.

**R2 Scacchi — griglia.** Confronto diretto (A mappa, B mobilità, C mobilità + materiale) sulla divisione principale e su 10 divisioni ripetute con griglia 3×3 (mobilità: 9 celle) e 5×5 (mobilità: 25 celle). Lettura: si riporta se l'ordine fra A, B e C cambia.
**C2 Scacchi — controesempio.** Partite del solo corpus profondità 6 divise a caso in due metà con etichette finte (10 divisioni): l'AUC di test di A, B, C deve essere vicino a 0,5 (|media − 0,5| < 0,03).

**R3 Mercati — più permutazioni.** Gli 8 confronti con gli schemi strutturati e 5.000 permutazioni invece di 1.000. Lettura: regge se p ≤ 0,05 per tutti.
**C3 Mercati — controesempio (calibrazione).** 200 attributi finti assegnati a caso: (a) a livello di trader dentro il mercato, metà e metà, uguale nelle due ripetizioni (come l'abilità); (b) un'etichetta di "ripetizione" finta che scambia le due ripetizioni a caso mercato per mercato (come l'esperienza). Per ciascuno, test strutturato con 200 permutazioni, set di feature completo, angolo e flusso. Lettura: il test è calibrato se la quota di p ≤ 0,05 sta fra 0,02 e 0,09 (intervallo binomiale al 95% attorno a 0,05 con 200 prove).
