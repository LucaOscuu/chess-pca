# Pre-registrazione — P5, cavallo di Selten: la mappa distingue le regole di apprendimento senza etichette? (22/11/2026, prima del lancio)

**Piano:** `paper/v4/PIANO_V4.md`, P5. Punto 5 della mail del prof. Ghiaie (22/11/2026).

**Domanda.** Su traiettorie simulate nuove, le misure di occupazione e flusso sulla mappa separano impulse response (IR) e reinforcement learning (RL) senza sapere quale regola le ha generate? E fanno meglio delle sole frequenze di scelta finali?

**Simulazione.** Stessa dinamica e stesso albero di `data/outputs/editori/horse.py` (60 gruppi da 9, strangers, 250 periodi, 100 giocate automatiche per periodo). Unica modifica tecnica: la funzione `play` è vettorizzata (stesse regole, stessi payoff, ordine diverso delle estrazioni casuali). Semi nuovi: 20261122 + k (k = 0, ..., 79), **non** 7.
- 40 corse per regola. Parametri estratti a caso per corsa (uniformi): IR passo ∈ [0,01; 0,06]; RL dimenticanza ∈ [0,90; 0,99]; rumore ∈ [0,01; 0,04] per entrambe.
- Controllo di coerenza (bloccante): con i parametri di `horse.py` (passo 0,03, dimenticanza 0,95, rumore 0,02) la versione vettorizzata deve dare una quota vicino all'equilibrio perfetto nei periodi 150-249 entro ±0,05 da `risultati_cavallo.json` (IR 0,9646; RL 0,2068). Non può coincidere esattamente perché cambia l'ordine delle estrazioni.

**Traiettoria di una corsa.** Stato medio per periodo (media su gruppi e incontri) di (p1, p2, p3, u1, u2, u3), periodi 0-249.

**Mappa senza etichette.** PCA comune sulle posizioni di tutte le corse (feature standardizzate insieme). Griglia 4×4 sui quartili di PC1 e PC2 (posizioni di tutte le corse). Per corsa: quota di periodi in ciascuna delle 16 celle + velocità media (ΔPC1, ΔPC2) per cella (0 se la cella non è visitata) = 48 feature, standardizzate fra corse.

**Separazione.** k-means, k = 2, 20 inizializzazioni, `random_state` = 0. Accordo con le regole vere: Adjusted Rand Index (ARI). Null: 1.000 permutazioni delle etichette vere; p = (b+1)/(m+1).

**Misura semplice di confronto.** Stesso k-means sulle frequenze medie di scelta (p1, p2, p3) dei periodi 150-249, standardizzate. Differenza ARI(mappa) − ARI(semplice) con IC 95% bootstrap (1.000 ricampionamenti delle corse con reinserimento; k-means rifatto su ogni ricampionamento).

**Fuori campione.** Metà delle corse (20 + 20, scelte a caso con seme 20261122) stima PCA, griglia, standardizzazione e centroidi; l'altra metà viene assegnata al centroide più vicino. ARI sul test.

**Criteri.**
1. La mappa SEPARA le regole se ARI ≥ 0,5 e p ≤ 0,05 sull'insieme, e ARI ≥ 0,5 fuori campione.
2. La mappa AGGIUNGE rispetto alla misura semplice se l'IC 95% della differenza di ARI è tutto sopra 0.
Se 2 fallisce si scrive che sul cavallo le scelte finali bastano per distinguere le regole.

**Limiti già noti.** Dati simulati; parametri scelti, non stimati; nessuna affermazione su come imparano i giocatori umani. Due sole regole.
