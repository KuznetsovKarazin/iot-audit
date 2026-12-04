# [PAOLA][RISK-05] X-IIoTID — confronto appaiato, soglie e sensibilità agli split

Scheda operativa: https://trello.com/c/POWWrXK3

**Proposta operativa del 22/11/2026.** Responsabile proposta: Paola Fares (@pfares76). Disponibilità e data del primo controllo: da concordare; nessuna scadenza per l'intera campagna ancora fissata. Base: iot-audit `bf93a92583ca01c76fe7314558f046b2d4e34b6e`. [RISK-04/X-IIoTID](https://trello.com/c/HFVMdbx3) resta accettata; questa è una nuova estensione sperimentale, indipendente dall'attesa dei dati CIC.

## Obiettivo

Verificare se la scelta per costo, rispetto alla scelta per Macro-F1, mantiene il vantaggio su diverse partizioni e quando l'incertezza viene stimata preservando gli stessi esempi e gruppi fra modelli. Valutare anche quanto aggiunga una soglia di allarme scelta su Validation. Non è richiesto ottenere un miglioramento: tutti gli esiti vanno conservati.

La bozza v0.2 mostra differenze interessanti, soprattutto includendo RF senza aggregati host, ma un solo split e simulazioni marginali non bastano per una conclusione stabile. Il codice allegato corregge il confronto mancante: produce direttamente **costo contro Macro-F1** per il pool originale di tre modelli e quello completo di sei.

## Perimetro fisso

- Dataset originale X-IIoTID, stesso target `class2`, stessi preprocessing, esclusioni, iperparametri e gruppi ricostruiti. SHA-256 `7b9290057ee42e784da3c0d84b781815502c9205c74175c96374e71a5ffd98a0`.
- Sei configurazioni: RF, XGB, LGBM, LR, RF NH, LR NH. Tutte le configurazioni usano le stesse righe e gruppi di ciascuno split.
- Primo run: split-seed 42, fit-seed 42. Poi split-seed 101, 202, 303, 404, 505, sempre fit-seed 42. Il primo è il controllo storico; gli altri cinque sono la sensibilità aggiuntiva. Non sono sei catture indipendenti.
- Confronto principale nel pool di sei; pool di tre come riferimento storico. Tutte le nove coordinate originali, senza scegliere solo quelle favorevoli. `eta=0` nella campagna principale; nessun nuovo vincolo ottimizzato sui risultati.
- Miscela degli attacchi q fissata dalla **Validation storica** (`metrics_rf.json`) e mantenuta identica fra i sei run. L'opzione `--q-reference` rende esplicita questa scelta e ne registra l'hash. I supporti effettivi di ciascun nuovo split restano quelli propri dello split e vengono registrati in `group_support.csv`.
- Soglie scelte usando soltanto Validation. Si considerano tutti i punteggi distinti di `1−P(Normal)`; gli esempi con lo stesso punteggio restano insieme. Una regola fissa resta candidata. Le costanti sempre-benigno/sempre-allarme sono raggiungibili dalle soglie e vanno interpretate esplicitamente.
- Nessun tuning aggiuntivo, nessuna nuova architettura, nessun cambio di gruppi o dataset durante questa campagna. I vecchi report non vengono sovrascritti.

## Passo 1 — registrazione e controllo, prima della campagna completa

1. Estrarre il pacchetto in una cartella distinta. Creare un branch nuovo, ad esempio `feat/risk05-paired-evaluation`, sul main concordato.
2. Versionare questo protocollo e i nuovi script prima dei nuovi risultati. Eseguire i test e registrare il commit. Si tratta comunque di un'estensione retrospettiva di dati già studiati, non di un test prospettico su una nuova cattura.
3. Usare, se disponibile, l'ambiente dell'esperimento precedente. Registrare `python --version` e `python -m pip freeze`. Non installare sopra quell'ambiente le versioni del file `requirements-analysis.txt`: quel file documenta l'ambiente dei test del pacchetto, non quello storico di training.
4. Avviare **solo il run di controllo** con i comandi del README. Il programma verifica SHA del dataset e, per split 42, i tre hash di partizione. Se differiscono, riportare l'errore e le versioni; non cambiare gli hash per far passare il controllo.
5. Consegnare il primo output leggero: log, metadata, CSV, supporti per classe/gruppo e tempi osservati. Le matrici di nuovi fit possono differire dalle storiche; il campo `historical_matrices_match` (significativo solo per split 42) lo segnala. Nei nuovi split una mancata corrispondenza con le matrici storiche non costituisce un errore. Una differenza non va eliminata modificando i risultati.

Controllare soprattutto gli abbinamenti delle righe, la presenza di tutte le classi, il numero di gruppi che contengono crypto-ransomware e la quota di draw non validi. Una quota elevata non si risolve sostituendo di nascosto il bootstrap per gruppi con quello per righe o rigenerando draw fino a ottenere quelli desiderati. Segnalare il problema; i quantili restano condizionati ai draw validi e non diventano automaticamente intervalli affidabili per la popolazione.

## Passo 2 — cinque nuovi split

Dopo aver verificato l'integrità tecnica del controllo, eseguire tutti i cinque split previsti, con gli stessi criteri e senza selezionare quelli favorevoli. Se il primo controllo evidenzia un problema di definizione dei gruppi o molti draw non validi, chiarirlo prima di investire nel resto della campagna. Non si decide se proseguire in base al segno del vantaggio di costo.

Le circa 17 min/run citate nel riesame sono un riferimento storico, non una stima garantita: esportazione delle probabilità, I/O e bootstrap aggiungono lavoro. Il primo run serve anche a stimare tempi e spazio reali. La consegna va concordata dopo quel riscontro.

## File da conservare

Per ogni modello/parte: `row_id`, `group_id`, `y_true`, `y_pred`, probabilità con ordine delle classi esplicito, matrici intere e metadata. Le probabilità consentono di ripetere l'analisi senza rifare il training. Non servono nuovi fit per correggere un successivo script di analisi.

Output attesi per ciascun run:

| File | Contenuto |
|---|---|
| `fixed_cost_vs_f1.csv` | Confronto principale: scelta per costo vs scelta per Macro-F1, separato per pool; differenza assoluta e relativa, intervalli appaiati condizionali. |
| `threshold_comparisons.csv` | Migliore regola comprendente soglie vs migliore regola fissa per costo e vs Macro-F1. |
| `pairwise_reversals.csv` | Scelta nominale Validation contro ogni concorrente fisso; margine Validation, differenza Test, indicatore di inversione puntuale. |
| `paired_group_radius.csv` | Raggio e sensibilità con gruppi per ciascun pool; numero/quota di draw non validi. |
| `group_support.csv` | Righe e gruppi per classe; assenza delle classi nei draw Test. |
| `decision_plan.json` | Scelte e soglie fissate su Validation; q effettivamente usato. |
| `paired_draws.npz` | Draw condivisi per tutte le regole e le coordinate; permette ulteriori controlli senza training. |
| `scope.json` | Seed, hash, software, metodo, assunzioni e quota di draw non validi. |

Il riepilogo mantiene separato split 42 dai cinque nuovi. Riporta tutti i run, modelli scelti, valori min/mediana/max e conteggi di inversioni osservate. Non sommare le righe ripetute come nuove osservazioni; non costruire un intervallo binomiale sulla frequenza delle inversioni tra split sovrapposti. Intervalli per singola coordinata non sono bande simultanee su tutta la curva.

## Consegna e revisione

Una Draft PR nuova con protocollo, codice, test, CSV/JSON e una breve nota: confronto principale, beneficio eventuale delle soglie, sensibilità del raggio, inversioni puntuali e qualità del bootstrap. I file grandi restano nel deposito concordato con manifest e hash; nel repository bastano risultati leggeri e collegamenti verificabili. Non inserire dati grandi o modelli in Git per errore.

Non attendere Nunzio per X-IIoTID. Non occorre ripetere la richiesta di email, ORCID o affiliazione: sono già ricevuti. La pubblicazione del manoscritto, il release e il DOI seguiranno la revisione dei risultati.
