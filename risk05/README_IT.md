# RISK-05 — pacchetto di avvio, 22 novembre 2026

Scheda operativa: https://trello.com/c/POWWrXK3

Leggere `TASK_RISK05_IT.md`. Questo pacchetto corregge gli strumenti allegati alla bozza v0.2, senza modificare il manoscritto o i risultati storici. Il codice nuovo si trova in `next_experiment/`; la base immutata è in `reproducibility/`.

## Ambiente

Preferire l'ambiente storico già disponibile; registrare versioni e hardware. Servono NumPy, pandas, SciPy, scikit-learn, XGBoost, LightGBM e pytest. `requirements-analysis.txt` identifica l'ambiente in cui sono stati verificati i test senza training; non imporlo sopra un ambiente storico funzionante. Il controllo dei tre hash impedisce di presentare una partizione diversa come quella storica.

Dal livello di questo README:

```bash
python -m pytest -q next_experiment/tests
python -m pip freeze > environment_run.txt
```

## Prima il controllo storico

Sostituire soltanto il percorso del CSV. Funziona anche da PowerShell con `python` disponibile:

```bash
python next_experiment/run_campaign.py --csv "D:/dati/X-IIoTID dataset.csv" --out campaign_risk05 --phase pilot --reps 2000
```

Questo comando esegue un nuovo fit per ognuna delle sei configurazioni, salva predizioni/probabilità/matrici e poi effettua l'analisi appaiata. Il seed dei modelli e dello split è 42. Verificare gli output e il log prima della seconda fase. Una stima di durata proviene dai tempi di questo run, non da una promessa a priori.

## Poi i cinque nuovi split

```bash
python next_experiment/run_campaign.py --csv "D:/dati/X-IIoTID dataset.csv" --out campaign_risk05 --phase remaining --reps 2000
python next_experiment/summarize_runs.py --analysis-root campaign_risk05/analyses --out campaign_risk05/summary
```

I seed di split sono 101, 202, 303, 404, 505; fit-seed sempre 42. L'esecuzione è sequenziale; log e tempi di ogni fase sono in `campaign_risk05/logs`. Nessun file esistente viene sovrascritto. `--plan-only` mostra i comandi senza leggere il CSV o eseguire training.

## Se occorre ripetere soltanto l'analisi

Conservare i run esistenti; usare una nuova cartella di output. Esempio:

```bash
python next_experiment/paired_analysis.py --input campaign_risk05/runs/split42_fit42 --out reanalysis_risk05/split42_fit42 --reps 2000 --q-reference reproducibility/reports_xiiot/metrics_rf.json
```

Per un solo nuovo run, ad esempio dopo un arresto, senza ricominciare quelli riusciti:

```bash
python next_experiment/export_predictions.py --csv "D:/dati/X-IIoTID dataset.csv" --out campaign_risk05/runs/split202_fit42 --split-seed 202 --fit-seed 42
python next_experiment/paired_analysis.py --input campaign_risk05/runs/split202_fit42 --out campaign_risk05/analyses/split202_fit42 --reps 2000 --q-reference reproducibility/reports_xiiot/metrics_rf.json
```

Se un output è parziale, preservarlo e documentarlo prima di usare una nuova cartella. Non cancellare un run perché il risultato è sfavorevole. Il riepilogo rifiuta doppie analisi dello stesso split/fit e non aggrega versioni incompatibili.

## Modifica importante rispetto alla v0.2

`fixed_cost_vs_f1.csv` contiene ora il confronto principale che mancava. Il bootstrap condivide gli stessi gruppi fra tutti i modelli, le regole e le coordinate. Il file delle soglie è ora `threshold_comparisons.csv` e contiene due comparatori espliciti; non confonderlo con il file principale.

Nella campagna RISK-05 `--q-reference` fissa la miscela della Validation storica per confrontare lo stesso obiettivo sui nuovi split. Senza questa opzione il programma conserva la modalità generica q dalla Validation del singolo run; queste due modalità devono essere analizzate separatamente.

Sono ancora intervalli condizionati alle predizioni e alle scelte Validation: il bootstrap non rifà il training né seleziona di nuovo la soglia. Le nuove partizioni valutano separatamente la sensibilità al partizionamento. I gruppi sono proxy, non catture indipendenti; la quota di draw senza classi e i gruppi per classe devono accompagnare i risultati.

Nessun esperimento X-IIoTID nuovo è stato eseguito nella preparazione di questo pacchetto. Le verifiche automatiche usano matrici storiche e fixture sintetiche. Gli output sintetici non sono risultati dell'articolo.

Convenzione JSON: in `analysis/scope.json` e `run/metadata.json` il parametro XGBoost `missing` è salvato come `NaN`, estensione non standard che i lettori JSON stretti possono rifiutare. Gli script scrivono e leggono questi file con il modulo `json` della libreria standard di Python (`json.dumps`/`json.loads` con le impostazioni predefinite), che accetta `NaN`.
