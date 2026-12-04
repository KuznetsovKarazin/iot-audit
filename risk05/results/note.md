# RISK-05 — confronto appaiato su sei partizioni X-IIoTID

Nota breve sulla campagna RISK-05: split storico 42 e cinque nuovi split (101, 202, 303, 404, 505),
sempre fit seed 42, sei configurazioni (RF, XGB, LGBM, LR, RF NH, LR NH), q fissato dalla Validation
storica, `eta = 0`, 2000 ricampionamenti per gruppi con seed 20261122. Protocollo e script sono nel
commit `db7139a`, prima di ogni risultato. Lo split 42 è il controllo storico e resta separato; i sei
run sono partizioni sovrapposte dello stesso file, non catture indipendenti. Tutti i valori sono
descrittivi: nessun conteggio fra split viene trattato come frequenza con un intervallo.

## Qualità dei run e del bootstrap

In tutti i sei run righe, gruppi ed etichette coincidono fra i sei modelli, sono presenti tutte le
dieci classi in Validation e Test, Validation e Test non condividono gruppi e crypto-ransomware ha 92
righe in 92 gruppi per parte. Nessun draw non valido (0 su 2000) né per il Test né per i raggi su
Validation. Sullo split 42 gli hash della partizione e tutte le 12 matrici coincidono con quelle
storiche; negli altri split le partizioni sono diverse e il confronto con le matrici storiche non si
applica.

## Confronto principale: scelta per costo contro scelta per Macro-F1, sul Test

| Split | Macro-F1, pool 6 | Pool 6: meglio / pari / peggio | Intervallo < 0 | Macro-F1, pool 3 | Pool 3: meglio / pari / peggio | Intervallo < 0 |
|---|---|---|---|---|---|---|
| 42 | RF NH | 9 / 0 / 0 | 8 | XGB | 3 / 3 / 3 | 0 |
| 101 | XGB | 3 / 6 / 0 | 0 | XGB | 3 / 6 / 0 | 0 |
| 202 | XGB | 0 / 6 / 3 | 0 | XGB | 1 / 6 / 2 | 0 |
| 303 | XGB | 3 / 3 / 3 | 0 | XGB | 3 / 3 / 3 | 0 |
| 404 | RF NH | 8 / 1 / 0 | 8 | LGBM | 3 / 3 / 3 | 0 |
| 505 | RF NH | 8 / 0 / 1 | 8 | LGBM | 6 / 3 / 0 | 0 |

Conteggi sulle nove coordinate originali; «intervallo < 0» indica l'intervallo appaiato per gruppi
interamente a favore della scelta per costo. Nessun intervallo, in nessuno split e in nessun pool, è
interamente a favore della scelta per Macro-F1.

Il vantaggio netto del pool a sei osservato nel pilot non è stabile fra le partizioni. Dipende da
quale modello sceglie il Macro-F1: quando sceglie RF NH (split 42, 404, 505) la scelta per costo
costa meno in 8–9 coordinate su 9, con otto intervalli interamente favorevoli; quando sceglie XGB
(101, 202, 303) le due scelte coincidono spesso e le differenze restanti hanno segno misto, con
intervalli che includono sempre lo zero. Nel pool storico a tre nessun intervallo esclude lo zero in
nessuno split.

## Soglie scelte su Validation

Nel pool a sei la migliore regola con soglia costa meno della migliore regola fissa per costo in
tutte le nove coordinate di tutti i sei split. L'intervallo è interamente favorevole in 6 (split 42),
7 (101, 303, 404), 8 (202) e 9 (505) coordinate su 9, e mai interamente sfavorevole. Le soglie
scelte usano XGB o LGBM (anche RF nello split 404); nessuna coincide con le regole costanti
sempre-benigno o sempre-allarme. Gli intervalli sono condizionati alla soglia fissata su Validation:
il bootstrap non la riseleziona.

## Sensibilità del raggio

A r = 100/9 il raggio della scelta nominale nel pool a tre resta alto (da 0,80 a 0,95), ma
l'intervallo per gruppi scende fino a 0 negli split 202, 303 e 404. Nel pool a sei il raggio è più
piccolo in ogni split (da 0,05 a 0,34) e la scelta nominale a r = 100/9 diventa RF NH negli split
202, 303 e 404. Il raggio resta quindi una proprietà del pool e della partizione, non solo della
scelta.

## Inversioni puntuali

Inversioni osservate fra la scelta nominale Validation e un concorrente fisso sul Test, pool a sei /
pool a tre: 3 / 3 (split 42), 5 / 5 (101), 7 / 5 (202), 4 / 3 (303), 13 / 12 (404), 1 / 0 (505).
Sono conteggi per split; non vengono sommati né trattati come frequenza.

## Ambiente e tempi

Ambiente storico, senza installazioni: scikit-learn 1.9.1, XGBoost 3.4.1, LightGBM 4.7.0. Fra il
pilot e i cinque split un aggiornamento di sistema ha portato Python da 3.14.7 a 3.14.10 con gli
stessi pacchetti; un nuovo fit di RF sullo split 42 con Python 3.14.10 riproduce ancora esattamente
le matrici storiche (`remaining_phase/env_check_split42_rf/`). Tempi: 21,4 minuti per il pilot e
10,5–11,1 minuti per ciascuno dei cinque split, quasi tutti di training; l'analisi richiede circa
12 secondi per run. Le predizioni (87 MB per run) restano fuori da Git, identificate dagli hash in
`run/predictions_sha256.txt` e in `analysis/scope.json`.

## File

Per ogni run `splitN_fit42/`: `analysis/` (output del protocollo), `run/` (metadata, matrici e hash
delle predizioni), `logs/`. Riepilogo descrittivo in `summary/`, prodotto da
`next_experiment/summarize_runs.py`.
