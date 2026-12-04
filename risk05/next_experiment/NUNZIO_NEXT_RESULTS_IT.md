# CICIoT2023 — precisazioni per l'inventario e l'eventuale esportazione

La partecipazione resta da confermare nella scheda CIC-RISK-01: https://trello.com/c/zERrRUGt . Il lavoro sulla tesi rimane distinto. La campagna RISK-05 di Paola non dipende da questa consegna.

Dall'audit precedente riportato dal relatore, i cinque seed di Nunzio modificano l'addestramento, non la partizione; i cinque checkpoint XGB risultano identici byte per byte. Confermare questi fatti tramite manifest/hash dell'archivio completo su Drive. Non interpretare i seed come cinque split o cinque catture indipendenti. Per XGB un'unica inferenza può essere riutilizzata solo dopo aver verificato anche identità degli input, preprocessing e ordine delle classi; conservare le cinque identità storiche e documentare la deduplicazione del calcolo.

Occorrono 30 matrici RF/XGB/LGBM × seed 101/202/303/404/505 × Validation/Test, con 34 classi esplicite. KAN è facoltativo. Le matrici Test complete già esistenti possono essere riutilizzate. Se mancano le matrici Validation, ricavarle esclusivamente caricando i checkpoint originali e gli input originali: niente nuovo training e niente refit del preprocessing su Validation/Test. Il runner completo riaddestra e non va usato per questa esportazione.

Per un'analisi appaiata servono anche le predizioni e probabilità per riga su **entrambe** le parti. Una matrice Test esistente non consente di ricostruirle: in quel caso occorre inferenza aggiuntiva su Test, sempre dai checkpoint salvati, pur mantenendo la vecchia matrice come controllo. Esportare row_id, gruppo autentico/documentato, y_true, y_pred, proba, ordine delle 46 feature e label_map. Non inventare gruppi indipendenti da un semplice indice di riga.

Il pacchetto ridotto esaminato in passato non contiene necessariamente tutti i modelli; alcuni file pesanti erano stati rimossi dal relatore. Cercare prima l'archivio originale su Drive, inclusi RF, scaler/preprocessing, validation_clean.csv e input Test. Se manca un checkpoint, fermarsi su quel modello e segnalare il file mancante, senza riaddestrare per colmare il vuoto.

Manifest: hash dei checkpoint/input, classi, feature, split, seed, versioni e comando dell'exporter. Nessun risultato o contributo CIC nuovo viene dichiarato prima di questa verifica.
