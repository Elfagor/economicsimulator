# Paper 1 — revisione del manoscritto LaTeX

## Interventi effettuati

- Allineata la formalizzazione matematica ai meccanismi effettivamente implementati nel simulatore, senza modificare il codice Python o i risultati delle simulazioni.
- Esplicitata la gerarchia di precedenza dei pesi negoziali in caso di crisi e nelle finestre EOD.
- Formalizzati i fabbisogni residui protetti, l'eleggibilità alla vendita e il surplus effettivamente trasferibile.
- Esplicitata la valutazione del bene usato come pagamento, distinguendo valore di consumo e canali di valore-riserva.
- Formalizzati i segnali locali di domanda e rivendita, il loro carattere rispettivamente event-count/quantity, la normalizzazione separata e l'aggiornamento EMA.
- Distinti l'indice di desiderio e i target operativi di accumulazione; documentate le soglie 0.05 e 0.15 e i target di stock.
- Formalizzati prezzo effettivo, markup di predazione/withholding, reputazione direzionale, rapporto di gouging, condizioni di accettazione e vincoli sulle quantità intere.
- Chiariti l'ordine degli aggiornamenti orari, l'adattamento degli ask e la selezione dei contatti.
- Precisato che il disegno sperimentale è un disegno vincolato a sei celle, non un fattoriale completo 2x2x2.
- Aggiornate la descrizione dei risultati e dei limiti per evitare di identificare local liquidity con una dimostrazione completa della circolazione monetaria.

## Verifiche

- Compilazione LaTeX del manoscritto principale e della copia per Overleaf: riuscita.
- PDF finale: 17 pagine A4.
- Suite di test eseguita: 12 test superati.
- Il bundle Overleaf contiene il sorgente TeX e le due figure necessarie.

## Cosa non è stato modificato

- Nessun file del simulatore Python è stato modificato.
- Nessun CSV di risultati è stato modificato.
- Nessuna simulazione è stata rilanciata: le revisioni sono documentali e di formalizzazione.

## Nota sul formato Word

Il DOCX preesistente non è stato aggiornato e non fa parte del bundle di submission. Per l'invio si raccomanda di utilizzare il sorgente LaTeX e il bundle Overleaf aggiornati. Se la rivista richiede obbligatoriamente DOCX, occorre generare e verificare una nuova esportazione dal sorgente aggiornato.
