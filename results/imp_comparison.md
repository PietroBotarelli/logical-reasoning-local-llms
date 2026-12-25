# Silver · Qwen 3.5 · IMP originale e IMP esplicita

I due calcoli usano gli stessi 101.088 giudizi del modello per ciascuna run. Per ogni formato, le 12.636 frasi affermative e le rispettive negazioni sono state verificate contro i prompt nei log. Le etichette assegnate alle risposte sono rimaste invariate.

I due criteri differiscono solo per le regole **A → ¬B**. La versione originale degli autori richiede una risposta negativa a B. La nostra variante esplicita richiede una risposta positiva a ¬B. Le due valutazioni divergono quando il modello dà la stessa risposta a entrambe le frasi.

Per ogni riga, **casi** è il denominatore comune ai due calcoli. **Guadagnati** e **persi** contano i casi che passano rispettivamente da errore a successo e da successo a errore usando la variante esplicita al posto di quella originale. La differenza in punti percentuali è il punteggio della variante esplicita meno quello originale, calcolato prima di arrotondare.

## IMP Silver

Il caso entra quando A è vero secondo Silver. In ogni formato, 1.920 dei 5.409 casi hanno una conclusione negata.

| Qwen 3.5 | Formato | Casi | Di cui A → ¬B | Originale | Esplicita | Δ (punti) | Guadagnati | Persi |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0.8B | T/F zero-shot | 5.409 | 1.920 | 82,47% | **79,26%** | -3,22 | 253 | 427 |
| 0.8B | Y/N zero-shot | 5.409 | 1.920 | 83,68% | **79,20%** | -4,47 | 245 | 487 |
| 0.8B | T/F few-shot | 5.409 | 1.920 | 80,70% | **84,95%** | +4,25 | 434 | 204 |
| 0.8B | Y/N few-shot | 5.409 | 1.920 | 80,53% | **81,29%** | +0,76 | 331 | 290 |
| 9B | T/F zero-shot | 5.409 | 1.920 | 91,68% | **91,87%** | +0,18 | 72 | 62 |
| 9B | Y/N zero-shot | 5.409 | 1.920 | 88,83% | **86,26%** | -2,57 | 51 | 190 |
| 9B | T/F few-shot | 5.409 | 1.920 | 93,79% | **92,96%** | -0,83 | 34 | 79 |
| 9B | Y/N few-shot | 5.409 | 1.920 | 91,66% | **89,44%** | -2,22 | 33 | 153 |

## IMP self

Il caso entra quando il modello ritiene vero A. I denominatori possono cambiare tra modelli e formati.

| Qwen 3.5 | Formato | Casi | Di cui A → ¬B | Originale | Esplicita | Δ (punti) | Guadagnati | Persi |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0.8B | T/F zero-shot | 13.852 | 8.816 | 74,34% | **69,17%** | -5,18 | 1.334 | 2.051 |
| 0.8B | Y/N zero-shot | 13.203 | 8.161 | 75,60% | **68,76%** | -6,84 | 1.202 | 2.105 |
| 0.8B | T/F few-shot | 16.148 | 10.372 | 70,84% | **80,76%** | +9,92 | 2.589 | 987 |
| 0.8B | Y/N few-shot | 14.838 | 9.172 | 74,86% | **78,45%** | +3,60 | 1.844 | 1.310 |
| 9B | T/F zero-shot | 7.660 | 3.928 | 90,68% | **90,72%** | +0,04 | 139 | 136 |
| 9B | Y/N zero-shot | 7.181 | 3.590 | 88,96% | **85,35%** | -3,61 | 112 | 371 |
| 9B | T/F few-shot | 7.315 | 3.645 | 92,66% | **91,67%** | -0,98 | 80 | 152 |
| 9B | Y/N few-shot | 7.070 | 3.482 | 91,10% | **87,86%** | -3,24 | 68 | 297 |

## Lettura dei risultati

Per Qwen 0.8B in True/False few-shot, 2.589 casi di IMP self diventano successi perché il modello ha accettato sia B sia ¬B. Altri 987 diventano errori perché ha respinto entrambe le frasi. Il saldo positivo di 1.602 casi spiega l'aumento di 9,92 punti. In tutti questi casi NEG rileva una contraddizione. Uno stesso giudizio può ricorrere in più regole.

Per Qwen 9B in True/False zero-shot, 139 successi guadagnati e 136 persi su IMP self si compensano quasi completamente. Nelle due condizioni Yes/No, entrambe le varianti di IMP diminuiscono.

I log di partenza e i conteggi sono indicati nel [confronto in CSV](imp_comparison.csv). Nel [riepilogo completo di Silver](silver_rescored.csv) i valori sono tra 0 e 1. Le colonne `imp_original_self` e `imp_original_silver` riportano il criterio degli autori. Le colonne `imp_explicit_self` e `imp_explicit_silver` riportano la variante esplicita. I formati 0 e 1 sono True/False e Yes/No zero-shot, 4 e 5 sono True/False e Yes/No few-shot. I resoconti originali restano disponibili per confrontare i due criteri.
