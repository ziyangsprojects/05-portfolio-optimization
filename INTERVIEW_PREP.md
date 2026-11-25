# Interview Prep — Portfolio Optimization

## 90-Sekunden-Pitch auf Englisch

“This project is a real-data, long-only portfolio optimization engine in Python. The user provides ticker symbols and optionally a budget and annual risk-free rate. The tool validates adjusted prices, computes daily returns and annualized sample moments, and uses convex quadratic programming to produce minimum-variance and efficient-frontier weights. If a risk-free rate is supplied, it also computes maximum-Sharpe weights through a convex transformation rather than directly optimizing the ratio.

The primary output is the full-sample weight table. The budget is applied afterward to produce dollar allocations and floor-rounded whole shares. Separately, I implemented a monthly walk-forward evaluation that uses only returns strictly before each rebalance and lets weights drift between rebalances.

In the frozen ten-stock real-data demo, minimum variance achieved 8.63% out-of-sample annualized volatility versus 14.05% for equal weight, with a smaller drawdown. Maximum Sharpe had the highest return but slightly lower realized Sharpe than equal weight and much higher turnover. That result is useful because it shows why in-sample optimality is not enough. The project includes covariance diagnostics, source lineage, deterministic reports, and 23 automated tests. Direct Yahoo downloads were rate-limited in my environment, so the demo uses a frozen snapshot obtained through a separate working Yahoo API rather than synthetic data.”

## Häufige Fragen und starke Antworten

### 1. Was genau produziert das Projekt?

Die Hauptdatei `optimal_weights.csv` enthält Minimum-Variance-Gewichte, Equal Weight und optional Maximum-Sharpe-Gewichte. Bei einem Budget kommen Ziel-Dollar-Beträge hinzu. Zusätzlich gibt es Frontier-Gewichte, Kovarianz/Korrelation, ganze Aktien, Walk-Forward-Kennzahlen und vier Grafiken.

### 2. Ist das für 10–20 Assets rechenbar?

Ja. Bei 20 Assets ist Σ nur 20 × 20. Die Demo löst 40 kleine QPs für die Frontier und zusätzlich monatliche Optimierungen im Holdout. Die Datenbeschaffung kann länger dauern als die numerische Optimierung.

### 3. Warum ist Minimum Variance ein konvexes QP?

Das Ziel \(w^\top\Sigma w\) ist quadratisch und bei positiv semidefiniter Σ konvex. Vollinvestition, Long-only und Gewichtsgrenzen sind lineare Bedingungen. Deshalb ist ein lokales Optimum auch global — für die gegebenen Schätzer.

### 4. Garantiert Konvexität eine gute Investition?

Nein. Sie garantiert nur die Lösung des mathematischen Modells. Schlechte oder instabile μ- und Σ-Schätzungen können trotz exakter Optimierung zu schlechten zukünftigen Ergebnissen führen.

### 5. Warum braucht Minimum Variance keine erwarteten Renditen?

Nur Σ steht in der Zielfunktion. μ wird für Beschreibung, Frontier und Maximum Sharpe verwendet, nicht zur Bestimmung der unbeschränkten Minimum-Variance-Gewichte.

### 6. Was bedeutet ein bindendes 30%-Cap?

PG erhält genau 30%. Ohne diese Grenze hätte der Optimierer unter den geschätzten Inputs vermutlich mehr PG zugewiesen. Das Cap reduziert Konzentration, erhöht aber normalerweise die erreichbare Minimalvarianz gegenüber einer unbeschränkten Lösung.

### 7. Was ist die Efficient Frontier?

Für jede machbare historische Zielrendite wird die minimale Portfoliovarianz berechnet. Die Frontier verläuft vom Minimum-Variance-Portfolio bis zum Maximum-Return-Endpunkt. Jeder Punkt hat eigene gespeicherte Gewichte.

### 8. Warum ist der risikofreie Zins optional?

Er wird nur für Überschussrendite und Sharpe benötigt. Minimum Variance und reine Varianz-Frontier kommen ohne ihn aus. Ohne Angabe erzeugt das Tool bewusst keine Maximum-Sharpe- oder Sharpe-Ergebnisse.

### 9. Wie wird Maximum Sharpe berechnet?

Nicht durch blinde direkte Quotientenmaximierung. Mit \(\kappa=1/((\mu-r_f)^\top w)\) und \(y=\kappa w\) wird ein konvexes QP in \(y,\kappa\) gelöst. Danach gilt \(w=y/\kappa\). Ein Test vergleicht das Resultat mit direkter Optimierung.

### 10. Was, wenn alle erwarteten Überschussrenditen negativ sind?

Dann ist die verwendete positive-Excess-Transformation nicht anwendbar. Das Tool meldet, dass Maximum Sharpe für diesen risikofreien Zins nicht verfügbar ist, statt ein sinnloses Ergebnis zu verstecken.

### 11. Warum verändert das Budget die Gewichte nicht?

Das Grundmodell optimiert Anteile unter einer Summe-von-1-Bedingung. Das Budget skaliert diese Anteile erst anschließend zu Dollar-Beträgen. Erst ganze Aktien, Mindestgrößen oder fixe Kosten würden budgetabhängige diskrete Probleme erzeugen.

### 12. Wie verhinderst du Look-ahead-Bias?

Bei jedem Rebalancing-Tag \(t\) filtert der Code strikt `history_date < t`, begrenzt auf das trailing Window und schätzt erst dann μ und Σ. Der aktuelle Return wird erst nach der Gewichtsbestimmung verwendet. Die Schätzfenster werden exportiert und getestet.

### 13. Warum trennst du Full Sample und Walk Forward?

Full-Sample-Gewichte sind die finale Analyse des kompletten Datensatzes. Walk Forward simuliert dagegen historische Entscheidungen mit damaligen Informationen. Würde man Full-Sample-Gewichte im selben Zeitraum als Out-of-Sample-Strategie darstellen, läge Look-ahead vor.

### 14. Was ist das wichtigste empirische Ergebnis?

Minimum Variance senkt im 2024-Holdout Volatilität und Drawdown deutlich. Maximum Sharpe erzielt die höchste Rendite, aber Equal Weight hat eine leicht höhere realisierte Sharpe. Das zeigt Schätz- und Umsetzungsrisiko statt einer garantierten Modellüberlegenheit.

### 15. Warum kann Equal Weight besser sein?

Equal Weight hat keine μ-/Σ-Schätzfehler und weniger modellgetriebene Umschichtungen. Ein instabiler Optimierer kann trotz mathematischer In-Sample-Optimalität out of sample schlechter sein. Ein Jahr reicht aber nicht für eine allgemeine Aussage.

### 16. Wie wird Drawdown berechnet?

Aus dem Verlauf des Portfoliowerts relativ zum bisherigen Maximum. Das initiale Kapital 1 wird in das Running Maximum einbezogen, damit auch ein Verlust am ersten Tag korrekt als Drawdown erscheint.

### 17. Wie wird Turnover berechnet?

Als One-way Turnover aus den Veränderungen gegenüber gedrifteten Gewichten, einschließlich Cash. Der initiale Wechsel von Cash zu Aktien zählt 100%. Annualisiert wird die Summe mit 252/T skaliert.

### 18. Fehlen Transaktionskosten?

Ja, ebenso Steuern, Spreads und Market Impact. Deshalb ist besonders die hohe Maximum-Sharpe-Umschlagsrate eine wichtige Limitation. Eine nächste Version sollte Kosten direkt von den Rebalancing-Renditen abziehen.

### 19. Wie gehst du mit fehlenden Kursdaten um?

Keine stillen Ersetzungen. Leere Ticker, nichtpositive Preise, zu wenig gemeinsame Historie oder zu große Lücken erzeugen Fehler. Innerhalb der gemeinsamen Historie werden nur vollständige Tage verwendet, ohne erfundene Forward-Fills.

### 20. Was machst du bei singulärer Kovarianz?

Eigenwerte diagnostizieren und nur bei Bedarf einen kleinen Diagonal-Ridge addieren. Der Betrag wird ausgewiesen. Das ist numerische Regularisierung, keine Behauptung von Ledoit–Wolf-Schätzung.

### 21. Sind die Daten echt?

Ja. Der Snapshot enthält 501 reale Yahoo-Finance-Preistage für zehn Aktien und Quell-Hashes. Direkte `yfinance`-Downloads waren zweimal rate-limited; deshalb kam die Demo über eine separate funktionierende Yahoo-API. Es wurden keine synthetischen Kurse eingesetzt.

### 22. Warum gibt es einen gespeicherten Snapshot?

Reproduzierbarkeit und Unabhängigkeit von Provider-Ausfällen. Jeder Lauf verwendet exakt dieselben Preise. Zusätzlich speichert das Tool Konfiguration, Datenherkunft und Ergebnisse deterministisch.

### 23. Sind ganze Aktien optimal?

Sie werden durch Abrunden der kontinuierlichen Zielallokation berechnet. Exakte Stückzahlen wären ein Mixed-Integer-Problem mit anderer Struktur. Restcash wird explizit ausgewiesen.

### 24. Was würdest du als Nächstes verbessern?

Zuerst längere Historie und Transaktionskosten, weil sie die empirische Aussage direkt verbessern. Danach Kovarianz-Shrinkage und robuste beziehungsweise geschrumpfte Expected Returns. Für internationale Portfolios FX und für praktische Orders ganzzahlige Optimierung.

## Code-Fragen, die du erklären können solltest

- `data.py`: Download, Ticker-/Preisvalidierung, Alignment, Snapshot.
- `estimation.py`: einfache Renditen, chronologischer Split, μ/Σ und Ridge.
- `optimization.py`: LP-Starts, SLSQP, Minimum Variance, Frontier, Maximum Sharpe.
- `allocation.py`: Dollar, fraktionale und ganze Aktien, Restcash.
- `evaluation.py`: Walk-Forward, Drift, Turnover, Performance.
- `reporting.py`: CSV/JSON und reproduzierbare Grafiken.
- `pipeline.py`: Orchestrierung und Trennung von Full Sample und OOS.
- `cli.py`: Ticker/Budget-Interface und optionaler risikofreier Zins.

## Kurze Selbstprüfung mit Zahlen

1. Wie viele Preis- und Return-Beobachtungen? **501 Preise, 500 Returns.**
2. Wie groß ist der Holdout? **251 Returns in 2024.**
3. Wie viele Rebalancings? **12.**
4. Welches Portfolio hat das geringste OOS-Risiko? **Minimum Variance: 8,63% Volatilität, −4,81% Max Drawdown.**
5. Welches Portfolio hat die höchste OOS-Sharpe? **Equal Weight: 2,390, knapp vor Maximum Sharpe: 2,349.**
6. Welches Portfolio hat den höchsten Turnover? **Maximum Sharpe: 307,30% annualisiert one-way.**
7. Brauchte die Demo-Kovarianz einen Ridge? **Nein, δ = 0; Konditionszahl etwa 26,076.**
8. Wie viele Tests? **23.**
9. Ändert das Budget die Prozentgewichte? **Nein.**
10. Sind die historischen 57,66% beim Maximum Sharpe ein Forecast? **Nein, nur ein In-Sample-Schätzer für diesen Datensatz.**
