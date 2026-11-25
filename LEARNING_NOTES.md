# Lernnotizen — Portfolio Optimization

Diese Notizen helfen dir, das Projekt im Interview wirklich zu erklären. Alle Zahlen beziehen sich auf die reale, eingefrorene Demo mit zehn US-Aktien aus 2023–2024. Es werden keine synthetischen Kurse verwendet.

## 1. Das Projekt in einem Satz

Das Tool nimmt Ticker-Symbole und optional ein Budget entgegen, lädt oder liest reale adjustierte Kursdaten, schätzt Renditen und Kovarianzen und berechnet daraus long-only Minimum-Variance-, Efficient-Frontier- und optional Maximum-Sharpe-Gewichte; anschließend wird der Prozess walk-forward out of sample getestet.

### Mentales Modell

```text
Ticker + optional Budget + optional risikofreier Zins
                         ↓
             Reale adjustierte Tagespreise
                         ↓
       Validierung und gemeinsame vollständige Handelstage
                         ↓
                Einfache tägliche Renditen
                         ↓
        Historische Mittelwerte μ und Kovarianzmatrix Σ
                         ↓
       Convex Quadratic Programming mit Nebenbedingungen
          ↓                     ↓                      ↓
 Minimum Variance       Efficient Frontier      Maximum Sharpe*
          ↓                     ↓                      ↓
          └─────────── Optimale Gewichte ──────────────┘
                         ↓
       Optional: Budget, Dollar-Allokation, ganze Aktien
                         ↓
 Separater Walk-Forward-Test nur mit jeweils vergangenen Daten
```

\* Maximum Sharpe nur, wenn ein risikofreier Zins angegeben wird.

## 2. Warum Ticker statt hochgeladener Tabellen?

Ein Ticker ist die eindeutige Marktkennung eines Instruments, zum Beispiel `AAPL` oder `SAP.DE`. Die Anwendung kann damit selbst Kursdaten beschaffen. Unternehmensnamen allein sind weniger eindeutig, besonders bei verschiedenen Börsen und Share Classes.

Die Kernfunktion ist:

```python
fetch_market_data(tickers, start_date, end_date)
```

Sie verwendet `yfinance` mit `auto_adjust=True`. In der aktuellen Netzwerkumgebung hat Yahoo zwei direkte Versuche mit einer Rate-Limit-Meldung abgelehnt. Das wird nicht versteckt: Die Demo verwendet stattdessen reale Yahoo-Finance-Daten aus einer funktionierenden API-Route und speichert sie als reproduzierbaren Snapshot.

**Wichtig:** Ein Downloader im Code und ein tatsächlich erfolgreicher Download sind zwei verschiedene Aussagen. Im Interview solltest du beide sauber unterscheiden.

## 3. Warum adjustierte Preise?

Unadjustierte Schlusskurse enthalten mechanische Sprünge durch Splits und berücksichtigen Dividenden nicht korrekt in der Renditeberechnung. Adjustierte Preise versuchen, eine ökonomisch vergleichbare historische Reihe zu erzeugen.

Beispiel: Bei einem 2:1-Split halbiert sich der Kurs zunächst rein mechanisch. Ohne Anpassung sähe das wie ein Verlust von 50% aus, obwohl sich die Anzahl der Aktien verdoppelt hat.

Die Demo-API liefert adjustierte OHLC-Werte und separate Dividenden-/Splitfelder, aber nicht gleichzeitig Roh-Close und Adj Close. Deshalb kann die Anpassung aus der Datei allein nicht unabhängig rekonstruiert werden. Diese Datenlimitation ist dokumentiert.

## 4. Datenvalidierung ist Teil des Modells

Vor der Optimierung prüft das Projekt unter anderem:

- mindestens zwei unterschiedliche Ticker;
- gültige, sortierte und eindeutige Daten;
- numerische, endliche und strikt positive Preise;
- Ticker ohne verwertbare Historie;
- ausreichend viele gemeinsame Beobachtungen;
- fehlende Werte innerhalb der gemeinsamen Historie;
- übermäßig viele nicht gemeinsame Handelstage.

Die Historien werden auf den gemeinsamen Bereich zugeschnitten. Innenliegende unvollständige Tage werden entfernt, nicht mit erfundenen Werten gefüllt.

### Warum nicht einfach forward-fillen?

Ein Forward-Fill kann bei einem kurzen Fehltag sinnvoll sein, erzeugt aber künstlich eine Rendite von null und kann bei längeren Lücken die Kovarianz verzerren. Das Projekt wählt deshalb einen konservativen Complete-Case-Ansatz und bricht bei zu großen Lücken explizit ab.

## 5. Warum einfache Renditen?

Für jede Aktie:

\[
r_{t,i}=\frac{P_{t,i}}{P_{t-1,i}}-1.
\]

Die Portfolio-Rendite in einer Periode ist bei einfachen Renditen besonders intuitiv:

\[
R_{p,t}=\sum_i w_i r_{t,i}=w^\top r_t.
\]

Log-Renditen sind über Zeit additiv, aber für die tatsächliche Portfolio-P&L einer Periode sind einfache Renditen direkter.

## 6. Was bedeuten μ und Σ?

Für jedes Asset schätzt das Projekt den annualisierten historischen Mittelwert:

\[
\hat\mu_i=252\bar r_i.
\]

Für alle Assetpaare wird die annualisierte Stichprobenkovarianz berechnet:

\[
\hat\Sigma_{ij}=252\operatorname{Cov}(r_i,r_j).
\]

Bei 20 Assets hat Σ die Dimension 20 × 20, also 400 Einträge: 20 Varianzen und 190 verschiedene paarweise Kovarianzen wegen der Symmetrie.

### Intuition

- **Varianz:** Wie stark schwankt ein einzelnes Asset?
- **Kovarianz:** Bewegen sich zwei Assets gemeinsam oder gegeneinander?
- **Korrelation:** Standardisierte Kovarianz zwischen −1 und +1.

Diversifikation funktioniert vor allem über die Kovarianzstruktur. Zwei riskante Assets können zusammen weniger riskant sein, wenn sie nicht perfekt gleichlaufen.

## 7. Minimum Variance verstehen

Das Optimierungsproblem lautet:

\[
\min_w w^\top\Sigma w.
\]

Nebenbedingungen:

\[
\sum_iw_i=1,\qquad 0\leq w_i\leq c.
\]

In der Demo ist \(c=0{,}30\). Das bedeutet:

- keine Leerverkäufe;
- vollständig investiert;
- höchstens 30% pro Aktie.

### Warum braucht Minimum Variance keine erwarteten Renditen?

Das Ziel enthält nur \(w^\top\Sigma w\). Die Gewichte werden allein durch die Risiko-Schätzung bestimmt. μ wird erst anschließend verwendet, um die historische Rendite des Portfolios zu beschreiben oder eine Frontier zu konstruieren.

Das ist ein Vorteil, weil erwartete Renditen sehr schwer zu schätzen sind. Es bedeutet aber nicht, dass die Kovarianz perfekt bekannt wäre.

### Zweiwertiges Beispiel

Bei zwei unkorrelierten Assets mit Varianzen 0,04 und 0,01 ist die unbeschränkte optimale Gewichtung des ersten Assets:

\[
w_1=\frac{0{,}01}{0{,}04+0{,}01}=0{,}20.
\]

Das Tool besteht einen automatischen Test gegen diese geschlossene Lösung.

### Tatsächliches Demo-Ergebnis

Minimum Variance gewichtet unter anderem:

- PG: 30,00% — die Obergrenze ist bindend;
- JNJ: 26,36%;
- XOM: 14,71%;
- AAPL: 8,35%;
- META: 0,00%.

Die defensive Branchenstruktur und die niedrigen beziehungsweise negativen historischen Korrelationen mit manchen Technologiewerten erklären diese Neigung. Es ist keine fundamentale Aktienempfehlung.

## 8. Warum ist das ein konvexes Problem?

Die Matrix Σ ist nach Regularisierung positiv definit. Damit ist \(w^\top\Sigma w\) eine konvexe quadratische Funktion. Die Nebenbedingungen sind linear:

- Summe der Gewichte gleich eins;
- untere und obere Gewichtsgrenzen;
- lineares Renditeziel bei Frontier-Punkten.

Ein lokales Optimum eines konvexen Problems ist auch ein globales Optimum. Das ist eine wesentliche Verbindung zu deinem Optimierungskurs.

**Nicht verwechseln:** Konvexität garantiert die optimale Lösung für die gegebenen Inputs, nicht dass die geschätzten Inputs gut sind oder das Portfolio zukünftig profitabel wird.

## 9. Efficient Frontier

Für verschiedene Zielrenditen \(R\) löst das Tool:

\[
\min_w w^\top\Sigma w
\quad\text{mit}\quad \mu^\top w=R.
\]

Der untere Endpunkt ist Minimum Variance. Der obere Rendite-Endpunkt wird mit einem linearen Programm maximiert. Dazwischen werden in der Demo 40 Zielrenditen verwendet.

Jeder Frontier-Punkt beantwortet:

> Wie bekomme ich für diese historische Zielrendite unter denselben Beschränkungen die geringste Varianz?

Die Datei `efficient_frontier_weights.csv` enthält nicht nur Kennzahlen, sondern die komplette Gewichtung jedes Punkts.

## 10. Wofür braucht man den risikofreien Zins?

Die Sharpe Ratio lautet:

\[
S(w)=\frac{\mu^\top w-r_f}{\sqrt{w^\top\Sigma w}}.
\]

Sie misst die Überschussrendite gegenüber dem risikofreien Zins pro Einheit Volatilität.

Beispiel: Bei 8% Portfoliorendite, 15% Volatilität und 2% risikofreiem Zins:

\[
S=\frac{0{,}08-0{,}02}{0{,}15}=0{,}40.
\]

Der risikofreie Zins ist optional:

- **ohne \(r_f\):** Minimum Variance und Frontier, aber kein Maximum Sharpe und keine Sharpe-Kennzahlen;
- **mit \(r_f\):** zusätzlich Maximum-Sharpe-Gewichte und Sharpe-Auswertungen.

Der Wert 2% in der Demo ist eine Annahme, kein aktueller Marktquote.

## 11. Warum wird Maximum Sharpe transformiert?

Die Sharpe Ratio ist ein Quotient. Direkt maximiert ist sie nicht dasselbe einfache konvexe QP wie Minimum Variance.

Mit positivem Überschuss \(d=(\mu-r_f\mathbf1)^\top w\) definiert das Projekt:

\[
\kappa=\frac1d,\qquad y=\kappa w.
\]

Dann wird das konvexe Problem

\[
\min_{y,\kappa} y^\top\Sigma y
\]

mit linearen Bedingungen gelöst:

\[
(\mu-r_f\mathbf1)^\top y=1,\quad
\sum_i y_i=\kappa,\quad
y_i\ge0,\quad y_i\le c\kappa.
\]

Danach:

\[
w=\frac{y}{\kappa}.
\]

Die Maximierung der Sharpe Ratio wird damit auf Minimierung einer quadratischen Funktion zurückgeführt. Ein Test vergleicht das Ergebnis mit direkter numerischer Optimierung.

Wenn kein zulässiges Portfolio positive erwartete Überschussrendite hat, bricht das Tool mit einer verständlichen Fehlermeldung ab.

## 12. Warum sind die historischen Renditen so hoch?

Im vollständigen 2023–2024-Sample beträgt die historische annualisierte Durchschnittsrendite des Maximum-Sharpe-Portfolios 57,66%. Das ist kein Forecast.

Die Demo enthält große US-Technologiewerte in einem sehr starken Marktzeitraum. Historische Mittelwerte reagieren extrem auf Startdatum, Enddatum und Universum. Gerade Maximum Sharpe kann auf vergangene Gewinner setzen und dadurch optimistisch wirken.

**Merksatz:** `expected_return` ist hier die Bezeichnung für den historischen Schätzer, nicht eine verlässliche Erwartung über die Zukunft.

## 13. Full Sample versus Out of Sample

### Full-Sample-Gewichte

Diese verwenden alle 500 Renditen und beantworten die praktische Frage:

> Welche Gewichte ergeben sich unter allen in diesem Datensatz verfügbaren Informationen?

Sie stehen in `optimal_weights.csv`.

### Walk-Forward-Gewichte

Diese beantworten eine andere Frage:

> Wie hätte derselbe Prozess funktioniert, wenn man ihn historisch immer nur mit damals verfügbaren Daten neu geschätzt hätte?

Für jeden Rebalancing-Tag \(t\):

1. nur Renditen mit Datum strikt vor \(t\) verwenden;
2. höchstens die letzten 252 Beobachtungen nehmen;
3. μ und Σ neu schätzen;
4. Gewichte optimieren;
5. erst danach die Rendite am Tag \(t\) verbuchen;
6. zwischen den Rebalancings Gewichte mit den Asset-Renditen driften lassen.

Die Datei `out_of_sample_rebalance_weights.csv` dokumentiert die Schätzfenster. Deshalb ist die No-Look-ahead-Eigenschaft nachprüfbar, nicht nur behauptet.

## 14. Die Out-of-Sample-Ergebnisse richtig lesen

| Strategie | Volatilität | Max Drawdown | Sharpe | Turnover |
|---|---:|---:|---:|---:|
| Minimum Variance | 8,63% | −4,81% | 1,456 | 157,06% |
| Maximum Sharpe | 17,40% | −8,87% | 2,349 | 307,30% |
| Equal Weight | 14,05% | −9,60% | 2,390 | 127,93% |

### Minimum Variance

Es hat die niedrigste Volatilität und den geringsten Drawdown. Das passt zur Zielfunktion. Die Rendite von 15,24% ist aber niedriger als bei den beiden anderen.

### Maximum Sharpe

Es erzielt mit 51,19% die höchste annualisierte Rendite, hat aber mehr Risiko und den höchsten Turnover. Entscheidend: Equal Weight hat mit 2,390 eine leicht höhere Out-of-Sample-Sharpe als Maximum Sharpe mit 2,349.

Das ist kein Fehler. Das historische In-Sample-Optimum muss out of sample nicht dominieren.

### Warum ist Equal Weight ein starker Benchmark?

Equal Weight benötigt weder μ noch Σ und leidet deshalb nicht unter deren Schätzfehlern. Es ist einfach, diversifiziert und regelbasiert. Ein komplexes Modell muss sich erst gegen diesen einfachen Maßstab beweisen.

Ein einzelnes Jahr reicht jedoch nicht, um eine allgemeine Überlegenheit von Equal Weight zu beweisen.

## 15. Turnover verstehen

One-way Turnover beim Rebalancing wird aus den Veränderungen gegenüber den gedrifteten Gewichten berechnet:

\[
\frac12\left(\sum_i|w_i^{neu}-w_i^{vorher}|+|c^{neu}-c^{vorher}|\right).
\]

Der anfängliche Wechsel von 100% Cash zu einem voll investierten Portfolio hat Turnover 1 beziehungsweise 100%.

Maximum Sharpe hat annualisiert 307,30% One-way Turnover. Transaktionskosten sind noch nicht abgezogen. Ein gutes Bruttoergebnis kann dadurch netto deutlich schwächer werden.

## 16. Warum beeinflusst das Budget nicht die optimalen Gewichte?

Die Grundoptimierung enthält nur prozentuale Gewichte, Σ, optional μ und Nebenbedingungen. Das Budget \(B\) kommt erst später dazu:

\[
A_i=Bw_i.
\]

Bei einem Budget von 100.000 USD bedeuten 8% also 8.000 USD. Verdoppelt man das Budget, verdoppeln sich die Dollar-Beträge, nicht die Prozentgewichte.

Für ganze Aktien:

\[
q_i=\left\lfloor\frac{A_i}{P_i}\right\rfloor.
\]

Der verbleibende Cashbetrag ist das Budget minus dem tatsächlich investierten Betrag. In der Demo bleiben 999,05 USD bei Minimum Variance und 395,63 USD bei Maximum Sharpe übrig.

Exakte ganzzahlige Optimierung wäre ein Mixed-Integer-Problem und nicht mehr dasselbe konvexe QP.

## 17. Was passiert bei einer singulären Kovarianzmatrix?

Singularität kann entstehen, wenn Assets exakt linear abhängig sind oder zu wenige Beobachtungen vorliegen. Dann ist die Optimierung numerisch instabil.

Das Projekt berechnet Eigenwerte und fügt nur bei Bedarf einen kleinen Ridge zur Diagonale hinzu:

\[
\Sigma=\hat\Sigma+\delta I.
\]

In der Demo ist \(\delta=0\); die Konditionszahl beträgt etwa 26,076. Ein Unit-Test erzeugt absichtlich eine singuläre Matrix und prüft, dass die Regularisierung funktioniert und ausgewiesen wird.

Das ist keine Ledoit–Wolf-Schrumpfung. Diese wäre eine mögliche Erweiterung.

## 18. Was die 23 Tests eigentlich beweisen

Sie prüfen unter anderem:

- Datenfehler und ungültige Ticker;
- Renditeberechnung und zeitliche Trennung;
- geschlossene Minimum-Variance-Lösung;
- Einhaltung der Gewichtsgrenzen;
- Maximum Sharpe gegen direkte Optimierung;
- Budget und ganze Aktien;
- Drawdown ab initialem Kapital;
- Schätzfenster vor dem Rebalancing;
- optionalen risikofreien Zins;
- wiederholte Läufe mit byte-identischen Tabellen und ausgewählten Bildern.

Tests beweisen nicht zukünftige Performance. Sie reduzieren Implementierungsfehler und machen das Verhalten reproduzierbar.

## 19. Sinnvolle Erweiterungen

Wenn du nach einer Weiterentwicklung gefragt wirst:

1. längere Historie über mehrere Marktregime;
2. Transaktionskosten und Spreads;
3. Ledoit–Wolf- oder Faktor-Kovarianz;
4. Shrinkage für erwartete Renditen oder Black–Litterman;
5. robuste Optimierung gegen Schätzfehler;
6. weitere Benchmarks und statistische Unsicherheit;
7. FX-Behandlung für gemischte Währungen;
8. ganzzahlige Optimierung für echte Stückzahlen;
9. zusätzliche Datenprovider mit Backoff und Caching.

Nicht alle Erweiterungen gleichzeitig behaupten. Erkläre zuerst, welchen konkreten Fehler oder welche Limitation sie adressieren.

## 20. Lernkontrolle vor dem Interview

Du solltest ohne Code nachschlagen erklären können:

- [ ] Warum einfache Renditen für Portfolio-P&L verwendet werden.
- [ ] Was in einer 20 × 20-Kovarianzmatrix steht.
- [ ] Warum Minimum Variance μ nicht zur Gewichtsfindung braucht.
- [ ] Warum das Problem konvex ist und was das garantiert — und was nicht.
- [ ] Wie Long-only, Vollinvestition und 30%-Cap mathematisch aussehen.
- [ ] Wie ein Frontier-Punkt berechnet wird.
- [ ] Warum der risikofreie Zins nur für Sharpe nötig ist.
- [ ] Wie die Maximum-Sharpe-Transformation funktioniert.
- [ ] Warum Full-Sample- und Walk-Forward-Gewichte getrennt sind.
- [ ] Wie Look-ahead im Code verhindert wird.
- [ ] Warum Equal Weight out of sample eine höhere Sharpe haben kann.
- [ ] Warum das Budget keine Prozentgewichte verändert.
- [ ] Warum Turnover und fehlende Transaktionskosten wichtig sind.
- [ ] Wie der reale Datensatz beschafft wurde und welche Downloader-Limitation besteht.
