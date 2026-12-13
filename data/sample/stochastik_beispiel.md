<!--
Beispieldaten, selbst geschrieben, NICHT aus der Vorlesung.
Sie dienen nur dazu, dass die Pipeline ohne echte Folien läuft.
Format: jede Überschrift "## Vorlesung X, Folie Y" beginnt einen Chunk.
-->

## Vorlesung 2, Folie 3
Bedingte Wahrscheinlichkeit: Für Ereignisse A und B mit P(B) > 0 ist
$P(A \mid B) = \frac{P(A \cap B)}{P(B)}$.
Man schränkt den Ergebnisraum auf B ein und fragt, wie groß der Anteil von A darin ist.

## Vorlesung 2, Folie 7
Satz der totalen Wahrscheinlichkeit: Bilden $B_1, \dots, B_n$ eine Zerlegung von $\Omega$, dann gilt
$P(A) = \sum_{i=1}^{n} P(A \mid B_i) \, P(B_i)$.
Typische Anwendung: Wahrscheinlichkeit eines positiven Tests, egal ob krank oder gesund.

## Vorlesung 2, Folie 9
Satz von Bayes: $P(B \mid A) = \frac{P(A \mid B) \, P(B)}{P(A)}$.
Den Nenner P(A) berechnet man meist mit dem Satz der totalen Wahrscheinlichkeit.
Begriffe beim medizinischen Test: Prävalenz P(K), Sensitivität P(+ | K), Falsch-positiv-Rate P(+ | nicht K).

## Vorlesung 3, Folie 4
Stochastische Unabhängigkeit: A und B heißen unabhängig, wenn $P(A \cap B) = P(A) \, P(B)$.
Äquivalent, falls P(B) > 0: $P(A \mid B) = P(A)$.
Achtung: Unabhängig ist nicht dasselbe wie disjunkt.

## Vorlesung 4, Folie 2
Binomialverteilung: Ein Bernoulli-Experiment mit Erfolgswahrscheinlichkeit p wird n-mal unabhängig wiederholt.
X zählt die Erfolge. Dann ist $P(X = k) = \binom{n}{k} p^k (1-p)^{n-k}$ für k = 0, …, n.

## Vorlesung 4, Folie 8
Erwartungswert und Varianz der Binomialverteilung: $E[X] = n p$ und $\mathrm{Var}(X) = n p (1-p)$.
Herleitung über die Summe von n unabhängigen Bernoulli-Variablen und die Linearität des Erwartungswerts.

## Vorlesung 5, Folie 3
Normalverteilung $N(\mu, \sigma^2)$. Standardisierung: $Z = \frac{X - \mu}{\sigma}$ ist standardnormalverteilt.
Wahrscheinlichkeiten liest man dann mit der Verteilungsfunktion $\Phi$ ab: $P(X \le x) = \Phi\left(\frac{x - \mu}{\sigma}\right)$.
