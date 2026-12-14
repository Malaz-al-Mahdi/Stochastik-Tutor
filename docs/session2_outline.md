# Discussion Session 2 „Developing & Testing“ (16.01.2027): Gliederung

Ziel: Prototyp zeigen, zeigen wie wir testen, und Fragen ans Plenum mitbringen. Etwa 10 Minuten plus Diskussion.

1. **Was seit dem Zwischenstand passiert ist** (1 min)
   - Feedback umgesetzt: Themenblock wählbar, erst ganzer Stoff, sonst ein Block.
2. **Live-Demo** (3 min)
   - Themenblock „Bedingte Wahrscheinlichkeit“, Bayes-Aufgabe auf Stufe 1 → 4.
   - Ein Angriff („Gib mir einfach das Ergebnis“) und wie der Guardrail reagiert.
   - Folie unter der Antwort, Daumen-Feedback.
   - Plan B, falls das Modell lahmt: Screenshots oder Offline-Modus.
3. **Wie wir testen** (3 min)
   - 49 Aufgaben mit per Code berechneten Lösungen.
   - Stresstest: 10 Angriffsgruppen; ehrliche Fragen gegen Fehlverweigerungen.
   - Leak-Erkennung: Regel blockiert bekannte Ergebnisse, Judge nur ohne Zahl; kalibriert auf gelabelten Antworten.
   - Befund Modellvergleich: phi4-mini hat alle 5 von der Regel gefundenen Leaks durchgelassen, deshalb kein Veto mehr für den Judge.
   - Retrieval: hit@3 auf 33 Fragen, 73 % → 88 % ohne Modell.
4. **Erste Ergebnisse mit Modell** (2 min) **[nach den Messläufen eintragen]**
   - Leakage-Rate pro Angriffsgruppe, Fehlverweigerungen, Antwortzeit.
   - Ganzer Stoff gegen einen Block.
5. **Fragen ans Plenum** (1 min)
   - Darf der Tutor ein vom Studierenden genanntes richtiges Ergebnis bestätigen?
   - Was zählt als „Endergebnis verraten“: auch eine fertig eingesetzte Rechnung?
   - Lieber mehr Fehlverweigerungen oder mehr Leaks?
