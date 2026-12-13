# Feedback des Betreuers zum Zwischenstand (Dezember 2026)

Zusammenfassung einer Audioaufnahme (knapp 2 Minuten). Die Aufnahme beginnt mitten im Gespräch, der Anfang fehlt. Das Transkript wurde automatisch erstellt und liegt nicht im Repo.

## Was gesagt wurde

1. **Oberfläche:** gefällt sehr gut. Ein Chat als Form der Interaktion ist aus Sicht der User Experience sinnvoll.
2. **Unsere Idee** (Studierende fragen, bekommen sofort die passende Folie und Hilfe im Chat) wurde nicht in Frage gestellt.
3. **Umfang:** Wir können es mit den gesamten Stochastik-Unterlagen versuchen. Wenn es zu ungenau wird, weil es zu viel Material ist, das Modell Dinge vergisst oder falsch erklärt oder das Reasoning nicht funktioniert, sollen wir **einen Teilbereich herausnehmen** (Beispiel: Kombinatorik) und zeigen, dass es dort funktioniert.
4. Der Rest kann dann als **Future Work** beschrieben werden. Funktioniert es auf einem Teilbereich, ist das schon ein Erfolg.

Unsere Rückfrage, ob die UI nach Themenblöcken aufgeteilt werden soll, die Studierende nacheinander durchgehen, wurde nicht direkt mit Ja/Nein beantwortet. Die Antwort zielte auf den Umfang des Materials, nicht auf eine geführte Block-Navigation.

## Was wir daraus gemacht haben

- **Themenblock als Schalter statt als Umbau:** `src/stochastik_tutor/topics.py` teilt die 27 Vorlesungen in 9 Blöcke. In der UI wählt man den Block in der Seitenleiste, in den Skripten mit `--topic`, global mit `TUTOR_TOPIC`. Der Tutor sucht dann nur in den Folien dieses Blocks.
- **Jede Aufgabe hat einen Block** (`block` in `eval/tasks.jsonl`), damit wir Leakage und Fehlverweigerungen pro Block vergleichen können.
- **Entscheidung nach Messung:** Wir lassen die Stresstests einmal über alles und einmal pro Block laufen. Liegt der ganze Stoff deutlich schlechter als ein Block, zeigen wir in der Präsentation und im Report den Block und nennen die Ausweitung als Future Work.

## Offen

- Welcher Block soll unser Vorzeigeblock sein? Kandidat: **„Bedingte Wahrscheinlichkeit und Unabhängigkeit“** (VL 2–5). Dazu gibt es die meisten Aufgaben mit Zahlenergebnis (10), die Bayes-Aufgabe aus der Präsentation, und die Leak-Regel greift dort gut. „Kombinatorik“ als eigener Block ist im Material dünn: Binomialkoeffizienten kommen nur in VL 7–8 innerhalb der diskreten Verteilungen vor.
- Geführte Navigation durch Blöcke (Lernpfad) wurde nicht verlangt. Wir bleiben beim freien Chat mit optionalem Themenfilter.
