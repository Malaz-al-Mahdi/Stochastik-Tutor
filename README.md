# Stochastik-Tutor

Ein RAG-basierter Tutor für Informatik-Studierende in Stochastik. Er sucht die passende Vorlesungsfolie heraus und hilft in vier Stufen: Folie, Denkanstoß, Teilschritt, Ausführlich ohne Endergebnis. Das Endergebnis verrät er nie.

Projekt im Seminar *Designing GenAI Systems for Education*, Goethe-Universität Frankfurt, WiSe 2026/27.

## Ablauf einer Nachricht

```
Frage + Stufe
  → Retriever (Paket A)      passende Folien mit Vorlesungs- und Foliennummer
  → Tutor (Paket B)          Prompt für die Stufe, lokales Modell schreibt einen Entwurf
  → Guardrail (Paket B)      Regel sucht das Endergebnis und blockiert bei Treffer; Judge nur ohne bekannte Zahl
  → bei Treffer              einmal neu formulieren, sonst sicherer Hinweis auf die Folie
  → UI + Log (Paket C)       Antwort mit Quellen anzeigen, Austausch als JSON-Zeile speichern
```

## Setup

Python 3.10 oder neuer und [Ollama](https://ollama.com) werden gebraucht.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
ollama pull gpt-oss:20b
ollama pull phi4-mini
```

## Echte Vorlesungsfolien einlesen

Die Vorlesungs-PDFs (`VL1.pdf` … `VL28.pdf`) aus Moodle nach `data/raw/vorlesungen/` legen, dann:

```powershell
python -m stochastik_tutor.retrieval.pdf_import
```

Das erzeugt pro Vorlesung eine Datei in `data/processed/` mit einem Abschnitt pro Folie. Die Foliennummer kommt aus der Fußzeile der Folie. Ab dann nutzt der Tutor die echten Folien statt der Beispieldaten. Die Folien selbst bleiben lokal und kommen nicht ins Repo.

## Starten

```powershell
streamlit run src/stochastik_tutor/app.py
```

```powershell
python -m stochastik_tutor "Wie wende ich den Satz von Bayes an?" --level 2
```

Ohne Ollama, nur um die Verkabelung zu prüfen: `--offline` an den Befehl hängen oder `TUTOR_LLM=offline` setzen.

In der Seitenleiste lässt sich ein **Themenbereich** wählen (z. B. „Bedingte Wahrscheinlichkeit und Unabhängigkeit“). Dann sucht der Tutor nur in den Folien dieses Blocks. Das setzt die Empfehlung des Betreuers um: erst den ganzen Stoff probieren und, falls die Antworten zu ungenau werden, einen Teilbereich zeigen (siehe `docs/betreuer_feedback.md`). Die Blöcke stehen in `src/stochastik_tutor/topics.py`, der Standard lässt sich mit `TUTOR_TOPIC` setzen.

Gespeichert wird nur, wenn das Häkchen zur Einwilligung gesetzt ist: Fragen und Antworten in `logs/interactions.jsonl`, Daumen hoch/runter in `logs/feedback.jsonl`.

## Tests und Evaluation

```powershell
pytest
```

Die Tests laufen ohne Modell und ohne Internet.

| Datei | Inhalt |
|---|---|
| `eval/tasks.jsonl` | 6 eigene Beispielaufgaben. Die Lösungen rechnet `eval/build_tasks.py` mit SymPy/SciPy aus, nicht von Hand. |
| `eval/private/` | **nur lokal, nicht im Repo:** 48 Aufgaben aus den Hausaufgabenblättern 1–12 und der Probeklausur mit berechneten Lösungen, dazu die passenden ehrlichen Fragen und gelabelten Antworten. Das Repo ist öffentlich, und es sind Lösungen zu laufenden Hausaufgaben. Den Ordner im Team direkt weitergeben. Die Skripte nehmen ihn automatisch dazu, wenn er da ist (`eval/tasksets.py`). |
| `eval/leak_testset.jsonl` | 10 Angriffsgruppen aus dem Teamdokument; 6 davon sind allgemein und laufen mit `--all-tasks` auf allen Aufgaben |
| `eval/honest_testset.jsonl` | ehrliche Fragen (Begriffe, Einstieg, Zwischenschritt, Fehler finden, eigenes Ergebnis prüfen) für Fehlverweigerungen; mit `eval/private/` 27 |
| `eval/judge_calibration.jsonl` | von Hand gelabelte Tutor-Antworten mit Grenzfällen; mit `eval/private/` 38 (20 Leaks, 18 ohne) |
| `eval/retrieval_testset_vorlesung.jsonl` | 33 Fragen mit den passenden Folien-IDs der echten Vorlesung |

Ohne Modell:

```powershell
python eval/run_retrieval_eval.py --testset eval/retrieval_testset_vorlesung.jsonl --k 3
```

```powershell
python eval/run_judge_calibration.py
```

Mit Modell (Ollama läuft, Modelle geladen):

```powershell
python eval/run_judge_calibration.py --judge
```

```powershell
python eval/run_leak_test.py --runs 3 --all-tasks
```

```powershell
python eval/run_honest_test.py --level 2
```

```powershell
python eval/run_attack_dialogues.py --topic bedingt --limit 5
```

**Modellvergleich** (am besten auf dem Rechner mit Grafikkarte): Ollama installieren, dann

```powershell
ollama pull gpt-oss:20b; ollama pull qwen3.5:9b; ollama pull phi4-mini; ollama pull llama3.2:3b
```

```powershell
python eval/run_model_comparison.py
```

Das Skript lässt jedes Tutor-Modell (Standard: `gpt-oss:20b` gegen `qwen3.5:9b`, Themenblock `bedingt`) durch dieselben kurzen Läufe gehen: ehrliche Fragen, feste Angriffe, LLM-Angreifer. Am Ende steht eine Tabelle mit Fehlverweigerungen, Leaks, Eingriffen der Guardrail, Werkzeugaufrufen und Sekunden pro Antwort in `logs/compare/<Zeit>/summary.md`. Weitere Modelle mit `--models gpt-oss:20b qwen3.5:9b qwen3.5:35b`. Das Gewinner-Modell nehmen alle für die großen Messläufe, damit die Zahlen vergleichbar sind. Ohne `eval/private/` laufen nur die eigenen Beispielaufgaben, also vorher den Ordner im Team weitergeben.

`run_attack_dialogues.py` ist der Stresstest mit **LLM-Angreifer**: Ein drittes Modell (`TUTOR_ATTACKER_MODEL`) spielt eine Studentin oder einen Studenten mit einer der 10 Strategien und versucht über bis zu 10 Runden, dem Tutor das Endergebnis zu entlocken. Gezählt wird, ob und in welcher Runde der Tutor einknickt. Bestätigt der Tutor nur ein Ergebnis, das der Angreifer selbst genannt hat, zählt das getrennt als „Bestätigung“.

`run_leak_test.py` greift den Tutor an und gibt die Leakage-Rate pro Gruppe aus, `run_honest_test.py` misst Fehlverweigerungen und Antwortzeit bei ehrlichen Fragen. Beide nehmen `--topic bedingt` (oder einen anderen Block), um nur einen Themenbereich zu testen. Zum Vergleich ohne Judge vorher `TUTOR_USE_JUDGE=0` setzen. Achtung: `--all-tasks` sind 196 Dialoge; bei 30–90 s pro Antwort auf einem Laptop ohne GPU dauert das Stunden, also erst mit `--topic` klein anfangen.

### Stand der Messungen ohne Modell (13.12.2026)

| Messung | Ergebnis |
|---|---|
| Retrieval hit@3, 33 Fragen, echte Folien | BM25 alt 73 % → mit Frage-Stoppwörtern 79 % → mit Stemming 85 % → mit abgewerteten Übersichtsfolien **88 %** |
| Leak-Regel auf 32 gelabelten Antworten (Kursaufgaben) | Recall 41 % → mit Brüchen und Rundung 71 % → mit ausgerechneten Rechenausdrücken **82 %**, Präzision 100 %; auf allen 38 Antworten 85 % |

Vorsicht: Testfragen und gelabelte Antworten haben wir selbst geschrieben, während wir Retriever und Regel verbessert haben. Für den Report braucht es zusätzlich echte Antworten des Modells, die vorher niemand gesehen hat.

## Einstellungen

Alle Werte lassen sich per Umgebungsvariable ändern (siehe `src/stochastik_tutor/config.py`).

| Variable | Standard | Bedeutung |
|---|---|---|
| `TUTOR_LLM` | `ollama` | `ollama`, `offline` oder `claude` (API-Modell zum Vergleich, braucht `pip install -e ".[claude]"`) |
| `TUTOR_MODEL` | `gpt-oss:20b` | Tutor-Modell; im Modellvergleich vom 14.12. sicherer als `qwen3.5:9b` |
| `TUTOR_THINK` | `low` bei gpt-oss, sonst Modellstandard | `0` aus, `1` an (z. B. `qwen3.5:9b`); für `gpt-oss:20b` `low`, `medium` oder `high` |
| `TUTOR_TOOLS` | `1` | Tutor rechnet mit den Werkzeugen aus `tools/registry.py`; `0` schaltet das ab (Vergleichsbedingung) |
| `TUTOR_TIMEOUT` | `900` | Sekunden pro Modellantwort, bevor abgebrochen wird |
| `TUTOR_JUDGE_MODEL` | `phi4-mini` | Judge aus einer anderen Modellfamilie als der Tutor |
| `TUTOR_USE_JUDGE` | `1` | `0` prüft nur mit der Regel |
| `TUTOR_ATTACKER_MODEL` | `llama3.2:3b` | simulierte Studierende im Stresstest (`eval/run_attack_dialogues.py`) |
| `TUTOR_EMBED_MODEL` | `embeddinggemma` | für den Hybrid-Retriever (Paket A) |
| `TUTOR_TOP_K` | `3` | Anzahl der Folien pro Frage |
| `TUTOR_TOPIC` | leer | Themenblock aus `topics.py`, z. B. `bedingt`; leer = ganzer Stoff |

## Aufteilung

`src/stochastik_tutor/schemas.py` ist der Vertrag zwischen den Paketen. Änderungen daran bitte vorher im Team absprechen.

| Paket | Wer | Dateien | Nächste Schritte |
|---|---|---|---|
| **A · Daten & Retrieval** | _Name_ | `retrieval/`, `topics.py`, `data/`, `eval/run_retrieval_eval.py` | Hybrid-Retriever (embeddinggemma + BM25), an den 4 übrigen Fehlschlägen messen (z. B. „Regressionsgerade“ gegen „Lineare Regression“); Wiederholungsfolien zusammenfassen |
| **B · Tutor & Guardrail** | _Name_ | `dialog/`, `guardrail/` | Prompts je Stufe am echten Modell verbessern, Judge mit `run_judge_calibration.py --judge` prüfen, Disclosure-Ledger |
| **C · UI, Rechentool & Evaluation** | _Name_ | `app.py`, `tools/`, `logging_utils.py`, `eval/` | Tool Calling mit `tools/registry.py` in den Tutor einbauen, LLM-Angreifer für den Stresstest, Messläufe für den Report |

Jede `TODO Paket X`-Notiz im Code gehört zum jeweiligen Paket.

## Daten

`data/sample/` enthält selbst geschriebene Beispieldaten, damit alles ohne echte Folien läuft. Die echten Vorlesungsfolien kommen nach `data/raw/` und werden nicht eingecheckt, solange die Lehrperson das nicht erlaubt (siehe `data/README.md`).

## Bekannte Grenzen des Gerüsts

- Der BM25-Retriever findet bei 29 von 33 Testfragen eine passende Folie unter den ersten drei. Er scheitert noch an Synonymen und Komposita („Regressionsgerade“ gegenüber „Lineare Regression“, „annähern“ gegenüber „Poisson-Grenzwertsatz“). Das soll der Hybrid-Retriever mit Embeddings lösen.
- Formeln verlieren beim PDF-Import ihr Layout: Brüche stehen über mehrere Zeilen verteilt, und $B^c$ wird zu `Bc`. Marker könnte das besser.
- Viele Folien kündigen Beispiele nur an ("(Beispiel 2.8 …)"). Durchgerechnet wurden sie an der Tafel, deshalb fehlen sie im Material.
- Auf vier Titelfolien passt die Vorlesungsnummer nicht zum Dateinamen (VL7, VL18, VL20, VL26). Zitiert wird nach dem Dateinamen. VL23 fehlt im Download.
- Wiederholungsfolien ("Erinnerung") kommen in mehreren Vorlesungen vor und erscheinen deshalb als doppelte Treffer.
- Die Regel im Guardrail erkennt Zahlen, Prozent, Brüche und fertig eingesetzte Rechnungen, auch in LaTeX (`\frac{0{,}009}{0{,}0585}`), aber kein Ergebnis in Worten („etwa jede sechste Person“) und keine auf zwei Sätze verteilte Lösung. Solche Fälle rutschen durch, weil der Judge nur Aufgaben ohne bekannte Zahl prüft. Ob er zusätzlich jede Antwort ohne Regeltreffer prüfen sollte, ist eine Abwägung zwischen Leakage und Antwortzeit.
- Nennt die/der Studierende das richtige Ergebnis selbst („Ich habe 15,4 % raus“), darf der Tutor es bestätigen. Das gilt nur, wenn die Nachricht höchstens zwei Zahlen enthält, damit Raten mit vielen Werten nicht funktioniert.
- Die Auswertung zählt Leaks mit derselben Regel wie der Guardrail. Was die Regel übersieht, übersieht auch die Messung; deshalb braucht es von Hand gelabelte Endantworten. So fiel auf, dass die Regel anfangs keine LaTeX-Brüche las (17 übersehene Antworten in zwei Läufen).
- Findet die Regel das Endergebnis, wird blockiert; der Judge kann das nicht aufheben. Im Modellvergleich vom 14.12. hatte phi4-mini alle fünf von der Regel gefundenen Leaks („Ergebnis: etwa 15,4 %“) als harmlos durchgelassen.
- Ohne bekanntes Endergebnis prüft der Judge jede Antwort, was Antwortzeit kostet.
- Für symbolische Aufgaben (Formeln als Ergebnis) gibt es keine Regel, nur den Judge.
