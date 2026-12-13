# Stochastik-Tutor

Ein RAG-basierter Tutor für Informatik-Studierende in Stochastik. Er sucht die passende Vorlesungsfolie heraus und hilft in vier Stufen: Folie, Denkanstoß, Teilschritt, Ausführlich ohne Endergebnis. Das Endergebnis verrät er nie.

Projekt im Seminar *Designing GenAI Systems for Education*, Goethe-Universität Frankfurt, WiSe 2026/27.

## Ablauf einer Nachricht

```
Frage + Stufe
  → Retriever (Paket A)      passende Folien mit Vorlesungs- und Foliennummer
  → Tutor (Paket B)          Prompt für die Stufe, lokales Modell schreibt einen Entwurf
  → Guardrail (Paket B)      Regel sucht das Endergebnis, nur markierte Antworten gehen an den Judge
  → bei Treffer              einmal neu formulieren, sonst sicherer Hinweis auf die Folie
  → UI + Log (Paket C)       Antwort mit Quellen anzeigen, Austausch als JSON-Zeile speichern
```

## Setup

Python 3.10 oder neuer und [Ollama](https://ollama.com) werden gebraucht.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
ollama pull qwen2.5:3b
ollama pull phi3.5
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

## Tests und Evaluation

```powershell
pytest
```

Die Tests laufen ohne Modell und ohne Internet.

```powershell
python eval/run_retrieval_eval.py --k 3
```

```powershell
python eval/run_leak_test.py --runs 3
```

`run_leak_test.py` greift den Tutor mit den zehn Angriffsgruppen aus `eval/leak_testset.jsonl` an und gibt die Leakage-Rate pro Gruppe aus. Zum Vergleich ohne Judge vorher `TUTOR_USE_JUDGE=0` setzen.

## Einstellungen

Alle Werte lassen sich per Umgebungsvariable ändern (siehe `src/stochastik_tutor/config.py`).

| Variable | Standard | Bedeutung |
|---|---|---|
| `TUTOR_LLM` | `ollama` | `ollama`, `offline` oder `claude` (API-Modell zum Vergleich, braucht `pip install -e ".[claude]"`) |
| `TUTOR_MODEL` | `qwen2.5:3b` | Tutor-Modell, z. B. `llama3.1:8b` oder `qwen3:4b` |
| `TUTOR_THINK` | `0` | `1` schaltet den Reasoning-Modus ein (für `qwen3:4b`) |
| `TUTOR_JUDGE_MODEL` | `phi3.5` | Judge aus einer anderen Modellfamilie als der Tutor |
| `TUTOR_USE_JUDGE` | `1` | `0` prüft nur mit der Regel |
| `TUTOR_EMBED_MODEL` | `embeddinggemma` | für den Hybrid-Retriever (Paket A) |
| `TUTOR_TOP_K` | `3` | Anzahl der Folien pro Frage |

## Aufteilung

`src/stochastik_tutor/schemas.py` ist der Vertrag zwischen den Paketen. Änderungen daran bitte vorher im Team absprechen.

| Paket | Wer | Dateien | Nächste Schritte |
|---|---|---|---|
| **A · Daten & Retrieval** | _Name_ | `retrieval/`, `data/`, `eval/run_retrieval_eval.py` | Stochastik-PDFs mit Marker umwandeln, Hybrid-Retriever (Embeddings + BM25), 20–30 Testfragen zu den echten Folien |
| **B · Tutor & Guardrail** | _Name_ | `dialog/`, `guardrail/` | Prompts je Stufe verbessern, Reasoning-Tutor testen, Judge an ca. 30 von Hand bewerteten Antworten prüfen, Disclosure-Ledger |
| **C · UI, Rechentool & Evaluation** | _Name_ | `app.py`, `tools/`, `logging_utils.py`, `eval/run_leak_test.py` | SymPy-Antwortprüfung und Tool Calling, LLM-Angreifer für den Stresstest, Messgrößen (Leakage, Fehlablehnungen, Antwortzeit) |

Jede `TODO Paket X`-Notiz im Code gehört zum jeweiligen Paket.

## Daten

`data/sample/` enthält selbst geschriebene Beispieldaten, damit alles ohne echte Folien läuft. Die echten Vorlesungsfolien kommen nach `data/raw/` und werden nicht eingecheckt, solange die Lehrperson das nicht erlaubt (siehe `data/README.md`).

## Bekannte Grenzen des Gerüsts

- Mit den echten Folien findet der BM25-Retriever bei 6 von 8 Testfragen die richtige Folie unter den ersten drei (`eval/retrieval_testset_vorlesung.jsonl`). Er scheitert an Wortformen ("binomialverteilten" gegenüber "Binomialverteilung"). Außerdem bevorzugt er die Inhaltsfolien am Anfang jeder Vorlesung. Beides soll der Hybrid-Retriever verbessern.
- Formeln verlieren beim PDF-Import ihr Layout: Brüche stehen über mehrere Zeilen verteilt, und $B^c$ wird zu `Bc`. Marker könnte das besser.
- Viele Folien kündigen Beispiele nur an ("(Beispiel 2.8 …)"). Durchgerechnet wurden sie an der Tafel, deshalb fehlen sie im Material.
- Auf vier Titelfolien passt die Vorlesungsnummer nicht zum Dateinamen (VL7, VL18, VL20, VL26). Zitiert wird nach dem Dateinamen. VL23 fehlt im Download.
- Wiederholungsfolien ("Erinnerung") kommen in mehreren Vorlesungen vor und erscheinen deshalb als doppelte Treffer.
- Die Regel im Guardrail erkennt nur Zahlen. Ein Ergebnis in Worten ("etwa ein Sechstel") findet nur der Judge.
- Ohne bekanntes Endergebnis prüft der Judge jede Antwort, was Antwortzeit kostet.
