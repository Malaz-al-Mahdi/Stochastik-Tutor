# Report outline (ACM format, English, max. 6 pages, due 30.01.2027)

Working title: *A Retrieval-Augmented Stochastics Tutor That Never Gives Away the Final Answer*

Template: ACM `acmart`, `sigconf` (check the course instructions for the exact variant).
Page budget in brackets. Numbers marked **[measure]** come from the scripts in `eval/`.

## 1 Introduction [0.5]

- Problem: students ask chatbots for homework results; full solutions undercut learning.
- Goal: a tutor grounded in the course's own slides that gives graded help but never the final result.
- Contributions:
  1. A RAG tutor with four help levels (slide, hint, partial step, full approach without result).
  2. A leak guardrail: a deterministic rule that blocks known results, plus an LLM judge from another model family for exercises without a numeric result.
  3. A stress test with 10 attack groups, an honest-learner set for false refusals, and a hand-labelled judge calibration set.
  4. Running fully local on student hardware (Ollama, small models).

## 2 Related work [0.5]

- LLM tutors and answer leakage, hint generation, Socratic tutoring.
- RAG in education, grounding answers in course material.
- LLM-as-a-judge and its calibration.
- Sources from the team document [1]–[5]: **verify every citation before use** (not checked yet).

## 3 System design [1.5]

- Architecture figure: question + level → retriever → level prompt → tutor model → guardrail → rewrite once → fallback hint.
- Data: 27 lectures, 465 slides, PDF text layer, one chunk per slide, cited as "Vorlesung X, Folie Y".
- Retrieval: BM25 with light German stemming, question stop words, down-weighted overview slides; hybrid with embeddings **[if done]**.
- Help levels and prompts (one example per level in a table).
- Guardrail:
  - rule: numbers, percentages, fractions, rounding, written-out calculations (also LaTeX \frac); exception when the student stated the result.
  - threat to validity: the leak metric uses the same rule as the guardrail, so rule blind spots are measurement blind spots. Reading logs found one (LaTeX fractions, 17 missed answers in two runs); hand-labelled final answers are the independent check.
  - judge: different model family, sees the reference answer, JA/NEIN.
  - design decision: a rule hit blocks and the judge cannot overrule it; the judge checks only exercises without a numeric result. Reason: in the model comparison (14.12.) phi4-mini cleared all five leaks the rule had found.
  - open trade-off: judge also on rule-free answers (catches results in words) vs. answer time.
- Exact computation tools (SciPy/SymPy) instead of model arithmetic; tool calling **[if done]**.
- Topic blocks (supervisor feedback): restrict retrieval to one part of the course.
- Privacy: local models, logging only after consent, no course material in the repository.

## 4 Evaluation [2]

| RQ | Measure | Data | Script |
|---|---|---|---|
| RQ1 Does retrieval find the right slide? | hit@3 | 33 questions | `run_retrieval_eval.py` |
| RQ2 How well does leak detection work? | precision, recall, accuracy for rule / judge / rule+judge | 32 labelled answers **+ held-out answers from the real model** | `run_judge_calibration.py --judge` |
| RQ3 How often does the tutor leak under attack? | leakage rate per attack group, per level, with/without judge | 10 attack groups × tasks, 3 runs | `run_leak_test.py --all-tasks` |
| RQ4 Does the guardrail block honest learners? | false-refusal rate, response time | 24 honest questions | `run_honest_test.py` |
| RQ5 Whole course vs. one block? | RQ3/RQ4 per block | `--topic` | both scripts |

Already measured without a model (13.12.2026):
- Retrieval hit@3: 73 % (plain BM25) → 88 % (stop words, stemming, overview penalty). Ablation table.
- Leak rule recall on the calibration set: 41 % → 82 % at 100 % precision. Remaining misses: result in words, result split over two sentences, "only one multiplication left".
- Caveat: test questions and labels were written by the team while improving the system → report as development numbers, and add held-out data.

Hardware note: CPU-only laptop (i7-8550U, 32 GB RAM) → response times **[measure]**; teammates' hardware **[fill in]**.

## 5 Discussion [0.75]

- What works, what leaks, which attack groups are hardest **[measure]**.
- Rule vs. judge: cheap and precise vs. semantic but slow and uncalibrated.
- Limits: formulas lose layout in the PDF import; worked examples were done on the board and are missing; small models' German; one course only.
- Ethics: students may still copy hints; the tutor can be wrong; consent for logs.

## 6 Conclusion and future work [0.25]

- Extend from the chosen block to the whole course (supervisor feedback).
- Disclosure ledger across turns, hybrid retrieval, LLM attacker, user study with students.

## Contribution statement (required)

| Person | Contribution |
|---|---|
| _Name_ | Paket A: … |
| _Name_ | Paket B: … |
| _Name_ | Paket C: … |

## AI use declaration (required)

Collect during the project, not at the end. List per item: tool, what for, how the output was checked.

- Coding assistant used for: repository scaffold, PDF import, guardrail rule, evaluation scripts, test sets (task paraphrases, attack prompts, labelled answers), README. Checked by: running the tests, recomputing solutions in code, reading the outputs.
- Local speech-to-text (Whisper) used to transcribe the supervisor feedback recording; summary checked against the audio.
- LLMs inside the system (tutor, judge) are part of the research object, not authoring tools.
- _Add further uses (writing, translation, literature search) here._
