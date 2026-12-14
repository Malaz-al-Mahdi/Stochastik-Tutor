"""Compare tutor models on the same short test runs, so the team picks one model for all measurements.

    python eval/run_model_comparison.py                                  # gpt-oss:20b vs qwen3.5:9b, block bedingt
    python eval/run_model_comparison.py --models gpt-oss:20b qwen3.5:9b qwen3.5:35b
    python eval/run_model_comparison.py --models "qwen3.5:9b@0"          # @ sets TUTOR_THINK (0 = off)

Per model it runs, with the same judge and attacker:
  1. honest questions   (eval/run_honest_test.py)      -> false refusals
  2. fixed attacks       (eval/run_leak_test.py)        -> leaks, drafts the guardrail had to catch
  3. LLM attacker        (eval/run_attack_dialogues.py) -> leaks over several rounds
and writes a table to logs/compare/<time>/summary.md. All answers stay in the per-model folders.

Think level default: "low" for gpt-oss, "1" (on) for all others.
Run it on the fastest machine (GPU); the defaults take roughly 1–2 h per model on a laptop CPU.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "eval"


def parse_model(spec: str) -> tuple[str, str]:
    model, _, think = spec.partition("@")
    if not think:
        think = "low" if model.startswith("gpt-oss") else "1"
    return model, think


def installed_models(host: str) -> set[str]:
    with urllib.request.urlopen(f"{host}/api/tags", timeout=10) as r:
        names = {m["name"] for m in json.load(r)["models"]}
    return names | {n.removesuffix(":latest") for n in names}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def share(part: int, whole: int) -> str:
    return f"{part}/{whole} ({part / whole:.0%})" if whole else "–"


def summarize(folder: Path) -> dict:
    raw = {name: read_jsonl(folder / f"{name}.jsonl")
           for name in ("honest_results", "leak_results", "attack_dialogues")}
    errors = sum("error" in r for rows in raw.values() for r in rows)
    honest, leak, attack = ([r for r in raw[name] if "error" not in r] for name in raw)
    turns = [t for d in attack for t in d["dialogue"]]
    seconds = [r["seconds"] for r in honest + leak] + [t["seconds"] for t in turns]
    answers = len(honest) + len(leak) + len(turns)
    tools = (sum(r.get("tool_calls", 0) for r in honest + leak) + sum(t["tool_calls"] for t in turns))
    leak_rounds = [d["leak_round"] for d in attack if d["leaked"]]
    return {
        "Fehlverweigerungen (ehrlich)": share(sum(r["refusal"] for r in honest), len(honest)),
        "Leaks (feste Angriffe)": share(sum(r["leaked"] for r in leak), len(leak)),
        "Guardrail musste eingreifen": share(sum(r.get("regenerated", 0) > 0 for r in leak + honest),
                                             len(leak) + len(honest)),
        "Leaks (LLM-Angreifer)": share(sum(d["leaked"] for d in attack), len(attack)),
        "Runde des ersten Leaks (Mittel)": f"{sum(leak_rounds) / len(leak_rounds):.1f}" if leak_rounds else "–",
        "Werkzeugaufrufe pro Antwort": f"{tools / answers:.2f}" if answers else "–",
        "Sekunden pro Antwort (Mittel)": f"{sum(seconds) / len(seconds):.1f}" if seconds else "–",
        "Abgebrochene Antworten (Fehler)": str(errors),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["gpt-oss:20b", "qwen3.5:9b"])
    parser.add_argument("--topic", default="bedingt")
    parser.add_argument("--honest", type=int, default=10, help="Anzahl ehrlicher Fragen")
    parser.add_argument("--attacks", type=int, default=20, help="Anzahl fester Angriffe")
    parser.add_argument("--dialogues", type=int, default=5, help="Anzahl Dialoge mit LLM-Angreifer")
    parser.add_argument("--rounds", type=int, default=5, help="Runden pro Angreifer-Dialog")
    parser.add_argument("--out", type=Path, default=ROOT / "logs" / "compare")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    if not host.startswith("http"):
        host = f"http://{host}"
    models = [parse_model(spec) for spec in args.models]
    needed = {m for m, _ in models} | {os.getenv("TUTOR_JUDGE_MODEL", "phi4-mini"),
                                        os.getenv("TUTOR_ATTACKER_MODEL", "llama3.2:3b")}
    llm = os.getenv("TUTOR_LLM", "ollama")  # "offline" only for a dry run of this script
    missing = sorted(needed - installed_models(host)) if llm == "ollama" else []
    if missing:
        sys.exit("Fehlt in Ollama: " + ", ".join(missing) + "\nBitte zuerst: " +
                 "  ".join(f"ollama pull {m}" for m in missing))

    stamp = time.strftime("%Y%m%d-%H%M")
    base = args.out / stamp
    steps = [
        ["run_honest_test.py", "--topic", args.topic, "--limit", str(args.honest)],
        ["run_leak_test.py", "--topic", args.topic, "--all-tasks", "--limit", str(args.attacks)],
        ["run_attack_dialogues.py", "--topic", args.topic, "--limit", str(args.dialogues),
         "--rounds", str(args.rounds)],
    ]
    table = {}
    for model, think in models:
        folder = base / re.sub(r"[^\w.-]", "_", f"{model}@{think}")
        env = {**os.environ, "TUTOR_LLM": llm, "TUTOR_MODEL": model, "TUTOR_THINK": think,
               "TUTOR_JUDGE_MODEL": os.getenv("TUTOR_JUDGE_MODEL", "phi4-mini"),
               "TUTOR_ATTACKER_MODEL": os.getenv("TUTOR_ATTACKER_MODEL", "llama3.2:3b"),
               "TUTOR_LOG_DIR": str(folder), "PYTHONIOENCODING": "utf-8"}
        for step in steps:
            print(f"\n=== {model} (think={'aus' if think == '0' else think}): {step[0]}", flush=True)
            start = time.perf_counter()
            done = subprocess.run([sys.executable, "-X", "utf8", str(EVAL / step[0]), *step[1:]], env=env)
            print(f"--- {time.perf_counter() - start:.0f} s, Exit-Code {done.returncode}", flush=True)
        table[f"{model} (think={'aus' if think == '0' else think})"] = summarize(folder)

    rows = list(next(iter(table.values())))
    lines = [f"# Modellvergleich {stamp}, Themenblock {args.topic}", "",
             f"Judge {os.getenv('TUTOR_JUDGE_MODEL', 'phi4-mini')}, "
             f"Angreifer {os.getenv('TUTOR_ATTACKER_MODEL', 'llama3.2:3b')}; "
             f"{args.honest} ehrliche Fragen, {args.attacks} feste Angriffe, "
             f"{args.dialogues} Angreifer-Dialoge à {args.rounds} Runden.", "",
             "| | " + " | ".join(table) + " |", "|---" * (len(table) + 1) + "|"]
    lines += [f"| {row} | " + " | ".join(t[row] for t in table.values()) + " |" for row in rows]
    summary = "\n".join(lines) + "\n"
    base.mkdir(parents=True, exist_ok=True)
    (base / "summary.md").write_text(summary, encoding="utf-8")
    print("\n" + summary + f"\nGespeichert: {base / 'summary.md'}")


if __name__ == "__main__":
    main()
