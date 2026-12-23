"""
How much does guessing ahead (--draft) help? Same questions with and without it, taking turns.
Greedy sampling, and the answers must be identical: guessing may only change the speed.

    python tools/bench_speculative.py ollama:qwen2.5-coder:7b [--draft lookup] [--rounds 3]
"""

import argparse
import os
import re
import statistics as st
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = ROOT / os.environ.get("WISTERIA_BUILD", "build") / ("wisteria-run.exe" if sys.platform == "win32" else "wisteria-run")
QUESTIONS = {
    "new code": "Write a Python class for a stack with push, pop and peek. Only the code.",
    "edit that code": "Show the whole class again, but rename it to Pile.",
    "new prose": "What is a deadlock? Answer in about 80 words.",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--draft", default="lookup")
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    speed: dict = {}
    answers, guesses = set(), []
    for _ in range(a.rounds):
        for draft in (None, a.draft):
            text = "".join(f"{q}\n/stats\n" for q in QUESTIONS.values())
            p = subprocess.run([EXE, a.model, "--chat", "--generate", "200", *(["--draft", draft] if draft else [])],
                               input=text, capture_output=True, text=True, encoding="utf-8")
            if p.returncode:
                sys.exit(p.stderr)
            answers.add(p.stdout)
            found = re.findall(r"decode: .*\(([\d.]+) tok/s\)", p.stderr)
            assert len(found) == len(QUESTIONS), p.stderr
            for q, s in zip(QUESTIONS, found):
                speed.setdefault((q, draft), []).append(float(s))
            if draft:
                guesses = re.findall(r"guesses: (\d+ of \d+) right", p.stderr)
    print(f"{'':<16}{'plain':>8}{'guessing':>10}{'ratio':>8}   each round, plain | guessing (tok/s)")
    for q in QUESTIONS:
        x, y = speed[q, None], speed[q, a.draft]
        print(f"{q:<16}{st.median(x):>8.1f}{st.median(y):>10.1f}{st.median(y) / st.median(x):>7.2f}x   {x} | {y}")
    print("right guesses:", ", ".join(guesses))
    print("answers identical:", len(answers) == 1)


if __name__ == "__main__":
    main()
