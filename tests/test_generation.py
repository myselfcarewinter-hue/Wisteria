"""
End-to-end test for Milestone 3, through the wisteria-run command line:
  * greedy decoding with the KV cache == without it == the NumPy reference
  * sampling is reproducible from its seed
  * bad options and context overflow are handled

Run:  cmake --build build && python tests/test_generation.py
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reference"))
from llama_ref import DEFAULT_MODEL, LlamaRef  # noqa: E402

EXE = ROOT / os.environ.get("WISTERIA_BUILD", "build") / ("wisteria-run.exe" if sys.platform == "win32" else "wisteria-run")
GGUF = ROOT / "models" / "smollm2-135m-f32.gguf"
IDS = [504, 3575, 282, 4649, 314]   # "The capital of France is"
N = 12

failures = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global failures
    failures += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"\n    {detail}" if not ok else ""))


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([str(EXE), str(GGUF), *args], capture_output=True, text=True, encoding="utf-8")


def generate(ids: list[int], n: int, *args: str) -> list[int]:
    p = run("--tokens", ",".join(map(str, ids)), "--generate", str(n), *args)
    if p.returncode != 0:
        return [-1]   # reported as a mismatch by the caller
    return [int(t) for t in p.stdout.strip().split(",")]


def main() -> int:
    ref = LlamaRef(DEFAULT_MODEL)
    want = list(IDS)
    for _ in range(N):
        want.append(int(ref.forward(want)[-1].argmax()))

    cached, uncached = generate(IDS, N), generate(IDS, N, "--no-cache")
    check("greedy with cache matches the NumPy reference", cached == want, f"{cached} vs {want}")
    check("greedy without cache matches the NumPy reference", uncached == want, f"{uncached} vs {want}")

    opts = ("--temp", "0.8", "--top-k", "40", "--top-p", "0.95")
    a, b, c = (generate(IDS, N, *opts, "--seed", s) for s in ("1", "1", "2"))
    check("same seed gives the same tokens", len(a) == len(IDS) + N and a == b, f"{a} vs {b}")
    check("different seeds give different tokens", a != c, f"both {a}")
    d = generate(IDS, N, *opts, "--seed", "1", "--no-cache")
    check("sampling is the same with and without the cache", a == d, f"{a} vs {d}")

    for bad in (["--temp", "-1"], ["--top-p", "0"], ["--top-k", "-5"], ["--temp", "hot"], ["--seed", "-1"], ["--seed"]):
        p = run("--tokens", "1", "--generate", "1", *bad)
        check(f"rejects {' '.join(bad)}", p.returncode in (1, 2) and p.stderr != "", f"exit code {p.returncode}")

    p = run("--tokens", ",".join(["1"] * 8193), "--generate", "1")
    check("rejects a prompt longer than the context", p.returncode == 1 and "context" in p.stderr, p.stderr)

    # Interactive mode, driven through a pipe. Prompts and messages go to stderr,
    # so stdout holds exactly the generated text.
    def chat(*lines: str) -> subprocess.CompletedProcess:
        return subprocess.run([str(EXE), str(GGUF), "--interactive", "--generate", "8"], input="\n".join(lines) + "\n",
                              capture_output=True, text=True, encoding="utf-8")

    one = chat("The capital of France is", "/quit")
    check("interactive: answers a line", one.returncode == 0 and len(one.stdout.strip()) > 5, one.stderr)
    again = chat("The capital of France is", "/reset", "The capital of France is")   # ends at end of input
    check("interactive: /reset forgets the conversation", again.returncode == 0 and again.stdout == one.stdout * 2,
          repr(again.stdout))
    two = chat("The capital of France is", "The capital of France is", "/stats")
    # 5 prompt + 8 generated + 6 (newline and prompt) + 8 generated. That a second
    # turn gives the RIGHT text is checked in test_session.cpp.
    check("interactive: turns share context, and /stats reports it",
          two.returncode == 0 and "context: 27 of 2048 tokens used" in two.stderr, two.stderr[-200:])
    full = subprocess.run([str(EXE), str(GGUF), "--interactive", "--generate", "3", "--ctx", "6"], capture_output=True,
                          input="The capital of France is\nand\n/reset\nand\n", text=True, encoding="utf-8")
    check("interactive: a full context is explained, and /reset recovers",
          full.returncode == 0 and "no longer fits in the context (6 tokens). Use /reset" in full.stderr
          and len(full.stdout.splitlines()) >= 2, full.stderr[-300:] + repr(full.stdout))
    bad = chat("/dance", "/quit")
    check("interactive: unknown command is explained", bad.returncode == 0 and bad.stdout == "" and "/reset" in bad.stderr,
          bad.stderr[-200:])
    h = subprocess.run([str(EXE), "--help"], capture_output=True, text=True)
    check("--help prints usage and succeeds", h.returncode == 0 and "--interactive" in h.stdout, h.stderr)

    print("\nALL PASSED" if not failures else f"\n{failures} CHECK(S) FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
