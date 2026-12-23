"""
Run every test in parallel and print one line per test.

    python tests/run_all.py            all tests
    python tests/run_all.py --build    build first

Set WISTERIA_BUILD to use another build folder than build/ (for example while a
program in build/ is running: Windows does not let us replace it then).

Do not run benchmarks at the same time: the tests keep several cores busy.
"""

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / os.environ.get("WISTERIA_BUILD", "build")
EXE = ".exe" if sys.platform == "win32" else ""
F32, Q8, Q4 = (ROOT / f"models/smollm2-135m-{t}.gguf" for t in ("f32", "q8_0", "q4_0"))


def cpp(name: str, *args) -> list:
    return [BUILD / f"test-{name}{EXE}", *args]


TESTS = {
    "sampler": cpp("sampler"),
    "lessons": cpp("lessons"),
    "model choice": cpp("model-choice"),
    "quant": cpp("quant", ROOT / "tests/data/kquant_golden.bin"),
    "kernels + threads": cpp("kernels"),
    "kv cache, F32": cpp("kv-cache", F32),
    "kv cache, Q8_0": cpp("kv-cache", Q8),
    "session": cpp("session", Q8),
    "speculative decoding": cpp("speculative", Q8, Q4),
    # slowest first, so the long ones do not start last
    **{name: [sys.executable, ROOT / "tests" / f"test_{file}.py"] for name, file in {
        "quantized model": "quantized_model",
        "command line": "generation",
        "qwen2 model": "qwen2",
        "chat server": "serve",
        "reference vs HF": "reference_vs_hf",
        "forward vs reference": "forward_vs_reference",
        "gguf parser": "gguf_parser",
        "tokenizer vs HF": "tokenizer_vs_hf",
    }.items()},
}


def run(item: tuple) -> bool:
    name, cmd = item
    t0 = time.perf_counter()
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": "2"}   # keep NumPy from taking every core
    try:
        p = subprocess.run(list(map(str, cmd)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                           encoding="utf-8", errors="replace", env=env, timeout=600)
        ok, out = p.returncode == 0, p.stdout
    except (OSError, subprocess.TimeoutExpired) as e:
        ok, out = False, str(e)
    text = f"[{'PASS' if ok else 'FAIL'}] {name:<22} {time.perf_counter() - t0:5.1f} s"
    if not ok:   # show the evidence only when it matters
        text += "\n" + "\n".join("      " + line for line in out.splitlines()[-25:])
    print(text, flush=True)
    return ok


def main() -> int:
    if "--build" in sys.argv:
        subprocess.run(["cmake", "-B", BUILD, "-G", "Ninja"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["cmake", "--build", BUILD], cwd=ROOT, check=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run, TESTS.items()))
    print(f"\n{sum(results)} of {len(results)} test programs passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
