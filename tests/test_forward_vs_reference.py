"""
Golden test for Milestone 2a: the C++ FP32 forward pass must match the NumPy
reference (which itself matches Hugging Face - see test_reference_vs_hf.py).

Note what is being compared: the C++ engine reads the GGUF file, whose Q/K
weights llama.cpp's converter PERMUTED, and applies RoPE to adjacent pairs.
The reference reads the original safetensors and uses "rotate_half". Equal
logits therefore also prove the permutation argument in model.cpp.

Run:  cmake --build build && python tests/test_forward_vs_reference.py
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reference"))
from llama_ref import DEFAULT_MODEL, LlamaRef  # noqa: E402

EXE = ROOT / os.environ.get("WISTERIA_BUILD", "build") / ("wisteria-run.exe" if sys.platform == "win32" else "wisteria-run")
GGUF = ROOT / "models" / "smollm2-135m-f32.gguf"

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    "In a binary search tree, every node in the left subtree",
    "A deadlock occurs when two or more processes are each waiting for a resource held by another, "
    "so none of them can proceed. The four Coffman conditions are",
]
ATOL = 2e-3


def cpp_logits(ids: list[int], vocab: int) -> np.ndarray:
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "logits.bin"
        proc = subprocess.run([str(EXE), str(GGUF), "--tokens", ",".join(map(str, ids)), "--logits", str(out)],
                              capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr)
        return np.fromfile(out, dtype=np.float32).reshape(len(ids), vocab)


def main() -> int:
    tok = Tokenizer.from_file(str(DEFAULT_MODEL / "tokenizer.json"))
    ref = LlamaRef(DEFAULT_MODEL)
    V = ref.cfg.vocab_size

    ok = True
    for prompt in PROMPTS:
        ids = tok.encode(prompt).ids
        a = cpp_logits(ids, V)
        b = ref.forward(ids)
        max_err = float(np.max(np.abs(a - b)))
        top1 = float(np.mean(a.argmax(-1) == b.argmax(-1)))
        passed = max_err < ATOL and top1 == 1.0
        ok &= passed
        print(f"[{'PASS' if passed else 'FAIL'}] T={len(ids):>2}  max|diff|={max_err:.2e}  "
              f"top1 agreement={top1:.0%}  prompt={prompt[:40]!r}")

    print("\nALL PASSED" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
