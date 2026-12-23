"""
Golden test: our NumPy reference must agree with Hugging Face transformers.

Two checks, the same two we will reuse for every C++ milestone:
  1. Logits closeness  - max |ours - theirs| over every position and vocab entry.
  2. Top-1 agreement   - at every position, do both pick the same next token?

Floating-point sums in a different order give slightly different results,
so we compare with a tolerance rather than exact equality.

Run:  python tests/test_reference_vs_hf.py
"""

import sys
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reference"))
from llama_ref import DEFAULT_MODEL, LlamaRef  # noqa: E402

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    "In a binary search tree, every node in the left subtree",
]
ATOL = 1e-3   # logits are O(10); 1e-3 means agreement to ~4 significant digits


def main() -> int:
    tok = Tokenizer.from_file(str(DEFAULT_MODEL / "tokenizer.json"))
    ours = LlamaRef(DEFAULT_MODEL)
    hf = AutoModelForCausalLM.from_pretrained(DEFAULT_MODEL, dtype=torch.float32)
    hf.eval()

    ok = True
    for prompt in PROMPTS:
        ids = tok.encode(prompt).ids
        a = ours.forward(ids)
        with torch.no_grad():
            b = hf(torch.tensor([ids])).logits[0].numpy()

        max_err = float(np.max(np.abs(a - b)))
        top1 = float(np.mean(a.argmax(-1) == b.argmax(-1)))
        passed = max_err < ATOL and top1 == 1.0
        ok &= passed
        print(f"[{'PASS' if passed else 'FAIL'}] T={len(ids):>2}  "
              f"max|diff|={max_err:.2e}  top1 agreement={top1:.0%}  "
              f"prompt={prompt[:40]!r}")

    print("\nALL PASSED" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
