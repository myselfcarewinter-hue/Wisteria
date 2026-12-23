"""
Golden test for Milestone 2b: our C++ BPE tokenizer must produce EXACTLY the
same token ids as Hugging Face `tokenizers` - not "close", identical - on:

  1. hand-written edge cases (whitespace rules, contractions, digits in many
     scripts, special tokens, emoji, combining marks, bytes with no token...)
  2. real source code   (chunks of Python standard library files)
  3. real prose/markdown (chunks of llama.cpp's documentation)
  4. random Unicode fuzz (seeded, mixes scripts/whitespace/punctuation)

It also checks decode(encode(s)) == s wherever Hugging Face round-trips, and
that random INVALID UTF-8 never crashes the tokenizer.

Run:  cmake --build build && python tests/test_tokenizer_vs_hf.py
"""

import os
import itertools
import random
import struct
import subprocess
import sys
import sysconfig
import tempfile
import time
from pathlib import Path

from gguf import GGUFReader
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers

ROOT = Path(__file__).resolve().parent.parent
EXE = ROOT / os.environ.get("WISTERIA_BUILD", "build") / ("wisteria-tokenize.exe" if sys.platform == "win32" else "wisteria-tokenize")
GGUF = ROOT / "models" / "smollm2-135m-f32.gguf"
HF_TOKENIZER = ROOT / "models" / "SmolLM2-135M" / "tokenizer.json"
DOCS = ROOT.parent / "third_party" / "llama.cpp" / "docs"

EDGE_CASES = [
    "", " ", "  ", "\n", "\n\n", " \n ", "\t\t", "\r\n", "a\r\nb", "   leading", "trailing   ",
    "Hello world", "Hello  world", "Hello   world", "Hello\tworld", "Hello\n\nworld", "Hello \n world",
    "it's", "IT'S", "we'll they're I've you'd I'm don't", "'s", "''", "'''", "rock 'n' roll", " 's",
    "x.'s", "can't'nt", "o'clock",
    "2026", "3.14159", "1,000,000", "v2.0.1", "x=10;y=20", "  42", "a1b2c3",
    "٠١٢٣ ٤٥", "०१२३", "Ⅻ chapters", "x² + y³", "½ cup", "①②③",
    "नमस्ते दुनिया", "こんにちは世界", "你好，世界！", "مرحبا بالعالم", "Привет, мир!", "Ελληνικά",
    "café naïve résumé", "e\u0301", "\u00a0nbsp\u00a0", "ideographic\u3000space", "line\u2028sep",
    "zero\u200bwidth", "👋 hi 👩‍💻 dev 🇮🇳", "🙂🙂🙂", "math: ∀x∈ℝ, ∃y",
    "<|im_start|>user\nWhat is BFS?<|im_end|>\n<|im_start|>assistant\n",
    "<|im_start|><|im_end|>", "<|im_start", "<|endoftext|>tail", "x<file_sep>y",
    "def f(x):\n    return x * 2\n", "if (a && b) { return; }", "#include <vector>\n",
    "SELECT * FROM users WHERE id = 7;", "https://example.com/a?b=c&d=e", "C:\\Users\\name\\file.txt",
    "a" * 5000, "ab" * 1000, " " * 300, "\n" * 50, "!@#$%^&*()_+-=[]{}|;:,.<>?/~`",
    "control\x04byte", "\x01\x02\x03", "DEL\x7f", "mixed \x06 bytes \x1d here",
]

FUZZ_POOL = (
    list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    + list(" " * 10 + "\n\t\r") + list("'\"'.,;:!?()[]{}<>-_=+*/\\|@#$%^&~`")
    + list("éüñçßøåœ") + list("नमस्तेदुनिया०१२") + list("日本語中文한국어")
    + list("αβγδΔΩ") + list("привет") + list("٠١٢مرحبا") + list("½²Ⅻ①")
    + ["\u00a0", "\u3000", "\u2028", "\u200b", "\u0301", "👋", "👩‍💻", "🙂"]
    + ["'s", "'re", "'ll", "<|im_start|>", "<|im_end|>"]
)


def corpus() -> dict[str, list[str]]:
    rng = random.Random(1234)

    code = []
    stdlib = Path(sysconfig.get_paths()["stdlib"])
    files = sorted(stdlib.glob("*.py"))
    rng.shuffle(files)
    for f in files[:120]:
        lines = f.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
        for i in range(0, min(len(lines), 600), 20):
            code.append("".join(lines[i : i + 20]))

    prose = []
    for f in sorted(DOCS.rglob("*.md")):
        text = f.read_text(encoding="utf-8", errors="replace")
        prose += [text[i : i + 800] for i in range(0, len(text), 800)]

    fuzz = ["".join(rng.choice(FUZZ_POOL) for _ in range(rng.randint(1, 80))) for _ in range(3000)]
    return {"edge cases": EDGE_CASES, "python source": code, "markdown docs": prose, "unicode fuzz": fuzz}


QWEN_VOCAB = ROOT.parent / "third_party" / "llama.cpp" / "models" / "ggml-vocab-qwen2.gguf"


def qwen_tokenizer() -> Tokenizer:
    """Qwen2's tokenizer, built with Hugging Face `tokenizers` from the vocabulary llama.cpp ships for its own tests.
    Like llama.cpp, it leaves out the NFC normalization of the original (only matters for decomposed accents)."""
    fields = GGUFReader(QWEN_VOCAB).fields
    tokens, types = fields["tokenizer.ggml.tokens"].contents(), fields["tokenizer.ggml.token_type"].contents()
    merges = [tuple(m.split(" ")) for m in fields["tokenizer.ggml.merges"].contents()]
    tok = Tokenizer(models.BPE({t: i for i, t in enumerate(tokens)}, merges))
    pattern = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
               r"|\s*[\r\n]+|\s+(?!\S)|\s+")
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(pattern), "isolated"),
                                                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens([AddedToken(t, normalized=False) for t, y in zip(tokens, types) if y in (3, 4)])
    return tok


def run_cpp(records: list[bytes], gguf: Path = GGUF) -> tuple[list[tuple[list[int], bool]], str]:
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "batch.bin"
        path.write_bytes(b"".join(struct.pack("<I", len(r)) + r for r in records))
        proc = subprocess.run([str(EXE), str(gguf), "--batch", str(path)], capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.decode(errors="replace"))
    out = []
    for line in proc.stdout.decode().splitlines():
        ids, rt = line.split("\t")
        out.append(([int(x) for x in ids.split(",")] if ids else [], rt == "1"))
    return out, proc.stderr.decode().strip()


def main() -> int:
    failed = False
    total = 0
    tokenizers = [("smollm", Tokenizer.from_file(str(HF_TOKENIZER)), GGUF), ("qwen2", qwen_tokenizer(), QWEN_VOCAB)]
    for (which, hf, gguf), (name, texts) in itertools.product(tokenizers, corpus().items()):
        t0 = time.perf_counter()
        expected = [e.ids for e in hf.encode_batch(texts)]
        hf_sec = time.perf_counter() - t0
        got, stats = run_cpp([t.encode("utf-8") for t in texts], gguf)

        mismatches = [i for i, (exp, (ids, _)) in enumerate(zip(expected, got)) if exp != ids]
        rt_bad = [i for i, (exp, (_, rt)) in enumerate(zip(expected, got))
                  if rt != (hf.decode(exp, skip_special_tokens=False) == texts[i])]
        ok = not mismatches and not rt_bad and len(got) == len(texts)
        failed |= not ok
        total += len(texts)
        print(f"[{'PASS' if ok else 'FAIL'}] {which:<7}{name:<14} {len(texts):>5} strings, "
              f"{sum(map(len, expected)):>7} tokens   (ours: {stats.split('(')[-1].rstrip(')')})")
        for i in mismatches[:3]:
            print(f"      ids differ for {texts[i][:60]!r}\n        HF:   {expected[i][:20]}\n        ours: {got[i][0][:20]}")
        for i in rt_bad[:3]:
            print(f"      round-trip flag differs for {texts[i][:60]!r}")

    # Invalid UTF-8 must never crash (HF can't take it, so no id comparison).
    rng = random.Random(99)
    junk = [bytes(rng.randrange(256) for _ in range(rng.randint(1, 200))) for _ in range(2000)]
    junk += [b"\xc0\xaf", b"\xed\xa0\x80", b"\xf4\x90\x80\x80", b"\xe2\x82", b"\xff" * 50]
    try:
        got, _ = run_cpp(junk)
        ok = len(got) == len(junk)
    except RuntimeError as e:
        ok = False
        print(e)
    failed |= not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {'invalid UTF-8':<14} {len(junk):>5} random byte strings handled without crashing")

    print(f"\n{total} strings compared against Hugging Face")
    print("ALL PASSED" if not failed else "SOME CHECKS FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
