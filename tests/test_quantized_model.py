"""
Golden tests for Milestone 4:
  A. our Q8_0 file is byte-for-byte the file llama.cpp's converter writes
  B. our Q4_0 tensors are byte-for-byte what gguf-py's quantizer produces
  C. the engine running quantized weights agrees with the NumPy reference
     given the same rounding of weights AND of activations (int8 per block)
  D. wisteria-perplexity agrees with a perplexity computed in NumPy
  E. bad requests are rejected

Run:  cmake --build build && python tests/test_quantized_model.py
"""

import os
import filecmp
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType as QT
from gguf import GGUFReader, quants

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reference"))
import llama_ref  # noqa: E402
from llama_ref import DEFAULT_MODEL, LlamaRef  # noqa: E402

EXT = ".exe" if sys.platform == "win32" else ""
BUILD, MODELS = ROOT / os.environ.get("WISTERIA_BUILD", "build"), ROOT / "models"
F32, Q8 = MODELS / "smollm2-135m-f32.gguf", MODELS / "smollm2-135m-q8_0.gguf"
IDS = [504, 3575, 282, 4649, 314, 260, 1343, 28, 284, 357, 506, 253]
TEXT = ("A binary search tree keeps its keys in sorted order, so that lookup, insertion and removal can skip about "
        "half of the remaining tree at every step. If the tree becomes unbalanced the operations slow down to linear "
        "time, which is why self-balancing variants such as red-black trees are used in practice.\n") * 2
failures = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global failures
    failures += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)


def tool(name: str, *args) -> subprocess.CompletedProcess:
    exe = BUILD / f"wisteria-{name}{EXT}"
    if not exe.exists():
        return subprocess.CompletedProcess([], 127, "", f"{exe} is missing")
    return subprocess.run([str(exe), *map(str, args)], capture_output=True, text=True, encoding="utf-8")


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    x -= x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def round_activations(x: np.ndarray) -> np.ndarray:
    """What the engine does to every matmul input: int8 per block of 32."""
    b = x.reshape(-1, 32)
    d = np.abs(b).max(1, keepdims=True) / np.float32(127)
    inv = np.divide(1, d, out=np.zeros_like(d), where=d != 0)
    q = np.sign(b) * np.floor(np.abs(b * inv) + np.float32(0.5))   # round half away from zero
    return (q * d).reshape(x.shape).astype(np.float32)


def quantized_forward(ref: LlamaRef, ids: list[int]) -> np.ndarray:
    exact = llama_ref.linear
    llama_ref.linear = lambda x, w: exact(round_activations(x), w)
    try:
        return ref.forward(ids)
    finally:
        llama_ref.linear = exact


def dequantized_reference(qtype: QT, embd_qtype: QT) -> LlamaRef:
    # Working on the un-permuted Hugging Face weights is fine: the converter
    # permutes whole ROWS of Q/K, while quantization blocks live inside a row.
    ref = LlamaRef(DEFAULT_MODEL)
    for name, w in ref.w.items():
        if w.ndim == 2:
            t = embd_qtype if "embed" in name else qtype
            ref.w[name] = quants.dequantize(quants.quantize(w, t), t).astype(np.float32)
    return ref


# Why KL < 0.05 and not a tiny tolerance: rounding is discontinuous. A 1e-7
# difference in float summation order flips values that sit on a rounding
# boundary, and 30 layers amplify that. Nudging the embeddings of THIS oracle by
# 1e-7 already moves its own logits by up to 0.9 (KL 7e-3); without activation
# rounding the same nudge moves them by 3e-5. The exact kernel arithmetic is
# pinned down in test_quant.cpp instead.
def check_logits(label: str, model: Path, ref: LlamaRef, tmp: Path) -> None:
    out = tmp / "logits.bin"
    p = tool("run", model, "--tokens", ",".join(map(str, IDS)), "--logits", out)
    if p.returncode != 0:
        return check(f"{label}: logits agree with the quantized reference", False, p.stderr.strip())
    a = log_softmax(np.fromfile(out, np.float32).reshape(len(IDS), -1))
    b = log_softmax(quantized_forward(ref, IDS))
    kl = float((np.exp(b) * (b - a)).sum(-1).max())
    top1 = float((a.argmax(-1) == b.argmax(-1)).mean())
    check(f"{label}: logits agree with the quantized reference", kl < 0.05, f"worst KL {kl:.1e}, top-1 {top1:.0%}")


def main() -> int:
    src = {t.name: t for t in GGUFReader(F32).tensors}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        tmp = Path(td)

        out = tmp / "q8.gguf"
        p = tool("quantize", F32, out, "q8_0")
        check("A. Q8_0 file is identical to llama.cpp's converter output",
              p.returncode == 0 and filecmp.cmp(out, Q8, shallow=False), p.stderr.strip()[-200:])

        # Default q4_0 keeps the (tied) embedding at Q8_0, like llama-quantize.
        for label, extra, embd in (("q4_0", [], QT.Q8_0), ("q4_0 --embd q4_0", ["--embd", "q4_0"], QT.Q4_0)):
            out = tmp / f"q4_{embd.name}.gguf"
            p = tool("quantize", F32, out, "q4_0", *extra)
            if p.returncode != 0:
                check(f"B. {label} tensors identical to gguf-py", False, p.stderr.strip())
                continue
            r = GGUFReader(out)
            bad = []
            for t in r.tensors:
                want_type = QT.F32 if len(t.shape) == 1 else embd if t.name == "token_embd.weight" else QT.Q4_0
                want = quants.quantize(np.asarray(src[t.name].data), want_type)
                if t.tensor_type != want_type or t.data.tobytes() != want.tobytes():
                    bad.append(t.name)
            check(f"B. {label} tensors identical to gguf-py", not bad and len(r.tensors) == len(src), " ".join(bad[:3]))
            check(f"B. {label} file_type is Q4_0", r.fields["general.file_type"].contents() == 2)
            check_logits(f"C. {label}", out, dequantized_reference(QT.Q4_0, embd), tmp)
            del r, t   # unmap, so Windows can delete the file

        check_logits("C. q8_0", Q8, dequantized_reference(QT.Q8_0, QT.Q8_0), tmp)

        # D. llama.cpp's convention: split into chunks, score only the second half.
        from tokenizers import Tokenizer
        ids = Tokenizer.from_file(str(DEFAULT_MODEL / "tokenizer.json")).encode(TEXT).ids
        n = 32
        ref, nll = LlamaRef(DEFAULT_MODEL), []
        for c in range(len(ids) // n):
            chunk = ids[c * n:(c + 1) * n]
            lp = log_softmax(ref.forward(chunk))
            nll += [-lp[j, chunk[j + 1]] for j in range(n // 2, n - 1)]
        want = float(np.exp(np.mean(nll)))
        text, nll_file = tmp / "text.txt", tmp / "nll.bin"
        text.write_text(TEXT, encoding="utf-8", newline="\n")
        for threads in (1, 3):
            p = tool("perplexity", F32, text, "--ctx", n, "--threads", threads, "--nll", nll_file)
            ok = p.returncode == 0 and np.allclose(np.fromfile(nll_file, np.float64), nll, atol=1e-3)
            ok = ok and abs(float(p.stdout.split()[-1]) - want) < 0.01
            check(f"D. perplexity matches NumPy ({threads} thread(s))", ok, f"want {want:.4f}, got {(p.stdout or p.stderr).strip()}")

        # E.
        for name, args in {
            "unknown type": ("quantize", F32, tmp / "x.gguf", "q3_7"),
            "already quantized input": ("quantize", Q8, tmp / "x.gguf", "q4_0"),
            "text too short": ("perplexity", F32, text, "--ctx", 4096),
        }.items():
            p = tool(*args)
            check(f"E. rejects {name}", p.returncode in (1, 2) and "error" in p.stderr, p.stderr.strip()[:100])
        check("E. failed runs leave no output file", not list(tmp.glob("x.gguf*")))

    print("\nALL PASSED" if not failures else f"\n{failures} CHECK(S) FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
