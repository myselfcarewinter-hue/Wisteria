"""
Compare quantized models: size, decode speed and perplexity.

    python tools/eval_quant.py text.txt model1.gguf model2.gguf ... [--chunks 16] [--threads 6]

The first model is the baseline. Every model scores the SAME tokens, so the
difference is computed per token and averaged; that is far less noisy than
comparing two separate perplexities. The +- is one standard error over chunks.
"""

import os
import argparse
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

BUILD = Path(__file__).resolve().parent.parent / os.environ.get("WISTERIA_BUILD", "build")
EXT = ".exe" if sys.platform == "win32" else ""


def tool(name: str, *args) -> str:
    p = subprocess.run([str(BUILD / f"wisteria-{name}{EXT}"), *map(str, args)], capture_output=True, text=True,
                       encoding="utf-8")
    if p.returncode:
        sys.exit(p.stderr)
    return p.stderr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("text", type=Path)
    ap.add_argument("models", type=Path, nargs="+")
    ap.add_argument("--chunks", type=int, default=16)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()

    # Speed first, one process at a time, interleaved so that slow drifts of
    # the machine (heat, background work) hit every model equally.
    speed: dict[Path, list[float]] = {m: [] for m in a.models}
    for rep in range(4):
        for m in a.models:
            err = tool("run", m, "--tokens", "504,3575,282,4649,314", "--generate", 33)
            if rep:   # round 0 is warm-up
                speed[m].append(float(re.search(r"decode:.*\(([\d.]+) tok/s", err)[1]))

    base = None
    print(f"{'model':<34}{'MB':>7}{'tok/s':>8}{'perplexity':>12}   change in mean NLL")
    with tempfile.TemporaryDirectory() as td:
        for m in a.models:
            out = Path(td) / "nll.bin"
            tool("perplexity", m, a.text, "--chunks", a.chunks, "--threads", a.threads, "--nll", out)
            nll = np.fromfile(out)
            chunks = nll.reshape(-1, 127).mean(1)   # ctx 256: 127 scored tokens per chunk
            base = chunks if base is None else base
            d = chunks - base
            se = d.std(ddof=1) / len(d) ** 0.5 if len(d) > 1 else float("nan")
            print(f"{m.name:<34}{m.stat().st_size / 1e6:>7.1f}{statistics.median(speed[m]):>8.2f}"
                  f"{np.exp(nll.mean()):>12.3f}   {d.mean():+.4f} +- {se:.4f}  ({np.expm1(d.mean()):+.1%} perplexity)")


if __name__ == "__main__":
    main()
