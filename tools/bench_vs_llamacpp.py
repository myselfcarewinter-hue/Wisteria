"""
Benchmark Wisteria against llama.cpp on the same GGUF files.

    python tools/bench_vs_llamacpp.py path/to/llama-bench[.exe] [--threads 1 4 8] [--rounds 3]

The two engines alternate, round by round, so heat, battery throttling or
background work hits both alike. The table shows the median over rounds, and
"spread" = max/min over rounds for the less stable engine. A row with a spread
above about 1.3 means the machine changed speed: do not trust it.
"""

import os
import argparse
import ctypes
import json
import statistics as st
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / os.environ.get("WISTERIA_BUILD", "build") / ("wisteria-bench" + (".exe" if sys.platform == "win32" else ""))


def disable_power_throttling(p: subprocess.Popen) -> None:
    """Windows 11 may run console programs in "Efficiency Mode" on the slow
    E-cores. Wisteria opts out by itself; llama-bench does not do so completely,
    and lost up to 10x here. Opt BOTH out from outside, or the comparison is
    worthless."""
    if sys.platform != "win32":
        return

    class State(ctypes.Structure):   # PROCESS_POWER_THROTTLING_STATE
        _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]

    s = State(1, 1, 0)   # control EXECUTION_SPEED, and turn it off
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    if not k32.SetProcessInformation(ctypes.c_void_p(int(p._handle)), 4, ctypes.byref(s), ctypes.sizeof(s)):
        sys.exit(f"SetProcessInformation failed: {ctypes.get_last_error()}")


def on_battery() -> bool:
    """Laptops slow down on battery, and a loose charger is easy to miss."""
    if sys.platform != "win32":
        return False
    status = (ctypes.c_ubyte * 12)()   # SYSTEM_POWER_STATUS; byte 0 is ACLineStatus, 0 = offline
    return bool(ctypes.windll.kernel32.GetSystemPowerStatus(status)) and status[0] == 0


def run(cmd: list) -> str:
    p = subprocess.Popen(list(map(str, cmd)), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         encoding="utf-8")
    disable_power_throttling(p)
    out, err = p.communicate()
    if p.returncode:
        sys.exit(err)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("llama_bench", type=Path)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument("--types", nargs="+", default=["f32", "q8_0", "q4_0"])
    ap.add_argument("--model", type=Path, help="a GGUF file to use instead of SmolLM2 and --types")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--pp", type=int, default=128)
    ap.add_argument("--tg", type=int, default=64)
    a = ap.parse_args()
    if a.model:
        a.types = ["model"]

    res: dict = {}
    battery_runs = runs = 0
    for _ in range(a.rounds):
        for q in a.types:
            model = a.model or ROOT / "models" / f"smollm2-135m-{q}.gguf"
            for t in a.threads:
                ours = run([BENCH, model, "--pp", a.pp, "--tg", a.tg, "--reps", 1, "--threads", t]).split()
                res.setdefault((q, t, "ours"), []).append([float(x) for x in ours])
                # llama-bench does its own warm-up run before each test.
                out = run([a.llama_bench, "-m", model, "-p", a.pp, "-n", a.tg, "-r", 1, "-t", t, "-o", "jsonl"])
                runs += 1
                battery_runs += on_battery()
                rows = [json.loads(line) for line in out.splitlines() if line.startswith("{")]
                speed = {("pp" if r["n_prompt"] else "tg"): r["avg_ts"] for r in rows}
                res.setdefault((q, t, "llama"), []).append([speed["pp"], speed["tg"]])

    print(f"{'':<14}| {'prompt processing, tok/s':^36} | {'generation, tok/s':^36}")
    print(f"{'type  threads':<14}| {'Wisteria':>9} {'llama.cpp':>10} {'ratio':>8} {'spread':>6} | {'Wisteria':>9} {'llama.cpp':>10} {'ratio':>8} {'spread':>6}")
    for q in a.types:
        for t in a.threads:
            line = f"{q:<6}{t:>4}    "
            for i in (0, 1):
                w, l = (st.median(r[i] for r in res[(q, t, who)]) for who in ("ours", "llama"))
                spread = max(max(v) / min(v) for who in ("ours", "llama") for v in [[r[i] for r in res[(q, t, who)]]])
                line += f"| {w:>9.1f} {l:>10.1f} {w / l:>8.0%} {spread:>6.2f} "
            print(line)
    if battery_runs:
        print(f"WARNING: {battery_runs} of {runs} comparisons ran on battery")


if __name__ == "__main__":
    main()
