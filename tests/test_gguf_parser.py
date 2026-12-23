"""
Golden test for the C++ GGUF parser (Milestone 1).

Part A - agreement: for every .gguf in models/, our parser's view of the file
         (metadata, tensor names/types/shapes/offsets/sizes, and a checksum
         of each tensor's bytes) must match llama.cpp's own gguf-py reader.

Part B - robustness: corrupted files must be rejected with a clean error
         (exit code 1), never a crash. A parser that reads untrusted input
         without bounds checks is a security bug.

Run:  bash build.sh && python tests/test_gguf_parser.py
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from gguf import GGUFReader, GGUFValueType

ROOT = Path(__file__).resolve().parent.parent
EXE = ROOT / os.environ.get("WISTERIA_BUILD", "build") / ("wisteria-inspect.exe" if sys.platform == "win32" else "wisteria-inspect")

TYPE_NAMES = {
    GGUFValueType.UINT8: "u8", GGUFValueType.INT8: "i8", GGUFValueType.UINT16: "u16",
    GGUFValueType.INT16: "i16", GGUFValueType.UINT32: "u32", GGUFValueType.INT32: "i32",
    GGUFValueType.FLOAT32: "f32", GGUFValueType.BOOL: "bool", GGUFValueType.STRING: "str",
    GGUFValueType.ARRAY: "arr", GGUFValueType.UINT64: "u64", GGUFValueType.INT64: "i64",
    GGUFValueType.FLOAT64: "f64",
}


def fnv1a(data: bytes, h: int = 0xCBF29CE484222325) -> int:
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def run_inspect(path: Path) -> subprocess.CompletedProcess:
    return subprocess.run([str(EXE), str(path), "--dump"], capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


def check_agreement(path: Path) -> list[str]:
    errors: list[str] = []
    proc = run_inspect(path)
    if proc.returncode != 0:
        return [f"inspect failed: {proc.stderr.strip()}"]

    ours_kv, ours_tensors, header = {}, {}, {}
    for line in proc.stdout.splitlines():
        f = line.split("\t")
        if f[0] == "kv":
            ours_kv[f[1]] = f[2:]
        elif f[0] == "tensor":
            ours_tensors[f[1]] = f[2:]
        else:
            header[f[0]] = f[1]

    ref = GGUFReader(path)
    raw = path.read_bytes() if path.stat().st_size < 2**31 else None

    if int(header["data_offset"]) != ref.data_offset:
        errors.append(f"data_offset {header['data_offset']} != {ref.data_offset}")

    # --- metadata ---
    ref_fields = {k: v for k, v in ref.fields.items() if not k.startswith("GGUF.")}
    if set(ours_kv) != set(ref_fields):
        errors.append(f"metadata keys differ: {set(ours_kv) ^ set(ref_fields)}")
    for key, field in ref_fields.items():
        if key not in ours_kv:
            continue
        ours = ours_kv[key]
        main = field.types[0]
        if ours[0] != TYPE_NAMES[main]:
            errors.append(f"{key}: type {ours[0]} != {TYPE_NAMES[main]}")
            continue
        val = field.contents()
        if main == GGUFValueType.ARRAY:
            if ours[1] != TYPE_NAMES[field.types[-1]] or int(ours[2]) != len(val):
                errors.append(f"{key}: array {ours[1:]} != {TYPE_NAMES[field.types[-1]]}[{len(val)}]")
        elif main == GGUFValueType.STRING:
            if int(ours[1]) != len(val.encode("utf-8")):
                errors.append(f"{key}: string length {ours[1]} != {len(val.encode())}")
        elif main in (GGUFValueType.FLOAT32, GGUFValueType.FLOAT64):
            if abs(float(ours[1]) - float(val)) > 1e-6 * max(1.0, abs(float(val))):
                errors.append(f"{key}: {ours[1]} != {val}")
        elif main == GGUFValueType.BOOL:
            if ours[1] != ("true" if val else "false"):
                errors.append(f"{key}: {ours[1]} != {val}")
        elif int(ours[1]) != int(val):
            errors.append(f"{key}: {ours[1]} != {val}")

    # --- tensors ---
    if len(ours_tensors) != len(ref.tensors):
        errors.append(f"tensor count {len(ours_tensors)} != {len(ref.tensors)}")
    for t in ref.tensors:
        o = ours_tensors.get(t.name)
        if o is None:
            errors.append(f"missing tensor {t.name}")
            continue
        typ, dims, offset, nbytes, checksum = o
        exp_dims = ",".join(str(int(d)) for d in t.shape)
        abs_offset = int(header["data_offset"]) + int(offset)
        if typ != t.tensor_type.name: errors.append(f"{t.name}: type {typ} != {t.tensor_type.name}")
        if dims != exp_dims: errors.append(f"{t.name}: dims {dims} != {exp_dims}")
        if abs_offset != t.data_offset: errors.append(f"{t.name}: offset {abs_offset} != {t.data_offset}")
        if int(nbytes) != t.n_bytes: errors.append(f"{t.name}: n_bytes {nbytes} != {t.n_bytes}")
        if raw is not None:
            blob = raw[t.data_offset : t.data_offset + t.n_bytes]
            k = min(4096, len(blob))
            exp = fnv1a(blob[-k:], fnv1a(blob[:k]))
            if int(checksum, 16) != exp:
                errors.append(f"{t.name}: data checksum mismatch")
    return errors


def corrupted_cases(src: bytes) -> dict[str, bytes]:
    cases = {
        "empty-ish (4 bytes)": src[:4],
        "truncated in header": src[:20],
        "truncated in metadata": src[:500],
        "truncated in tokenizer array": src[:200_000],
        "bad magic": b"XXXX" + src[4:4096],
        "bad version": src[:4] + (99).to_bytes(4, "little") + src[8:4096],
        "absurd metadata count": src[:16] + (2**60).to_bytes(8, "little") + src[24:4096],
        # keep the full metadata so parsing actually reaches the tensor count check
        "absurd tensor count": src[:8] + (2**60).to_bytes(8, "little") + src[16:],
    }
    return cases


def check_robustness(model: Path) -> list[str]:
    errors = []
    src = model.read_bytes()[:3_000_000]   # header + first tensors is enough
    ref = GGUFReader(model)
    cases = corrupted_cases(src)
    # Header intact but tensor data cut off: offsets point past end of file.
    cases["tensor data cut off"] = src[: ref.data_offset + 1000]

    with tempfile.TemporaryDirectory() as td:
        for name, blob in cases.items():
            p = Path(td) / "bad.gguf"
            p.write_bytes(blob)
            proc = run_inspect(p)
            ok = proc.returncode == 1 and proc.stderr.startswith("error:")
            print(f"    [{'PASS' if ok else 'FAIL'}] {name:<30} -> {proc.stderr.strip()[:70]}")
            if not ok:
                errors.append(f"{name}: exit code {proc.returncode}, stderr={proc.stderr.strip()!r}")
    return errors


def main() -> int:
    if not EXE.exists():
        print(f"build first: {EXE} not found")
        return 1
    models = sorted((ROOT / "models").glob("*.gguf"))
    if not models:
        print("no .gguf files in models/")
        return 1

    failed = False
    print("Part A - agreement with gguf-py")
    for m in models:
        errs = check_agreement(m)
        print(f"  [{'PASS' if not errs else 'FAIL'}] {m.name}")
        for e in errs[:10]:
            print(f"      {e}")
        failed |= bool(errs)

    print("Part B - corrupted files are rejected cleanly")
    errs = check_robustness(models[0])
    failed |= bool(errs)

    print("\nALL PASSED" if not failed else "\nSOME CHECKS FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
