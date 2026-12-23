"""Regenerate tests/data/kquant_golden.bin: random Q4_K and Q6_K blocks with the values gguf-py decodes them to."""

from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType as Q
from gguf.quants import dequantize

rng = np.random.default_rng(7)
N = 4   # super-blocks of each type
q4, q6 = rng.integers(0, 256, (N, 144), dtype=np.uint8), rng.integers(0, 256, (N, 210), dtype=np.uint8)
f16 = lambda: np.frombuffer(rng.uniform(-0.01, 0.01, N).astype(np.float16).tobytes(), np.uint8).reshape(N, 2)
q4[:, 0:2], q4[:, 2:4], q6[:, 208:210] = f16(), f16(), f16()   # keep the fp16 scales finite
out = Path(__file__).parent / "data" / "kquant_golden.bin"
out.write_bytes(q4.tobytes() + dequantize(q4, Q.Q4_K).astype("<f4").tobytes()
                + q6.tobytes() + dequantize(q6, Q.Q6_K).astype("<f4").tobytes())
print(out, out.stat().st_size, "bytes")
