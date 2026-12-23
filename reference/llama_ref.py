"""
Wisteria - Milestone 0: a reference Llama forward pass in pure NumPy.

Why this file exists
--------------------
Before writing any C++, we need a *golden* implementation we fully understand
and can trust. Every later milestone (C++ FP32, KV cache, Q8, Q4, SIMD) gets
checked against the numbers this file produces. Clarity beats speed here:
no torch, no transformers, just NumPy and the math.

Notation used in shape comments
-------------------------------
    T   = number of tokens in the sequence
    D   = hidden size (model width)              SmolLM2-135M: 576
    Hq  = number of query heads                                9
    Hkv = number of key/value heads (GQA)                       3
    d   = head dimension = D / Hq                              64
    F   = feed-forward (MLP) hidden size                     1536
    V   = vocabulary size                                   49152
    L   = number of transformer layers                         30

Run:
    python reference/llama_ref.py --prompt "The capital of France is" --trace
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "SmolLM2-135M"


# ----------------------------------------------------------------------------
# 1. Loading weights: a hand-written safetensors reader
# ----------------------------------------------------------------------------
# Format: [8 bytes: header length N, little-endian u64]
#         [N bytes: JSON header {name: {dtype, shape, data_offsets}}]
#         [raw tensor bytes]
# This is a small preview of Milestone 1, where we parse GGUF (same idea:
# a header that describes where each tensor lives in one big byte blob).

def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    """bfloat16 is just the TOP 16 bits of a float32 (same exponent range,
    less mantissa). So converting is a 16-bit left shift - no rounding."""
    return (u16.astype(np.uint32) << 16).view(np.float32)


def load_safetensors(path: Path) -> dict[str, np.ndarray]:
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    data_start = 8 + header_len

    # memmap: the OS maps the file into memory lazily instead of reading
    # 270 MB up front. Our C++ engine will do the same with mmap/MapViewOfFile.
    raw = np.memmap(path, dtype=np.uint8, mode="r")

    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        begin, end = info["data_offsets"]
        buf = raw[data_start + begin : data_start + end]
        dtype = info["dtype"]
        if dtype == "BF16":
            arr = bf16_to_f32(buf.view(np.uint16))
        elif dtype == "F16":
            arr = buf.view(np.float16).astype(np.float32)
        elif dtype == "F32":
            arr = np.array(buf.view(np.float32))
        else:
            raise ValueError(f"unsupported dtype {dtype} for {name}")
        tensors[name] = arr.reshape(info["shape"])
    return tensors


# ----------------------------------------------------------------------------
# 2. Model hyperparameters
# ----------------------------------------------------------------------------

@dataclass
class Config:
    dim: int            # D
    n_layers: int       # L
    n_heads: int        # Hq
    n_kv_heads: int     # Hkv
    ffn_dim: int        # F
    vocab_size: int     # V
    norm_eps: float
    rope_theta: float
    tie_embeddings: bool

    @property
    def head_dim(self) -> int:  # d
        return self.dim // self.n_heads

    @classmethod
    def from_hf(cls, path: Path) -> "Config":
        c = json.loads((path / "config.json").read_text())
        return cls(
            dim=c["hidden_size"],
            n_layers=c["num_hidden_layers"],
            n_heads=c["num_attention_heads"],
            n_kv_heads=c.get("num_key_value_heads", c["num_attention_heads"]),
            ffn_dim=c["intermediate_size"],
            vocab_size=c["vocab_size"],
            norm_eps=c["rms_norm_eps"],
            rope_theta=c.get("rope_theta", 10000.0),
            tie_embeddings=c.get("tie_word_embeddings", False),
        )


# ----------------------------------------------------------------------------
# 3. The building blocks
# ----------------------------------------------------------------------------

def rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    """RMSNorm: rescale each token vector to unit root-mean-square, then apply a
    learned per-channel gain. Unlike LayerNorm there is no mean subtraction
    and no bias - cheaper and works just as well.

        y = x / sqrt(mean(x^2) + eps) * weight

    x: (T, D)  weight: (D,)  ->  (T, D)
    """
    ms = np.mean(x * x, axis=-1, keepdims=True)   # (T, 1)
    return x / np.sqrt(ms + eps) * weight


def rope(x: np.ndarray, positions: np.ndarray, theta: float) -> np.ndarray:
    """Rotary Position Embedding.

    Idea: split each head vector into d/2 pairs and rotate pair i by the
    angle  pos * theta^(-2i/d).  Low i = fast rotation (fine position info),
    high i = slow rotation (coarse position info). Because rotations
    preserve dot products up to the *difference* of angles, q.k ends up
    depending on (pos_q - pos_k): relative position, for free.

    HF Llama pairs element i with element i + d/2 ("rotate_half" layout).
    NOTE for Milestone 2: llama.cpp's GGUF converter permutes Q/K weights so
    that pairs are ADJACENT (2i, 2i+1) instead. Same math, different layout -
    a classic source of bugs when porting.

    x: (T, H, d)  positions: (T,)  ->  (T, H, d)
    """
    d = x.shape[-1]
    half = d // 2
    inv_freq = theta ** (-np.arange(half, dtype=np.float64) * 2.0 / d)   # (d/2,)
    angles = positions[:, None].astype(np.float64) * inv_freq[None, :]  # (T, d/2)
    cos = np.cos(angles).astype(np.float32)[:, None, :]                 # (T, 1, d/2)
    sin = np.sin(angles).astype(np.float32)[:, None, :]

    x1, x2 = x[..., :half], x[..., half:]
    # 2-D rotation of each (x1, x2) pair:
    #   [x1']   [cos -sin] [x1]
    #   [x2'] = [sin  cos] [x2]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax: subtracting the max doesn't change the
    result (it cancels in the ratio) but prevents exp() overflow."""
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def silu(x: np.ndarray) -> np.ndarray:
    """SiLU / swish: x * sigmoid(x). A smooth ReLU."""
    return x / (1.0 + np.exp(-x))


def linear(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """PyTorch stores Linear weights as (out_features, in_features), so
    y = x @ W^T.  x: (T, in)  w: (out, in)  ->  (T, out)

    This single matmul is ~95% of inference FLOPs. Milestone 5 is basically
    'make this function fast'."""
    return x @ w.T


# ----------------------------------------------------------------------------
# 4. The model
# ----------------------------------------------------------------------------

class LlamaRef:
    def __init__(self, model_dir: Path, trace: bool = False):
        self.cfg = Config.from_hf(model_dir)
        self.w = load_safetensors(model_dir / "model.safetensors")
        self.trace = trace

    def _t(self, label: str, arr: np.ndarray) -> None:
        if self.trace:
            print(f"    {label:<28} {str(arr.shape):<18} {arr.dtype}")

    def attention(self, x: np.ndarray, layer: int, positions: np.ndarray) -> np.ndarray:
        cfg, p = self.cfg, f"model.layers.{layer}.self_attn."
        T, d = x.shape[0], cfg.head_dim

        # Project into queries, keys, values. With GQA, K and V are SMALLER:
        # only Hkv heads instead of Hq. That shrinks the KV cache by Hq/Hkv
        # (3x here) - the whole point of GQA.
        q = linear(x, self.w[p + "q_proj.weight"]).reshape(T, cfg.n_heads, d)     # (T, Hq, d)
        k = linear(x, self.w[p + "k_proj.weight"]).reshape(T, cfg.n_kv_heads, d)  # (T, Hkv, d)
        v = linear(x, self.w[p + "v_proj.weight"]).reshape(T, cfg.n_kv_heads, d)  # (T, Hkv, d)
        self._t("q", q); self._t("k", k); self._t("v", v)

        # Position goes into q and k only (never v): it only needs to
        # influence WHO attends to whom, not WHAT gets copied.
        q = rope(q, positions, cfg.rope_theta)
        k = rope(k, positions, cfg.rope_theta)

        # GQA: query head h uses kv head h // (Hq/Hkv). np.repeat duplicates
        # each kv head consecutively, which gives exactly that mapping.
        # (In C++ we will NOT copy; we'll just index kv_head = h / group.)
        group = cfg.n_heads // cfg.n_kv_heads
        k = np.repeat(k, group, axis=1)   # (T, Hq, d)
        v = np.repeat(v, group, axis=1)   # (T, Hq, d)

        # Scaled dot-product attention, per head.
        # scores[h, t, s] = how much token t (query) looks at token s (key).
        # Divide by a Python float, not np.sqrt(d): under NumPy 2 promotion rules
        # a np.float64 scalar would silently upcast everything to float64.
        scores = np.einsum("thd,shd->hts", q, k) / math.sqrt(d)  # (Hq, T, T)

        # Causal mask: token t may only see tokens s <= t. Setting future
        # scores to -inf makes their softmax weight exactly 0.
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        scores = np.where(mask[None, :, :], -np.inf, scores)
        probs = softmax(scores, axis=-1)                          # (Hq, T, T)
        self._t("attn probs", probs)

        out = np.einsum("hts,shd->thd", probs, v)                 # (T, Hq, d)
        out = out.reshape(T, cfg.n_heads * d)                     # (T, D) concat heads
        return linear(out, self.w[p + "o_proj.weight"])           # (T, D)

    def mlp(self, x: np.ndarray, layer: int) -> np.ndarray:
        """SwiGLU feed-forward: a gated MLP.
            out = W_down( silu(W_gate x) * (W_up x) )
        The gate decides, per hidden unit, how much of the 'up' signal passes."""
        p = f"model.layers.{layer}.mlp."
        gate = silu(linear(x, self.w[p + "gate_proj.weight"]))   # (T, F)
        up = linear(x, self.w[p + "up_proj.weight"])             # (T, F)
        self._t("mlp hidden", gate)
        return linear(gate * up, self.w[p + "down_proj.weight"]) # (T, D)

    def forward(self, tokens: list[int]) -> np.ndarray:
        """Full forward pass over a token sequence. Returns logits (T, V):
        for every position, a score for every possible NEXT token."""
        cfg, w = self.cfg, self.w
        positions = np.arange(len(tokens))

        # Token embedding: just a table lookup (row selection).
        x = w["model.embed_tokens.weight"][tokens]               # (T, D)
        self._t("embeddings", x)

        tracing = self.trace
        for i in range(cfg.n_layers):
            self.trace = tracing and i == 0   # print shapes for layer 0 only
            if self.trace:
                print("  layer 0:")
            p = f"model.layers.{i}."
            # Pre-norm residual blocks: x = x + f(norm(x)).
            # The residual stream x is the 'highway'; each sublayer only adds
            # a correction to it. That is what makes 30+ layers trainable.
            x = x + self.attention(rmsnorm(x, w[p + "input_layernorm.weight"], cfg.norm_eps), i, positions)
            x = x + self.mlp(rmsnorm(x, w[p + "post_attention_layernorm.weight"], cfg.norm_eps), i)
            self._t("residual after layer 0", x)
        self.trace = tracing

        x = rmsnorm(x, w["model.norm.weight"], cfg.norm_eps)
        # Output head. With tied embeddings, the same matrix that turned
        # token ids into vectors turns vectors back into token scores.
        head = w["model.embed_tokens.weight"] if cfg.tie_embeddings else w["lm_head.weight"]
        logits = linear(x, head)                                 # (T, V)
        self._t("logits", logits)
        return logits

    def generate(self, tokens: list[int], max_new: int) -> list[int]:
        """Greedy decoding WITHOUT a KV cache: every step re-runs the whole
        sequence, so step n costs O(n) layer passes and n steps cost O(n^2).
        Notice how it slows down as the text grows - Milestone 3 fixes this."""
        tokens = list(tokens)
        for _ in range(max_new):
            logits = self.forward(tokens)
            tokens.append(int(np.argmax(logits[-1])))
        return tokens


# ----------------------------------------------------------------------------
# 5. CLI
# ----------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Wisteria NumPy reference model")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--max-new", type=int, default=20)
    ap.add_argument("--trace", action="store_true", help="print tensor shapes")
    args = ap.parse_args()

    # Tokenization is borrowed from the `tokenizers` library for now.
    # We write our own BPE tokenizer in C++ in Milestone 2.
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))

    model = LlamaRef(args.model, trace=args.trace)
    c = model.cfg
    print(f"config: D={c.dim} L={c.n_layers} Hq={c.n_heads} Hkv={c.n_kv_heads} "
          f"d={c.head_dim} F={c.ffn_dim} V={c.vocab_size}")
    n_params = sum(a.size for a in model.w.values())
    print(f"parameters: {n_params / 1e6:.1f}M")

    ids = tok.encode(args.prompt).ids
    print(f"prompt tokens: {ids}")

    if args.trace:
        print("tensor shapes for one forward pass:")
        model.forward(ids)
        model.trace = False

    t0 = time.perf_counter()
    out = model.generate(ids, args.max_new)
    dt = time.perf_counter() - t0
    print("\n" + tok.decode(out))
    print(f"\n{args.max_new} tokens in {dt:.2f}s ({args.max_new / dt:.2f} tok/s, no KV cache)")


if __name__ == "__main__":
    main()
