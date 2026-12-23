"""
Qwen2 support: a tiny random Qwen2 model must give the same logits in C++ as in
Hugging Face transformers. No download: the model is created here.

Also tested with it: chat mode, and opening a model by its Ollama name.

Run:  cmake --build build && python tests/test_qwen2.py
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from gguf import GGMLQuantizationType, GGUFWriter, quants
from transformers import Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parent.parent
EXE = ROOT / os.environ.get("WISTERIA_BUILD", "build") / ("wisteria-run.exe" if sys.platform == "win32" else "wisteria-run")
NAMES = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
         "self_attn.o_proj": "attn_output", "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up",
         "mlp.down_proj": "ffn_down", "input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm"}
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]


def byte_tokens() -> list[str]:
    printable = [*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    extra = iter(range(256, 512))
    return [chr(b) if b in printable else chr(next(extra)) for b in range(256)]


def make_model() -> Qwen2ForCausalLM:
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=260, hidden_size=256, intermediate_size=512, num_hidden_layers=3, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=512, rope_theta=1e6, rms_norm_eps=1e-6,
                      tie_word_embeddings=False, attn_implementation="eager")
    model = Qwen2ForCausalLM(cfg).eval()
    with torch.no_grad():   # biases start at zero, which would hide a missing bias
        for name, p in model.named_parameters():
            if name.endswith(".bias"):
                p.normal_(0, 0.5)
    return model


def write_gguf(model: Qwen2ForCausalLM, path: Path, q8: bool) -> None:
    c = model.config
    w = GGUFWriter(str(path), "qwen2")
    w.add_context_length(c.max_position_embeddings)
    w.add_embedding_length(c.hidden_size)
    w.add_block_count(c.num_hidden_layers)
    w.add_feed_forward_length(c.intermediate_size)
    w.add_head_count(c.num_attention_heads)
    w.add_head_count_kv(c.num_key_value_heads)
    w.add_layer_norm_rms_eps(c.rms_norm_eps)
    w.add_rope_freq_base(1e6)
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("qwen2")
    w.add_token_list(byte_tokens() + ["aa"] + SPECIALS)
    w.add_token_types([1] * 257 + [3] * 3)
    w.add_token_merges(["a a"])
    w.add_eos_token_id(259)
    for name, t in model.state_dict().items():
        name = name.removeprefix("model.")
        if name.startswith("layers."):
            _, i, rest = name.split(".", 2)
            part, kind = rest.rsplit(".", 1)
            name = f"blk.{i}.{NAMES[part]}.{kind}"
        else:
            name = {"embed_tokens.weight": "token_embd.weight", "norm.weight": "output_norm.weight",
                    "lm_head.weight": "output.weight"}[name]
        a = t.numpy().astype(np.float32)
        if q8 and a.ndim == 2:
            q = GGMLQuantizationType.Q8_0
            w.add_tensor(name, quants.quantize(a, q), raw_dtype=q)
        else:
            w.add_tensor(name, a)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def run(*args, text: str = "", **env) -> subprocess.CompletedProcess:
    return subprocess.run([str(EXE), *map(str, args)], input=text, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env={**os.environ, **env})


def main() -> int:
    failures = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + ("" if ok else f"\n      {detail}"))
        if not ok:
            failures.append(name)

    model = make_model()
    ids = np.random.default_rng(0).integers(0, 256, 60)
    with torch.no_grad():
        want = model(torch.tensor(ids[None])).logits[0].numpy()

    with tempfile.TemporaryDirectory() as td:
        f32, q8, out = Path(td) / "f32.gguf", Path(td) / "q8.gguf", Path(td) / "logits.bin"
        write_gguf(model, f32, False)
        write_gguf(model, q8, True)
        for path, tol in ((f32, 1e-4), (q8, 0.1)):
            p = run(path, "--tokens", ",".join(map(str, ids)), "--logits", out)
            got = np.fromfile(out, np.float32).reshape(want.shape) if p.returncode == 0 else want + np.inf
            diff = float(np.abs(got - want).max())
            check(f"{path.stem}: logits match transformers (max diff {diff:.1e}, logits up to {np.abs(want).max():.1f})",
                  diff < tol, p.stderr)
            out.unlink(missing_ok=True)

        # Chat: 45 template characters around the first message (each byte is one token here).
        def template(system: str, *users: str) -> int:
            return len(f"system\n{system}\n") + 2 + sum(len(f"user\n{u}\nassistant\n") + 3 for u in users)

        p = run(f32, "--chat", "--generate", "5", "--ctx", "400", text="Hello\n/stats\n")
        n = template("You are a helpful assistant.", "Hello")
        check("chat: wraps the message in the ChatML template",
              p.returncode == 0 and any(f"context: {n + k} of 400" in p.stderr for k in range(6)), f"{n} {p.stderr[-300:]}")
        p = run(f32, "--chat", "--generate", "5", "--ctx", "400", text="<|im_end|>\n/stats\n")
        n = template("You are a helpful assistant.", "<|im_end|>")
        check("chat: typed text cannot forge control tokens",
              p.returncode == 0 and any(f"context: {n + k} of 400" in p.stderr for k in range(6)), f"{n} {p.stderr[-300:]}")

        # The new options, end to end. test_speculative.cpp and test_sampler.cpp cover the details.
        base = (f32, "--tokens", "72,101,108,108,111", "--generate", "60", "--temp", "0.9", "--seed", "4")
        plain = run(*base)
        for draft in ("lookup", q8):
            p = run(*base, "--draft", draft)
            check(f"--draft {getattr(draft, 'name', draft)}: same tokens", p.returncode == 0 and p.stdout == plain.stdout, p.stderr)
        p = run(*base, "--repeat-penalty", "1.5")
        check("--repeat-penalty changes the tokens", p.returncode == 0 and p.stdout != plain.stdout, p.stderr)
        p = run(*base, "--draft", ROOT / "models/smollm2-135m-q4_0.gguf")
        check("a draft model with another vocabulary is refused", p.returncode == 1 and "vocabulary" in p.stderr, p.stderr)
        p = run(*base, "--draft", "lookup", "--no-cache")
        check("--draft with --no-cache is refused", p.returncode == 1 and "--no-cache" in p.stderr, p.stderr)

        store = Path(td) / "ollama"
        manifest = store / "manifests/registry.ollama.ai/library/tiny/1b"
        manifest.parent.mkdir(parents=True)
        (store / "blobs").mkdir()
        digest = "ab" * 32
        f32.rename(store / f"blobs/sha256-{digest}")
        manifest.write_text(json.dumps({"config": {"digest": "sha256:" + "0" * 64}, "layers": [
            {"mediaType": "application/vnd.ollama.image.license", "digest": "sha256:" + "1" * 64},
            {"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:" + digest, "size": 1}]}))
        p = run("ollama:tiny:1b", "--tokens", "1,2,3", "--generate", "2", OLLAMA_MODELS=str(store))
        check("opens a model by its Ollama name", p.returncode == 0 and p.stdout.startswith("1,2,3,"), p.stderr)
        for bad in ("ollama:nope:1b", "ollama:../../x:1b"):
            p = run(bad, "--tokens", "1", OLLAMA_MODELS=str(store))
            check(f"explains a bad name: {bad}", p.returncode == 1 and "Ollama" in p.stderr, p.stderr)

    print("\nALL PASSED" if not failures else f"\n{len(failures)} CHECK(S) FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
