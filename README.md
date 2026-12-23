# Wisteria

A from-scratch CPU inference engine for Llama-architecture LLMs, written in C++20 with no ML libraries:
GGUF loading, KV caching, block quantization (Q8_0, Q4_0, Q4_K_M), multithreading and AVX2 kernels,
benchmarked against llama.cpp.

Runs **Qwen2.5-Coder 7B** at about 9 tokens per second on a laptop CPU. Generates about as fast as llama.cpp, and reads
prompts for quantized models faster in our tests.

![The start page of the Wisteria website](docs/screenshots/start-page.png)

![Wisteria and llama.cpp, tokens per second with 8 threads](docs/images/vs-llamacpp.png)

- [Benchmark report](docs/benchmark-report.md): results, method and limits
- [Write-up](docs/write-up.md): how it works and what went wrong on the way

Once set up (see [Setup](#setup)), try it from this folder:

```powershell
.\build\wisteria-run.exe models\smollm2-135m-q8_0.gguf --interactive --temp 0.8 --top-k 40 --top-p 0.95
```

Or chat with a model that Ollama has downloaded:

```powershell
.\build\wisteria-run.exe ollama:qwen2.5-coder:7b --chat
```

Or on its website, at http://127.0.0.1:8090, which can teach, explain, debug and test code:

```powershell
.\build\wisteria-serve.exe ollama:qwen2.5-coder:7b
```

## Status

| # | Milestone | Status |
|---|---|---|
| 0 | NumPy reference forward pass, verified against Hugging Face | ✅ done |
| 1 | GGUF parser + memory-mapped weights | ✅ done |
| 2a | FP32 forward pass in C++ | ✅ done |
| 2b | BPE tokenizer in C++ (from GGUF vocab + merges) | ✅ done |
| 3 | KV cache + sampling (temperature, top-k, top-p) | ✅ done |
| 4 | Q8_0 / Q4_0 quantization + perplexity evaluation | ✅ done |
| 5 | Threads, AVX2 SIMD, cache tiling; benchmarks vs llama.cpp | ✅ done |
| 6 | Interactive CLI, one-command tests, benchmark report, write-up | ✅ done |
| 7 | Batch prompt kernel; Qwen2 7B from Ollama, K-quants, chat | ✅ done |
| 8 | Speculative decoding, repetition penalty, chat website | ✅ done |

## Layout

```
reference/   NumPy golden implementation (the source of truth for correctness)
src/         C++ engine: mmap_file, gguf (parser), ops (tiled matmul, attention),
             kernels (scalar / AVX2 / AVX-VNNI, chosen at run time), thread_pool, model (Llama forward pass),
             quant (Q8_0/Q4_0), gguf_writer, kv_cache, session (multi-turn, speculative decoding), drafter (guesses tokens),
             chat (ChatML), commands (/teach, /code, ...), http (small local server), ollama (finds its models), sampler (temperature/top-k/top-p/repetition penalty),
             tokenizer + unicode (byte-level BPE), platform (UTF-8 args/console on Windows)
tools/       wisteria-inspect (GGUF viewer), wisteria-run (generate text), wisteria-serve (website, in tools/page/),
             wisteria-tokenize (tokenizer CLI), wisteria-quantize, wisteria-perplexity,
             wisteria-bench, bench_vs_llamacpp.py (speed), bench_speculative.py, eval_quant.py (size/speed/quality table), plot_benchmarks.py, gen_unicode_tables.py
tests/       golden tests: every implementation is checked against the reference; run_all.py runs them all
docs/        design notes and benchmark reports
models/      downloaded weights (git-ignored)
```

## Milestone 0 results

Model: SmolLM2-135M (Llama architecture, GQA 9 query / 3 KV heads, 30 layers, Apache-2.0).

| Prompt | Tokens | max \|logit diff\| vs HF | Top-1 agreement |
|---|---|---|---|
| "The capital of France is" | 5 | 9.4e-5 | 100% |
| Python fibonacci snippet | 18 | 3.4e-4 | 100% |
| BST sentence | 13 | 2.0e-4 | 100% |

## Milestone 1 results

`wisteria-inspect` parses GGUF v3 with zero copies (strings and tensor data are views into a memory-mapped file).

- Parses the 540 MB F32 model's header in ~23 ms; weights are only paged in when touched.
- Agrees with llama.cpp's `gguf-py` on every metadata key and all 272 tensors (type, shape, offset, size, data checksum), for both F32 and Q8_0 files.
- Rejects 9 kinds of corrupted file (truncation at every stage, bad magic/version, absurd counts, out-of-range tensors) with a clean error instead of a crash.

## Milestone 2a results

The C++ engine runs SmolLM2-135M end to end from the GGUF file with no ML libraries.

| Prompt | Tokens | max \|logit diff\| vs reference | Top-1 agreement |
|---|---|---|---|
| "The capital of France is" | 5 | 2.6e-4 | 100% |
| Python fibonacci snippet | 18 | 4.4e-4 | 100% |
| BST sentence | 13 | 2.4e-4 | 100% |
| Deadlock / Coffman paragraph | 32 | 4.5e-4 | 100% |

Greedy output is identical to the NumPy reference and Hugging Face.

**Baseline speed (scalar, 1 thread, no KV cache): 0.33 tok/s.** This is the number Milestones 3 and 5 will improve on.

## Milestone 2b results

A byte-level BPE tokenizer built only from the GGUF metadata (49,152 tokens, 48,900 merges):
special-token matching, digit isolation, a hand-written GPT-2 regex scanner over generated
Unicode 16 tables, and a priority-queue + linked-list merge loop (O(n log n) per word).

| Test set | Strings | Tokens | Identical to Hugging Face |
|---|---|---|---|
| Hand-written edge cases | 76 | 2,683 | ✅ |
| Python standard library source | 2,453 | 454,466 | ✅ |
| llama.cpp markdown docs | 790 | 211,766 | ✅ |
| Seeded Unicode fuzz | 3,000 | 136,797 | ✅ |
| Random invalid UTF-8 (no-crash check) | 2,005 | – | ✅ |

- Throughput: about 3–4 MB/s single-threaded (whole-file benchmark).
- Found and matched an HF quirk: 21 byte values have no token in this vocab, and HF silently drops them.

```
$ wisteria-run models/smollm2-135m-f32.gguf --prompt "Binary search works by" --generate 25
Binary search works by first finding the first element in the array and then comparing it
to the target element. If the target element is found, then
```

## Milestone 3 results

Per-layer key/value cache with separate prefill and decode, plus a seeded sampler.

Decode speed, scalar code on 1 thread, 5-token prompt, median of 3 runs (warm-up discarded):

| Mode | New tokens | Decode tok/s |
|---|---|---|
| No cache | 15 | 1.03 |
| KV cache | 15 | 10.54 |
| KV cache | 100 | 10.94 |

- **About 10x faster** at 15 new tokens. Without the cache, cost per token grows with length; with it, speed is flat from 15 to 100 tokens.
- Cached logits are **bit-identical** to the full forward pass for every way of splitting the sequence that the tests try.
- Cache memory is 45 KiB per token (360 MiB at the full 8192 context), allocated to fit the request.
- These numbers are not comparable with the 0.33 tok/s from Milestone 2a: that run also computed logits for every
  position, and it was a single run under unknown machine load.

```
$ wisteria-run models/smollm2-135m-f32.gguf --prompt "Binary search works by" --generate 40 --temp 0.8 --top-k 40 --top-p 0.95 --seed 1
```

## Milestone 4 results

Q8_0 and Q4_0 block quantization: 32 weights share one fp16 scale, and activations are rounded to int8 per
block on the fly, so the inner loop is integer arithmetic. Decode speed: scalar source, 1 thread, KV cache, median of 3.

| Model | Size | Decode tok/s | Perplexity | Change |
|---|---|---|---|---|
| F32 | 539.8 MB | 9.66 | 14.213 | |
| Q8_0 | 144.8 MB (3.7x smaller) | 36.94 (3.8x) | 14.259 | +0.3% |
| Q4_0, embedding Q8_0 (default) | 91.7 MB (5.9x smaller) | 40.86 (4.2x) | 17.357 | +22% |
| Q4_0, embedding Q4_0 | 77.6 MB (7.0x smaller) | 40.40 (4.2x) | 18.593 | +31% |

- Perplexity: 16 chunks of 256 tokens of `tests/data/eval_text.txt` (excerpts of llama.cpp's MIT-licensed docs), second
  half of each chunk scored (2,032 predictions). It is a small technical sample: use it to compare these rows, not
  against published WikiText numbers.
- Output is **byte-identical** to llama.cpp's converter (whole Q8_0 file) and to gguf-py's quantizer (every Q4_0 tensor).
- These speeds are from before Milestone 5 and were taken while Windows was sometimes throttling the process (see
  "Efficiency Mode" below), so only the ratios between rows mean something. In a later throttled run every model was
  3-4x slower.
- Rounding activations makes the engine chaotic at the level of float noise: changing the embeddings by 1e-7 moves the
  final logits by up to 0.9, against 3e-5 without it. Tests for quantized models compare distributions (KL), not logits.

## Milestone 5 results

i5-13420H (4 P-cores + 4 E-cores), 16 GB, Windows 11. "Prompt" = 128 tokens in one batch, "generation" = 64 tokens one
at a time. Medians, warm-up discarded.

**What each step bought** (Q8_0, tok/s, median of 2 repeats, mean of 2 passes):

| | Prompt | Generation |
|---|---|---|
| Scalar, 1 thread | 81 | 55 |
| AVX2, 1 thread | 235 | 95 |
| AVX-VNNI, 1 thread | 246 | 94 |
| AVX-VNNI, 4 threads | 730 | 259 |
| AVX-VNNI, 8 threads | **859** | **275** |

**Against llama.cpp** (commit e2dd959, `-march=native`, same GGUF files, engines alternating, median of 3 rounds):

| Type | Threads | Prompt: Wisteria | llama.cpp | Ratio | Generation: Wisteria | llama.cpp | Ratio |
|---|---|---|---|---|---|---|---|
| F32 | 1 | 217 | 424 | 51% | 38.9 | 37.9 | 103% |
| F32 | 4 | 652 | 1123 | 58% | 80.3 | 78.3 | 103% |
| F32 | 8 | 711 | 1395 | 51% | 89.2 | 80.8 | 111% |
| Q8_0 | 1 | 244 | 358 | 68% | 93.5 | 92.5 | 101% |
| Q8_0 | 4 | 704 | 963 | 73% | 258 | 238 | 108% |
| Q8_0 | 8 | 811 | 840 | 97% | 277 | 229 | 121% |
| Q4_0 | 1 | 189 | 523 | 36% | 110 | 139 | 79% |
| Q4_0 | 4 | 560 | 1409 | 40% | 313 | 343 | 91% |
| Q4_0 | 8 | 612 | 1502 | 41% | 330 | 351 | 94% |

- **Generation is on par** with llama.cpp for F32 and Q8_0, and 6-21% behind for Q4_0.
- **Prompt processing is behind**, most of all for Q4_0. The likely reason: llama.cpp computes several rows per kernel
  call and rearranges Q4_0 weights at load time, while Wisteria does one dot product at a time. Milestone 7 fixes this.
- **Same answers:** F32 perplexity on `tests/data/eval_text.txt` is 14.2134 in both engines. Q8_0: 14.216 vs 14.231,
  Q4_0: 17.353 vs 17.377.
- Results are bit-identical for any number of threads and any batch split.

**What went wrong, and what it taught:**

- **Windows "Efficiency Mode"** ran the program on slow E-cores at low clocks, seemingly at random. Opting out made the
  Q8_0 kernel 3.5x faster (11 -> 40 billion multiply-adds per second).
- **llama.cpp first looked up to 17x slower than Wisteria.** That was my benchmark, not llama.cpp: it was throttled the same way,
  and MinGW's OpenMP scaled badly. The table uses its own thread pool (`GGML_OPENMP=OFF`) and opts both programs out.
- **Thread pool:** waiting for every worker after each loop let one busy core stall everything (5 tok/s with 8 threads).
  Now the caller waits only for workers that started.
- **Profiling:** once matmul was fast, the scalar `exp()` in SwiGLU was up to 22% of the time. Vectorizing it: 3.4 ms -> 0.05 ms per token.
- **MinGW's `std::round(0.49999997f)` returns 1.** A bit-exact SIMD-vs-scalar test exposed it.

## Milestone 6 results

- **`--interactive`** continues what you type and remembers the conversation. Each turn only processes its new tokens; the
  rest is already in the KV cache. Several turns give exactly the same tokens as one long run.
- **`python tests/run_all.py`** runs all test programs (17), 4 at a time. There is no hosted CI, because the project is not on GitHub.
- SmolLM2-135M is a base model, not a chat model: it continues text rather than answering questions.

## Milestone 7 results

**A faster prompt kernel.** The old kernel multiplied one weight row by one token at a time. The new one interleaves 8
weight rows, so one instruction works on 8 outputs, and reuses that arrangement for every token of the prompt.
Prompt speed, SmolLM2-135M, 8 threads, old and new program taking turns:

| Type | Before | After | |
|---|---|---|---|
| Q8_0 | 681 tok/s | 2083 tok/s | 3.1x |
| Q4_0 | 574 tok/s | 2173 tok/s | 3.8x |

**Qwen2.5-Coder 7B,** straight from Ollama's download (4.7 GB, Q4_K_M). This needed two more weight formats (Q4_K, Q6_K),
Qwen2's biases and rotary layout, its tokenizer, and `--chat`.

**Against llama.cpp,** 8 threads, engines taking turns, medians of 5 rounds, plugged in:

| Model | Prompt: Wisteria | llama.cpp | Generation: Wisteria | llama.cpp |
|---|---|---|---|---|
| SmolLM2 F32 | 698 | 1221 | 71 | 67 |
| SmolLM2 Q8_0 | 2265 | 690 | 197 | 212 |
| SmolLM2 Q4_0 | 2493 | 1542 | 270 | 307 |
| Qwen2.5-Coder 7B Q4_K_M | 53 | 38 | 9.2 | 8.8 |

- **How reliable:** three sessions gave the same winners on prompts. With 8 threads the lead was 1.6x each time on Q4_0,
  3.3-4.3x on Q8_0 and 1.2-1.5x on the 7B model. Two sessions were on battery; in this one the charger came loose for the
  last minute or two of the 7B runs. A few single rounds stalled badly, which is why the table shows medians.
- The new kernel is for quantized weights only. F32 prompts are still a bit more than half as fast as llama.cpp's.
- llama.cpp (this commit) has rearranged Q8_0 kernels only for ARM, which explains the large gap on that row.
- **Same answers:** 7B perplexity on 4 chunks of the evaluation text is 9.28, llama.cpp 9.34. A small random Qwen2 model
  matches Hugging Face to 1e-6. The Qwen2 tokenizer matches on 709,568 tokens (without NFC normalization, like llama.cpp).
- Batches still give exactly the same bits as single tokens: both kernels add in the same order.
- Llama 3.1 is refused with a clear message: it needs scaled rotary frequencies, which are not implemented.

## Milestone 8 results

**Speculative decoding** (`--draft lookup`). One pass over a few tokens takes little longer than over one, so Wisteria
guesses the next tokens and lets the model check them all at once. The guesses come from the conversation itself: find the
last 2-3 tokens earlier in the text and guess that the same words follow. Qwen2.5-Coder 7B, 8 threads, medians of 3 rounds:

| Task | Plain | Guessing | |
|---|---|---|---|
| Repeat code with a small change | 7.8 tok/s | 17.4 tok/s | 2.2x |
| New code | 7.5 tok/s | 7.6 tok/s | 1.0x |
| New prose | 7.9 tok/s | 7.4 tok/s | 0.9x |

- **The text is exactly the same** with and without guessing, also with random sampling. That works because a batch gives
  the same bits as single tokens, and the sampler draws once per token either way.
- It helps only when the answer repeats something. Measured on battery; the "edit" gain was 2.0x or more in every round.
- `--draft MODEL` lets a smaller model of the same family guess. With SmolLM2 (Q4_0 guessing for F32) there was no clear
  gain: 29% of the guesses were right. It has not been tried with a 7B model.

**Repetition penalty** (`--repeat-penalty 1.1`): recently used tokens become less likely. The end-of-answer token is exempt,
or the model would not stop. Off by default, because code needs repetition.

**Website** (`wisteria-serve`): a small HTTP server and a page in plain HTML, CSS and JavaScript, no libraries. The chat is on
the left and the code on the right. A flower beside each answer grows one petal per token; green petals were guessed ahead.
Only this computer can connect, and other websites open in the same browser are refused.

Commands say how to answer:

| Command | You get |
|---|---|
| `/teach` | a full lesson: the idea, an example worked step by step, the code, common mistakes, an exercise |
| `/code` | only the code |
| `/explain` | the code, the concept, a worked example, the complexity |
| `/hint` | three questions that lead you to the idea |
| `/debug` | the bug, the fix, what changed |
| `/dryrun` | the code traced by hand in a table |
| `/optimize` | faster code, with the cost before and after |
| `/test` | test cases, with the edge cases |
| `/convert` | the code in another language |
| `/quiz` | five interview questions, one at a time, each answer checked |

- **Checked examples.** For 13 common topics, `/teach` and `/explain` also give the model a worked example. A script runs the real
  algorithm and writes down every step (`tools/make_lessons.py`). Without it, the 7B taught a fixed-size window when asked
  for a variable-size one. Other topics have no checked example, so check those answers.
- **Any laptop.** Without a model name, or if that model is missing or does not fit, `wisteria-serve` uses the best one it finds
  in Ollama or `models/` (`src/model_choice.cpp`). If none can run, the page lists each model with the reason, the minimum
  requirements and how to get a model.
- **Edit the code** in the panel, or select lines and ask about them. The model gets your version. The code is never run.
- **Practice problems.** Lessons end with LeetCode links from a fixed list (`tools/page/practice.js.inc`), because a model invents
  links. Titles and difficulty were checked against a public index on 2026-12-23.
- **A quiz is temporary.** It can see the conversation, but leaving it cuts the KV cache back to where it began
  (`Chat::end_aside`), so nothing is read again.

Minimum requirements: 64-bit Windows 10 or 11, a processor with AVX2 for useful speed, no graphics card, and one of these models.
Only the 7B was tried for real; the other two are the same model family, and their memory needs are calculated.

| Model | Computer memory | Free disk space |
|---|---|---|
| `qwen2.5-coder:1.5b` | 4 GB | 1 GB |
| `qwen2.5-coder:3b` | 6 GB | 2 GB |
| `qwen2.5-coder:7b` | 8 GB, 16 GB is better | 5 GB |

A command adds an instruction after the question (`src/commands.cpp`); Ctrl+K shows the exact words. It goes there and not
into the system message, which is the start of the KV cache: changing that would mean reading the whole conversation again.
The background of the conversation is drawn once and then moved by the graphics chip: 60 pictures per second on Intel UHD graphics,
also while the 7B is writing, and no measurable loss of tokens per second.

## Setup

```powershell
python -m pip install numpy torch transformers safetensors huggingface_hub tokenizers
python -c "from huggingface_hub import snapshot_download; snapshot_download('HuggingFaceTB/SmolLM2-135M', local_dir='models/SmolLM2-135M', allow_patterns=['*.json','*.safetensors','*.txt'])"
python reference/llama_ref.py --trace
python tests/test_reference_vs_hf.py

# Milestone 1 (needs llama.cpp's gguf-py: pip install ./third_party/llama.cpp/gguf-py)
python ../third_party/llama.cpp/convert_hf_to_gguf.py models/SmolLM2-135M --outtype f32 --outfile models/smollm2-135m-f32.gguf
cmake -B build -G Ninja && cmake --build build     # or: bash build.sh
./build/wisteria-quantize models/smollm2-135m-f32.gguf models/smollm2-135m-q8_0.gguf q8_0
./build/wisteria-inspect models/smollm2-135m-f32.gguf
python tests/test_gguf_parser.py

# Milestone 2a
./build/wisteria-run models/smollm2-135m-f32.gguf --tokens 504,3575,282,4649,314 --generate 15
python tests/test_forward_vs_reference.py

# Milestone 2b
./build/wisteria-tokenize models/smollm2-135m-f32.gguf "It's 2026, I've   got <|im_start|>code!"
./build/wisteria-run models/smollm2-135m-f32.gguf --prompt "Binary search works by" --generate 25
python tests/test_tokenizer_vs_hf.py

# Milestone 3
ctest --test-dir build --output-on-failure
python tests/test_generation.py

# Milestone 4
./build/wisteria-quantize models/smollm2-135m-f32.gguf models/smollm2-135m-q4_0.gguf q4_0
./build/wisteria-run models/smollm2-135m-q4_0.gguf --prompt "Binary search works by" --generate 60
python tests/test_quantized_model.py
python tools/eval_quant.py tests/data/eval_text.txt models/smollm2-135m-f32.gguf models/smollm2-135m-q8_0.gguf models/smollm2-135m-q4_0.gguf

# Milestone 5
./build/wisteria-bench models/smollm2-135m-q8_0.gguf --threads 8
cmake -S ../third_party/llama.cpp -B C:/llama-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DGGML_WIN_VER=0x0A00 -DCMAKE_CXX_FLAGS="-D_WIN32_WINNT=0x0A00"
cmake --build C:/llama-build --target llama-bench
python tools/bench_vs_llamacpp.py C:/llama-build/bin/llama-bench.exe

# Milestone 6
python tests/run_all.py --build
./build/wisteria-run models/smollm2-135m-q8_0.gguf --interactive
python -m pip install matplotlib
python tools/plot_benchmarks.py

# Milestone 7
python tests/test_qwen2.py
./build/wisteria-run ollama:qwen2.5-coder:7b --chat
python tools/bench_vs_llamacpp.py C:/llama-build/bin/llama-bench.exe --model PATH_TO.gguf --threads 8 --tg 24

# Milestone 8
./build/wisteria-serve ollama:qwen2.5-coder:7b
python tools/bench_speculative.py ollama:qwen2.5-coder:7b
```
