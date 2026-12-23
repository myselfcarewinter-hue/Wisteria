# Wisteria benchmark report

On a laptop CPU, Wisteria generates text about as fast as llama.cpp with F32 and Q8_0 weights, and 12-22% slower with
Q4_0. Since Milestone 7 it reads prompts faster with quantized weights (1.6x with Q4_0, about 3x with Q8_0), but at 46-57%
of the speed with F32. On Qwen2.5-Coder 7B it is about 1.4x faster on prompts and level at generation.

![Wisteria and llama.cpp, tokens per second with 8 threads](images/vs-llamacpp.png)

All numbers are in [benchmarks.json](benchmarks.json); it also has the 1- and 4-thread rows.

| Model, 8 threads | Prompt: Wisteria | llama.cpp | Generation: Wisteria | llama.cpp |
|---|---|---|---|---|
| Qwen2.5-Coder 7B, Q4_K_M | 53 tok/s | 38 | 9.2 tok/s | 8.8 |

## What made it fast

The chart shows Milestone 5. The batch kernel of Milestone 7 then raised 8-thread prompt speed another 3.1x (Q8_0) and
3.8x (Q4_0), measured against the old program in alternation.

![Speed after each optimization](images/ladder.png)

- **AVX2** nearly tripled prompt speed (81 to 235 tok/s) and gave 1.7x in generation.
- **AVX-VNNI** adds one instruction for int8 dot products. It changed little: 5% on prompts, nothing in generation.
- **Threads** gave about 3x with 4 threads. Going from 4 to 8 added 6% in generation and 18% on prompts.

Generation gains less because it is probably limited by memory. Each token reads almost every weight once: 145 MB x 275
tok/s is about 40 GB/s. A prompt batch reuses each block of weights for many tokens, so faster arithmetic pays off there.
This explanation fits the numbers, but I did not measure memory bandwidth directly.

**Speculative decoding** (Milestone 8, on battery) makes the 7B model 2.2x faster when it repeats code with a small change,
and changes nothing or costs up to about 6% on new text. The answers are identical. Method: `tools/bench_speculative.py`.

## Quality

| Weights | Size | Perplexity, Wisteria | Perplexity, llama.cpp |
|---|---|---|---|
| F32 | 539.8 MB | 14.213 | 14.213 |
| Q8_0 | 144.8 MB | 14.216 | 14.231 |
| Q4_0 | 91.7 MB | 17.353 | 17.377 |

Lower is better. Q8_0 is 3.7x smaller at almost no cost. Q4_0 is 5.9x smaller but 22% worse, a large loss that suits a
model this small badly.

## Method

- **Machine:** i5-13420H (4 performance + 4 efficiency cores), 16 GB, Windows 11, 2026-12-22. Plugged in, except the before/after speeds of the batch
  kernel (on battery) and the last minute or two of the 7B runs, when the charger came loose.
- **Models:** SmolLM2-135M, and Qwen2.5-Coder 7B as downloaded by Ollama. Both engines read the same GGUF files.
- **llama.cpp:** commit e2dd959, built with the same compiler (MinGW g++ 15.2), tuned for this CPU, with its own thread
  pool instead of OpenMP. OpenMP was several times slower at generation in this build.
- **Workload:** prompt = 128 tokens in one batch; generation = 64 tokens, one at a time.
- **Comparison:** the engines take turns, for 5 rounds; the results are medians. The 7B model generates 24
  tokens instead of 64. Most repeats differed by up to 1.6x, and a few rounds stalled completely, so ratios are rough.
- **Power:** Windows "Efficiency Mode" is turned off for both programs. Leaving it on slowed them by several times.
- **Perplexity:** 2,032 predictions on `tests/data/eval_text.txt`, 256-token chunks.

## Limits

- One machine, with OneDrive and other programs running. An idle machine would give steadier numbers.
- Read differences under about 20% as "on par".
- llama.cpp at this commit has no rearranged Q8_0 kernel for x86. Its Q4_0 and Q4_K kernels are the fairer opponents.
- llama.cpp built with another compiler, or running on Linux, may be faster.

## Reproduce

Close other programs, then follow "Milestone 5" and "Milestone 6" under Setup in the [README](../README.md). After a new
measurement, edit `benchmarks.json` and run `python tools/plot_benchmarks.py` to redraw the charts.
