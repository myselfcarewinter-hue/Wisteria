# Building an LLM inference engine from scratch

Wisteria is a C++20 program that loads a language model and generates text on a CPU, with no machine-learning libraries.
On my laptop it generates 277 tokens per second with SmolLM2-135M in 8-bit form. llama.cpp, a widely used engine, reaches
229 on the same file. It also runs a 7B coding model, at about 9 tokens per second.

This is how it works, and the four problems that taught me the most.

## The path of a token

1. **Load.** The GGUF file is memory-mapped: the operating system brings in weights when they are first touched.
2. **Tokenize.** Text becomes integers through byte-pair encoding.
3. **Run 30 layers.** In each, *attention* mixes information between tokens and a *feed-forward* block transforms each one.
4. **Sample.** The result is a score for each of 49,152 tokens. Pick one, append it, repeat.

Almost all the time goes into step 3, and most of that into multiplying matrices. Three ideas make it fast.

**KV cache.** Attention needs a key and a value vector from every earlier token. They never change, so I store them. Each
new token then costs one token of work instead of the whole sequence: 1.0 became 10.5 tokens per second.

**Quantization.** 32 weights share one scale and are stored as 8-bit integers. The file shrinks 3.7x, integer arithmetic is
faster, and perplexity barely moves.

**Using the hardware.** AVX2 instructions process 32 bytes at once. *Tiling* reuses a small block of weights for every
prompt token while it is still in the cache. A thread pool splits the output rows across cores.

## Testing something that always produces plausible text

A subtly broken language model still writes English, so "it looks right" proves nothing. I first wrote the model in NumPy and
checked it against Hugging Face, then checked each C++ stage against that. The tokenizer matches Hugging Face on 805,712
tokens. Output is bit-identical for any number of threads, because each output value is always computed by one thread in
the same order.

## Four problems worth telling

**1. The victory that was a bug.** An early benchmark had Wisteria beating llama.cpp by up to 17x. That was not
believable. Windows was running llama.cpp in a power-saving mode, and I had built it with a threading library that worked
badly here. With both fixed, the engines were level at generation and I was behind on prompts. *If a result is too good, suspect
the measurement.*

**2. Speed that changed by the hour.** The same program ran 3-4x slower at random. I blamed the battery, then background
programs. The main cause was Windows 11 "Efficiency Mode". One system call to opt out made the 8-bit kernel 3.5x faster.
I found it by timing the smallest possible loop with and without that call.

**3. More threads, much slower.** With 8 threads, speed collapsed to 5 tokens per second. After every loop the
main thread waited for all workers, including ones the operating system had paused before they started. Now it waits only for workers
that have begun.

**4. A rounding function that rounds wrong.** The fast and simple kernels disagreed on one value. In my compiler's
library, `std::round(0.49999997f)` returns 1. A test demanding identical bits, not "close enough", caught it.

## Closing the prompt gap

After all that, prompts were still up to 2.8x slower than in llama.cpp with 4-bit weights. My kernel multiplied one weight row by one
token at a time, and most of its instructions were overhead: unpacking weights, fixing signs, adding up the parts.

The fix is to do that overhead once. I interleave 8 weight rows, so that one instruction advances 8 outputs, and use that
arrangement for every token in the prompt. Prompts became 3 to 4 times faster. In my tests that is ahead of llama.cpp for
quantized weights, by about 1.4x on the 7B model. That looked too good again, so I checked llama.cpp's build first: its own
fast kernels were on.

## Guessing ahead

Generation is limited by memory: every token reads all the weights once. But checking five tokens reads them only once too.
So Wisteria guesses the next few tokens by looking for the same words earlier in the conversation, and checks them together.
When the model repeats code with a small change, the 7B model writes 2.2x faster. For new text nothing is gained.

The text stays exactly the same, and I can test that with a simple comparison, because batches and single tokens give the same
bits. A decision made for the kernels turned out to make this feature easy to trust.

## What I would do next

The same idea for F32 weights, where prompts are still half as fast as llama.cpp's, and Llama 3.1 support.

The numbers and method are in the [benchmark report](benchmark-report.md).
