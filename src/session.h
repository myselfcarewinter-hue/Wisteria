// Wisteria - a running conversation: a model, its KV cache, and what was said.
//
// Each turn only pays for its NEW tokens; everything earlier is already in the
// cache. The one subtlety: the last sampled token has been shown to the user but
// never been fed to the model, so it has no cache entry yet. It is the last entry
// of `history_` and is fed at the start of the next turn.
//
// SPECULATIVE DECODING (set_drafter). Generating is slow because every token needs
// its own pass over all the weights in memory. But one pass over 5 tokens takes
// barely longer than over 1. So a cheap "drafter" guesses the next few tokens, and
// the model checks all guesses in one pass: at each position we choose a token
// exactly as we would have without guesses, and go on as long as it equals the
// guess. The first difference ends the round, and the cache forgets the rest.
//
// The text is therefore EXACTLY the one a plain run gives, also with random
// sampling: the logits are the same to the last bit (see kernels.h) and the
// sampler draws once per token either way. Wrong guesses only cost time.
#pragma once

#include <functional>
#include <vector>

#include "drafter.h"
#include "kv_cache.h"
#include "model.h"
#include "sampler.h"

namespace wisteria {

class Session {
public:
    // `capacity`: how many tokens the conversation can hold. `model` must
    // outlive the session.
    Session(const LlamaModel& model, size_t capacity);

    // Use `drafter` from now on (null = plain decoding). Not owned.
    void set_drafter(Drafter* drafter) { drafter_ = drafter; }

    // Append `input`, then generate up to n_new tokens and return them. Stops
    // early when the session is full, or when on_token returns false; that last
    // token (normally end-of-text) is returned but not kept in the conversation.
    // Throws, leaving the session unchanged, if `input` does not fit.
    std::vector<int32_t> generate(const std::vector<int32_t>& input, int n_new, Sampler& sampler,
                                  const std::function<bool(int32_t)>& on_token = {},
                                  LlamaModel::GenerateStats* stats = nullptr);

    // Inside on_token: was this token guessed by the drafter?
    bool guessed() const { return guessed_; }

    void reset();                                       // forget everything
    void truncate(size_t n);                            // forget all but the first n tokens (n <= size())
    size_t size() const { return history_.size(); }     // tokens in the conversation
    size_t capacity() const { return cache_.capacity(); }

private:
    std::vector<float> prefill();
    std::vector<int32_t> draft(size_t max_tokens);

    const LlamaModel& model_;
    KVCache cache_;
    std::vector<int32_t> history_;   // the cached tokens, plus at most one that is not cached yet
    Drafter* drafter_ = nullptr;
    size_t draft_len_;               // how many tokens to guess next time
    bool guessed_ = false;
};

}  // namespace wisteria
