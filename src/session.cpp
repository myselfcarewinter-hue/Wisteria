#include "session.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace wisteria {

constexpr size_t PREFILL_BATCH = 256;

// Guess more after a round that was all right, less after one that was all wrong.
// From 4 tokens per pass (3 guesses + 1) the fast batch kernels take over.
constexpr size_t MIN_DRAFT = 3, FIRST_DRAFT = 6, MAX_DRAFT = 15;

Session::Session(const LlamaModel& model, size_t capacity)
    : model_(model), cache_(model.config(), capacity), draft_len_(FIRST_DRAFT) {}

void Session::reset() {
    cache_.truncate(0);
    history_.clear();
    draft_len_ = FIRST_DRAFT;
}

void Session::truncate(size_t n) {
    history_.resize(std::min(n, history_.size()));
    cache_.truncate(std::min(cache_.size(), history_.size()));
}

// Feed everything that is not in the cache yet. Long prompts go in pieces: the result
// is the same to the last bit, but the work buffers stay small (a 7B model needs
// 150 KB of them per token).
std::vector<float> Session::prefill() {
    std::vector<float> logits;
    while (cache_.size() < history_.size()) {
        const auto first = history_.begin() + (std::ptrdiff_t)cache_.size();
        const auto len = (std::ptrdiff_t)std::min(PREFILL_BATCH, history_.size() - cache_.size());
        logits = model_.forward_cached(std::vector<int32_t>(first, first + len), cache_, false);
    }
    return logits;
}

std::vector<int32_t> Session::draft(size_t max_tokens) {
    const size_t n = std::min(max_tokens, draft_len_);
    if (!drafter_ || n == 0) return {};
    std::vector<int32_t> d = drafter_->draft(history_, n);
    if (d.size() > n) d.resize(n);
    // Drafters may be wrong, but an id the model does not know would be an error.
    const auto illegal = [&](int32_t id) { return id < 0 || (uint32_t)id >= model_.config().vocab_size; };
    d.erase(std::find_if(d.begin(), d.end(), illegal), d.end());
    return d;
}

std::vector<int32_t> Session::generate(const std::vector<int32_t>& input, int n_new, Sampler& sampler,
                                       const std::function<bool(int32_t)>& on_token,
                                       LlamaModel::GenerateStats* stats) {
    using Clock = std::chrono::steady_clock;
    const auto ms_since = [](Clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };
    const size_t cached = cache_.size(), kept = history_.size(), V = model_.config().vocab_size;
    if (kept == cached && input.empty())
        throw std::runtime_error("nothing to generate from: the conversation is empty");
    if (kept + input.size() > cache_.capacity())   // (kept can be capacity + 1: the last token was never fed)
        throw std::runtime_error("the text no longer fits in the context (" + std::to_string(cache_.capacity()) +
                                 " tokens)");
    LlamaModel::GenerateStats st;
    st.cache_bytes = cache_.bytes();
    std::vector<int32_t> out;
    if (n_new <= 0) {
        if (stats) *stats = st;
        return out;
    }

    // PREFILL: all new tokens at once.
    auto t0 = Clock::now();
    history_.insert(history_.end(), input.begin(), input.end());
    st.n_prompt = history_.size() - cached;
    std::vector<float> logits;
    try {
        logits = prefill();
    } catch (...) {   // e.g. a bad token: undo the pieces before it
        cache_.truncate(cached);
        history_.resize(kept);
        throw;
    }
    st.prefill_ms = ms_since(t0);

    // DECODE. `logits` has one row for the last real token, and one per guess after it.
    std::vector<int32_t> guesses;
    try {
        for (;;) {
            bool stop = false;
            size_t right = 0;
            for (;; ++right) {
                const int32_t next = sampler.sample(logits.data() + right * V, V, history_);
                out.push_back(next);
                guessed_ = right < guesses.size() && next == guesses[right];
                st.n_accepted += guessed_;
                stop = on_token && !on_token(next);   // refused: not part of the conversation
                if (stop) break;
                history_.push_back(next);
                if (!guessed_) break;
            }
            // Keep the cache rows of the tokens before `next`, forget those of wrong guesses.
            cache_.truncate(history_.size() - (stop ? 0 : 1));
            if (!guesses.empty()) {
                if (right == guesses.size()) draft_len_ = std::min(draft_len_ * 2, MAX_DRAFT);
                else if (right == 0) draft_len_ = std::max(draft_len_ / 2, MIN_DRAFT);
            }
            if (stop || (int)out.size() >= n_new || cache_.size() == cache_.capacity()) break;

            t0 = Clock::now();
            // Each round adds one token more than it guesses, hence the -1.
            guesses = draft(std::min((size_t)n_new - out.size(), cache_.capacity() - cache_.size()) - 1);
            st.n_drafted += guesses.size();
            std::vector<int32_t> batch = {history_.back()};
            batch.insert(batch.end(), guesses.begin(), guesses.end());
            logits = model_.forward_cached(batch, cache_, true);
            st.decode_ms += ms_since(t0);
            ++st.n_decode_calls;
        }
    } catch (...) {
        cache_.truncate(std::min(cache_.size(), history_.size()));   // no unchecked guesses may stay
        throw;
    }
    st.n_generated = out.size();
    if (stats) *stats = st;
    return out;
}

}  // namespace wisteria
