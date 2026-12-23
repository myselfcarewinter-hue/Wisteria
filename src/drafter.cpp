#include "drafter.h"

#include <algorithm>
#include <stdexcept>

#include "ollama.h"

namespace wisteria {

std::vector<int32_t> LookupDrafter::draft(const std::vector<int32_t>& h, size_t max) {
    // The longest match is the most reliable; among equals, the most recent. A single
    // equal token says too little. The scan is a few thousand compares: microseconds.
    for (size_t n = 3; n >= 2; --n) {
        if (h.size() <= n) continue;
        const auto last = h.end() - (std::ptrdiff_t)n;
        for (size_t end = h.size() - 1; end >= n; --end) {   // the match is h[end-n .. end)
            const auto follow = h.begin() + (std::ptrdiff_t)end;
            if (std::equal(last, h.end(), follow - (std::ptrdiff_t)n))
                return std::vector<int32_t>(follow, follow + (std::ptrdiff_t)std::min(max, h.size() - end));
        }
    }
    return {};
}

ModelDrafter::ModelDrafter(const std::string& path, size_t capacity)
    : model_(path), cache_(model_.config(), std::min<size_t>(capacity, model_.config().context_len)) {}

std::vector<int32_t> ModelDrafter::draft(const std::vector<int32_t>& h, size_t max) {
    if (h.empty() || h.size() >= cache_.capacity()) return {};
    max = std::min(max, cache_.capacity() - h.size());
    // Vocabularies may be padded to different sizes; skip text this model cannot read.
    for (int32_t id : h)
        if (id < 0 || (uint32_t)id >= model_.config().vocab_size) return {};

    // Keep what our cache has in common with the text. At least one token must be
    // fed, or there would be no logits to look at.
    const size_t common = (size_t)(std::mismatch(seen_.begin(), seen_.end(), h.begin(), h.end()).first - seen_.begin());
    seen_.resize(std::min(common, h.size() - 1));
    cache_.truncate(seen_.size());

    std::vector<int32_t> next(h.begin() + (std::ptrdiff_t)seen_.size(), h.end()), out;
    while (out.size() < max) {
        std::vector<float> logits;
        for (size_t i = 0; i < next.size(); i += 256) {
            const std::vector<int32_t> piece(next.begin() + (std::ptrdiff_t)i,
                                             next.begin() + (std::ptrdiff_t)std::min(i + 256, next.size()));
            logits = model_.forward_cached(piece, cache_, false);
            seen_.insert(seen_.end(), piece.begin(), piece.end());
        }
        const int32_t best = (int32_t)(std::max_element(logits.begin(), logits.end()) - logits.begin());
        out.push_back(best);
        next = {best};
    }
    return out;
}

std::unique_ptr<Drafter> make_drafter(const std::string& spec, const Tokenizer& tok, size_t capacity) {
    if (spec == "lookup") return std::make_unique<LookupDrafter>();
    auto d = std::make_unique<ModelDrafter>(resolve_model(spec), capacity);
    // Sizes may differ by padding at the end, but every shared id must mean the same.
    const Tokenizer other(d->model().gguf());
    const size_t n = std::min(tok.vocab_size(), other.vocab_size());
    bool same = std::max(tok.vocab_size(), other.vocab_size()) - n <= 256;
    for (size_t i = 0; same && i < n; ++i) same = tok.token_text((int32_t)i) == other.token_text((int32_t)i);
    if (!same) throw std::runtime_error("the draft model has a different vocabulary: use a smaller model of the same family");
    return d;
}

}  // namespace wisteria
