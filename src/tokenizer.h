// Wisteria - byte-level BPE tokenizer (GPT-2 family), loaded from GGUF.
//
// Text -> token ids happens in four stages:
//
//   1. Special tokens   "<|im_start|>" etc. are matched verbatim first and
//                       never split.
//   2. Pre-tokenizer    split the rest into "words" with the GPT-2 regex
//                       (after isolating every digit, for SmolLM), or with
//                       Qwen2's newer variant of it. Merges
//                       never cross these boundaries, which keeps tokens
//                       linguistically sensible and makes encoding cacheable.
//   3. Byte mapping     every byte of a word becomes one starting symbol.
//                       Working on BYTES (not characters) means any input,
//                       even invalid UTF-8 or emoji, can be encoded: there
//                       is no "unknown token".
//   4. BPE merges       repeatedly merge the adjacent pair with the best
//                       (lowest) merge rank until no rule applies.
//
// Token strings are views into the GGUF mapping: a Tokenizer must not
// outlive the GgufFile it was built from.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "gguf.h"

namespace wisteria {

class Tokenizer {
public:
    explicit Tokenizer(const GgufFile& f);

    std::vector<int32_t> encode(std::string_view text, bool parse_special = true) const;
    std::string decode(const std::vector<int32_t>& ids) const;
    std::string token_bytes(int32_t id) const;   // raw bytes of one token (for streaming output)

    // Stage 1+2 only, exposed for tests and for learning.
    std::vector<std::string_view> pre_tokenize(std::string_view text) const;

    size_t vocab_size() const { return tokens_.size(); }
    std::string_view token_text(int32_t id) const { return tokens_.at((size_t)id); }
    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }
    // End of text or end of a chat turn: stop generating.
    bool is_end(int32_t id) const { return id >= 0 && (id == eos_id_ || id == im_end_id_ || id == endoftext_id_); }
    std::vector<int32_t> end_ids() const {
        std::vector<int32_t> ids;
        for (int32_t id : {eos_id_, im_end_id_, endoftext_id_})
            if (id >= 0) ids.push_back(id);
        return ids;
    }
    int32_t im_end_id() const { return im_end_id_; }   // -1 if the vocabulary has no ChatML tokens
    bool add_bos() const { return add_bos_; }

private:
    void bpe(std::string_view word, std::vector<int32_t>& out) const;

    std::vector<std::string_view> tokens_;
    std::vector<int32_t> token_types_;   // 1 normal, 3 control, 4 user-defined, 6 byte ...
    std::unordered_map<std::string_view, int32_t> token_to_id_;

    // GPT-2 byte <-> "printable unicode char" mapping (see tokenizer.cpp).
    std::array<int32_t, 256> byte_to_id_{};   // single-byte starting symbol ids
    std::array<int16_t, 512> cp_to_byte_{};   // inverse map for decoding; -1 = none

    // Merge rules keyed by the PAIR OF TOKEN IDS (left << 32 | right).
    // Using ids instead of strings means the merge loop never builds or
    // hashes strings: one 64-bit integer lookup per candidate pair.
    struct Merge { int32_t rank; int32_t result; };
    std::unordered_map<uint64_t, Merge> merges_;

    std::vector<std::pair<std::string_view, int32_t>> specials_;   // longest first

    int32_t bos_id_ = -1, eos_id_ = -1, im_end_id_ = -1, endoftext_id_ = -1;
    bool qwen2_ = false;   // which pre-tokenizer
    bool add_bos_ = false;
};

}  // namespace wisteria
