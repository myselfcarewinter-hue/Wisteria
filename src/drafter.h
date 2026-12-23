// Wisteria - guessing the next tokens cheaply, for speculative decoding (see session.h).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "kv_cache.h"
#include "model.h"
#include "tokenizer.h"

namespace wisteria {

class Drafter {
public:
    virtual ~Drafter() = default;
    // Guess up to `max` tokens that follow `history`. Fewer, or none, is fine.
    virtual std::vector<int32_t> draft(const std::vector<int32_t>& history, size_t max) = 0;
};

// "Prompt lookup": find the last few tokens earlier in the text and guess that the
// same words follow again. Costs nothing, and works well when the answer repeats
// parts of the conversation, such as edited code or quoted text.
class LookupDrafter : public Drafter {
public:
    std::vector<int32_t> draft(const std::vector<int32_t>& history, size_t max) override;
};

// A small model guesses for the big one. Both must have the same vocabulary.
class ModelDrafter : public Drafter {
public:
    ModelDrafter(const std::string& gguf_path, size_t capacity);
    std::vector<int32_t> draft(const std::vector<int32_t>& history, size_t max) override;
    const LlamaModel& model() const { return model_; }

private:
    LlamaModel model_;
    KVCache cache_;
    std::vector<int32_t> seen_;   // the tokens in cache_
};

// `spec` is "lookup" or the small model's file or Ollama name. Throws if that model's
// vocabulary differs from `tok`: its guesses would be meaningless.
std::unique_ptr<Drafter> make_drafter(const std::string& spec, const Tokenizer& tok, size_t capacity);

}  // namespace wisteria
