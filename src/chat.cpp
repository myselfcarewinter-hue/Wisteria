#include "chat.h"

#include <algorithm>
#include <stdexcept>

#include "lessons.h"

#include "unicode.h"

namespace wisteria {

Chat::Chat(const LlamaModel& model, const Tokenizer& tok, size_t capacity, std::string system)
    : tok_(tok), session_(model, std::min<size_t>(capacity, model.config().context_len)), system_(std::move(system)) {
    if (tok.im_end_id() < 0) throw std::runtime_error("chat needs a model with ChatML tokens (<|im_end|>)");
}

void Chat::reset() {
    session_.reset();
    messages_.clear();
    in_aside_ = false;
}

void Chat::begin_aside() {
    if (in_aside_) return;
    in_aside_ = true;
    aside_tokens_ = session_.size();
    aside_messages_ = messages_.size();
}

void Chat::end_aside() {
    if (!in_aside_) return;
    session_.truncate(aside_tokens_);
    messages_.resize(aside_messages_);
    in_aside_ = false;
}

void Chat::ask(const std::string& question, int max_tokens, Sampler& sampler, const OnText& on_text,
               LlamaModel::GenerateStats* stats, const Command* command) {
    std::vector<int32_t> input;
    const auto add = [&](const std::string& s, bool special) {
        const std::vector<int32_t> ids = tok_.encode(s, special);
        input.insert(input.end(), ids.begin(), ids.end());
    };
    // The <|im_end|> that ends each answer stopped the generation and was not kept,
    // so it is added here. The question itself never turns into control tokens.
    add(session_.size() == 0 ? "<|im_start|>system\n" + system_ + "<|im_end|>\n" : "<|im_end|>\n", true);
    add("<|im_start|>user\n", true);
    std::string prompt = question;
    if (command) prompt += "\n\n" + std::string(command->instruction);
    if (command && (command->name == "teach" || command->name == "explain"))
        if (const Lesson* lesson = find_lesson(question))
            prompt += "\n\nBuild the lesson on this checked example. Use its problem and exactly its numbers, and show every step of it. "
                      "The code must solve this problem. If you set an exercise, copy the one below and do not answer it.\n" + std::string(lesson->text);
    add(prompt, false);
    add("<|im_end|>\n<|im_start|>assistant\n", true);

    sampler.never_penalize(tok_.end_ids());
    Message answer{false, "", "", ""};
    std::string held;   // bytes of an incomplete UTF-8 character
    const auto send = [&](size_t n, bool guessed) {
        const std::string text = held.substr(0, n);
        held.erase(0, n);
        answer.text += text;
        return on_text(text, guessed);
    };
    session_.generate(input, max_tokens, sampler, [&](int32_t id) {
        if (tok_.is_end(id)) return false;
        held += tok_.token_bytes(id);
        answer.trace += session_.guessed() ? '1' : '0';
        return send(unicode::utf8_complete_prefix(held), session_.guessed());
    }, stats);
    if (!held.empty()) send(held.size(), false);
    messages_.push_back({true, question, "", command ? std::string(command->name) : ""});
    messages_.push_back(std::move(answer));
}

}  // namespace wisteria
