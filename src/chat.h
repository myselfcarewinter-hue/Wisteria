// Wisteria - questions and answers, on top of Session. Used by the terminal and the web page.
//
// ChatML marks who is speaking:
//   <|im_start|>user\n ... <|im_end|>\n<|im_start|>assistant\n ... <|im_end|>
#pragma once

#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "commands.h"
#include "session.h"
#include "tokenizer.h"

namespace wisteria {

class Chat {
public:
    struct Message {
        bool from_user;
        std::string text;
        std::string trace;   // answers: per token '1' if the drafter guessed it, else '0'
        std::string mode;    // questions: the command it was asked with ("teach"), or empty
    };
    // Gets the text of each new token (possibly empty: half a character is held back
    // until it is complete) and whether it was guessed. Returns false to stop.
    using OnText = std::function<bool(std::string_view text, bool guessed)>;

    // Throws if the model has no ChatML tokens. Model and tokenizer must outlive this.
    // `system`: who the assistant is. It starts every conversation.
    Chat(const LlamaModel& model, const Tokenizer& tok, size_t capacity, std::string system = "You are a helpful assistant.");

    // Ask, and stream the answer. A command adds its instruction for the model only.
    // If the question does not fit, throws and changes nothing.
    void ask(const std::string& question, int max_tokens, Sampler& sampler, const OnText& on_text,
             LlamaModel::GenerateStats* stats = nullptr, const Command* command = nullptr);
    void reset();

    // An aside is temporary: it can see the conversation, but ending it forgets everything
    // said since it began. That is one KV cache truncation, so nothing is read again.
    void begin_aside();
    void end_aside();
    bool in_aside() const { return in_aside_; }
    size_t kept_messages() const { return in_aside_ ? aside_messages_ : messages_.size(); }   // without the aside

    Session& session() { return session_; }
    const std::vector<Message>& messages() const { return messages_; }

private:
    const Tokenizer& tok_;
    Session session_;
    const std::string system_;
    std::vector<Message> messages_;
    bool in_aside_ = false;
    size_t aside_tokens_ = 0, aside_messages_ = 0;   // where the aside began
};

}  // namespace wisteria
