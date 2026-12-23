// Wisteria - the chat page's commands: /teach, /code, /explain, ...
//
// A command is only a sentence added after the question. The model has no special
// "teach" switch; it does what the text in front of it says. The instruction goes into
// the user's turn, not the system message: the system message is the first thing in the
// KV cache, so changing it would mean reading the whole conversation again.
#pragma once

#include <string_view>
#include <vector>

namespace wisteria {

struct Command {
    std::string_view name;          // "teach"
    std::string_view summary;       // one line, for the list
    std::string_view purpose;       // when to use it
    std::string_view example;       // a question to try
    std::string_view instruction;   // what the model is told
};

const std::vector<Command>& commands();
const Command* find_command(std::string_view name);   // also the steps of a quiz ("quiz-next", ...); nullptr if there is none

}  // namespace wisteria
