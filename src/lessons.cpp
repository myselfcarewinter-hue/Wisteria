#include "lessons.h"

#include <cctype>
#include <string>

namespace wisteria {

static const Lesson LESSONS[] = {
#include "lessons.inc"
};

static bool contains_any(const std::string& text, std::string_view words) {   // "one|two"
    while (!words.empty()) {
        const size_t bar = words.find('|');
        if (text.find(words.substr(0, bar)) != std::string::npos) return true;
        words = bar == words.npos ? "" : words.substr(bar + 1);
    }
    return false;
}

const Lesson* find_lesson(std::string_view question) {
    std::string topic;   // the first line; the rest may be pasted code
    for (char c : question.substr(0, question.find('\n'))) topic += (char)std::tolower((unsigned char)c);
    for (const Lesson& l : LESSONS)
        if (contains_any(topic, l.keywords) && !contains_any(topic, l.not_words)) return &l;
    return nullptr;
}

}  // namespace wisteria
