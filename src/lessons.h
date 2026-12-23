// Wisteria - checked worked examples for /teach and /explain.
//
// A small model knows the words of a topic but may pick the wrong example for it, or add
// up wrongly. For common topics we therefore give it the example, with every step worked
// out by a real run of the algorithm (tools/make_lessons.py). It only has to explain it.
#pragma once

#include <string_view>

namespace wisteria {

struct Lesson {
    std::string_view name;
    std::string_view keywords;   // "binary search|binary-search", lower case
    std::string_view not_words;  // with one of these it is a different problem
    std::string_view text;       // problem, steps, key idea
};

const Lesson* find_lesson(std::string_view question);   // nullptr if we have none

}  // namespace wisteria
