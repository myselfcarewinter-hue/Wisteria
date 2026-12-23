// Which checked example does a question get?
#include <string>

#include "check.h"
#include "lessons.h"

static std::string topic(std::string_view question) {
    const wisteria::Lesson* l = wisteria::find_lesson(question);
    return l ? std::string(l->name) : "";
}

int main() {
    test_case("the topic decides the example, and a similar name gets none", [] {
    CHECK(topic("Variable-size sliding window in Java") == "variable-size sliding window");
    CHECK(topic("FIXED size sliding window") == "fixed-size sliding window");
    CHECK(topic("teach me Binary Search") == "binary search");
    // a similar name is a different topic: a wrong example is worse than none
    CHECK(topic("binary search tree in C++") == "");
    CHECK(topic("implement a queue using stacks") == "");
    CHECK(topic("stack vs heap memory") == "");
    CHECK(topic("full stack development") == "");
    CHECK(topic("what is a stack?") == "stacks (matching brackets)");
    CHECK(topic("fixed and variable sliding windows") == "");
    CHECK(topic("virtual functions") == "");
    CHECK(topic("") == "");
    CHECK(topic("sliding window maximum") == "");
    CHECK(topic("How does a hash map handle collisions?") == "");
    CHECK(topic("dynamic programming: longest common subsequence") == "");
    CHECK(topic("Reverse a list\n\nbinary search is in this pasted code") == "");   // only the first line is the topic
    });
    test_case("only complete lessons", [] {
        for (const char* q : {"kadane", "two sum", "bfs", "merge sort", "coin change", "prefix sum", "two pointers", "detect a cycle", "reverse a linked list"}) {
            const wisteria::Lesson* l = wisteria::find_lesson(q);
            CHECK(l && l->text.starts_with("Problem: ") && l->text.find("Key idea: ") != std::string_view::npos && l->text.find("Exercise: ") != std::string_view::npos);
        }
    });
    return test_summary();
}
