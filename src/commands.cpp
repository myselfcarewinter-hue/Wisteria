#include "commands.h"

namespace wisteria {

const std::vector<Command>& commands() {
    static const std::vector<Command> all = {
        {"teach", "A full lesson, from the idea to the code",
         "For learning something properly. You get the idea, an example worked step by step with real values, the code "
         "with its reasons, and an exercise. It is the longest answer.",
         "Variable-size sliding window in Java",
         "Teach me this in detail, like a patient tutor. Use the programming language I named, or C++ if I named none. "
         "Use these Markdown headings:\n"
         "## 1. Understand the concept\nWhat it is in plain words, and which kind of problem it solves.\n"
         "## 2. A small example\nState one problem and give a small input with real values.\n"
         "## 3. Step by step\nWork through that input by hand, without tables. Write each step like this: a bold title that says "
         "what happens (**Step 2: Expand again**), then one line with the current values (Window = [2, 3], sum = 5), then one "
         "sentence on what we decide and why. Finish with **The key idea** as two or three bullets.\n"
         "## 4. The code\nThe complete program in one code block. Then go through its important lines and say why each is needed.\n"
         "## 5. Complexity and common mistakes\nTime and space with the reason, then two mistakes beginners make.\n"
         "## 6. Your turn\nOne short exercise on the same technique. State only the task, never its answer, and stop there."},
        {"code", "Only the code, no explanation",
         "For when you already know the concept and just need the program.",
         "Reverse a linked list in C++",
         "Reply with one code block that contains the complete code, and nothing else. No introduction, no explanation, "
         "no text after the code."},
        {"explain", "The code, and the concept behind it",
         "For understanding how something works. You get the code first, then the concept, a worked example, the cost and "
         "the usual mistakes.",
         "How does a hash map handle collisions?",
         "Explain this in detail. Use the programming language I named, or C++ if I named none. First show the complete code "
         "in one code block. Then use Markdown headings for: the concept in plain words; how the code works, part by part; one "
         "small example with real values, worked step by step so that I see every variable change; time and space complexity "
         "with the reason; two common mistakes; and when to use something else instead."},
        {"hint", "Questions that lead you to the idea",
         "For practice problems. You get three questions to think about, and the solving stays with you.",
         "Find two numbers in an array that add up to a target",
         "Do not solve this. I am practising, and you are my tutor. Reply with only three numbered questions, one sentence "
         "each, that make me think about: 1. a tiny example, 2. what work is repeated in the obvious approach, 3. what "
         "could be remembered to avoid it. Do not name a data structure and do not write code."},
        {"debug", "Find the bug and fix it",
         "For code that crashes or gives wrong answers. Paste the code, and say what goes wrong if you know.",
         "Why does this crash?\n\nint* f() { int x = 5; return &x; }",
         "Find the bug in this code. Say in one or two sentences what is wrong and which input shows it. Then give the "
         "corrected code in one code block, and list what you changed."},
        {"dryrun", "Run the code by hand, line by line",
         "For seeing how the variables change. Useful before an interview, where you may be asked to do this on paper.",
         "Bubble sort on [5, 1, 4]",
         "Do a dry run. Show the code in one code block, choose a small input, and trace it in a Markdown table with one "
         "row per step and one column per variable. End with the final output."},
        {"optimize", "Make it faster or use less memory",
         "For code that works but is slow. It compares the cost before and after.",
         "Check whether an array has duplicates, using two loops",
         "Improve the time or memory use of this. State the current complexity and what makes it slow. Then give the "
         "faster code in one code block, its new complexity, and what it costs in return."},
        {"test", "Write test cases, with the edge cases",
         "For checking code before you hand it in. It looks for the inputs that usually break things.",
         "A function that checks whether a string is a palindrome",
         "Write tests for this in one code block that can be run as it is. Cover the normal case, empty input, the "
         "smallest and largest cases, and unusual input. After the code, say in one line each what the tests check."},
        {"convert", "Rewrite it in another language",
         "For moving between languages. Name the language and paste the code.",
         "To Python:\n\nfor (int i = 0; i < n; i++) sum += a[i];",
         "Rewrite this code in the language I named, in one code block, the way an experienced programmer in that "
         "language would write it. Then list the differences between the two languages that matter here."},
        {"quiz", "Five interview questions, one at a time",
         "For placement practice. It asks about the topic you are on, or one you name, checks each answer and goes on to a "
         "harder question. A quiz is temporary: it is erased when you leave it, and your conversation stays.",
         "Pointers and references in C++",
         "You are interviewing me about this topic. Ask me question 1 of 5: one short, easy question that I can answer in a "
         "few sentences. Write only the question, without a hint or the answer."},
    };
    return all;
}

// The later steps of a quiz. The page uses them; they are not in the list of commands.
// The mark comes last on purpose: asked to mark first, the 7B passed true statements that did not
// answer the question. Writing the right answer and comparing first makes that much rarer.
#define MARKING \
    "That was my answer to your last question. Now write these parts in your own words. First write **Right answer:** and explain " \
    "the right answer to your question in two to four sentences. Then write **Your answer:** and say in one sentence whether mine " \
    "says the same thing, or is about something else. Then write **Mark:** and only one of these: Correct, Partly correct, Not " \
    "correct. Correct means it has the main idea, even if it is short. Not correct means it is wrong or does not answer the " \
    "question, even if it is true. Put an empty line between the parts. "
#define SKIP \
    "I cannot answer your last question. Write **Right answer:** and teach me the answer in two to four sentences. "
static const std::vector<Command> QUIZ_STEPS = {
    {"quiz-next", "", "", "",
     MARKING "Last, write the heading ### Next question and under it one question about the same topic that you have not asked yet, a little harder than the last, without its answer."},
    {"quiz-next-skip", "", "", "",
     SKIP "Last, write the heading ### Next question and under it one question about the same topic that you have not asked yet, a little harder than the last, without its answer."},
    {"quiz-end", "", "", "",
     MARKING "Last, write the heading ### What to revise and under it two or three points I should study, based on my answers. The quiz is over, so ask nothing more."},
    {"quiz-end-skip", "", "", "",
     SKIP "Last, write the heading ### What to revise and under it two or three points I should study, based on my answers. The quiz is over, so ask nothing more."},
};
#undef MARKING
#undef SKIP

const Command* find_command(std::string_view name) {
    for (const Command& c : commands())
        if (c.name == name) return &c;
    for (const Command& c : QUIZ_STEPS)
        if (c.name == name) return &c;
    return nullptr;
}

}  // namespace wisteria
