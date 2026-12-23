// Wisteria - the small slice of Unicode the tokenizer needs.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace wisteria::unicode {

struct CodepointRange { uint32_t lo, hi; };

// Returned by decode_utf8 for a byte that does not start a valid sequence.
// Such bytes are treated as "other" (not letter/number/space) and kept as-is:
// byte-level BPE can encode ANY byte, so invalid UTF-8 never breaks encoding.
constexpr uint32_t kInvalid = 0xFFFFFFFF;

bool is_letter(uint32_t cp);       // \p{L}
bool is_number(uint32_t cp);       // \p{N}
bool is_whitespace(uint32_t cp);   // \s  (Unicode White_Space)

// Decode the UTF-8 sequence starting at s[i]. Sets *len to its byte length
// (1 for an invalid byte). Rejects overlong forms, surrogates and > U+10FFFF.
uint32_t decode_utf8(std::string_view s, size_t i, size_t* len);

std::string encode_utf8(uint32_t cp);

// Length of the longest prefix of s that does not end in the middle of a UTF-8
// character. A token can hold half an emoji; printing the halves separately
// shows garbage in a terminal, so streaming code holds the rest back.
size_t utf8_complete_prefix(std::string_view s);

}  // namespace wisteria::unicode
