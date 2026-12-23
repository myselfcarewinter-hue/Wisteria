#include "unicode.h"

#include <algorithm>
#include <iterator>

namespace wisteria::unicode {

#include "unicode_tables.inc"

// Binary search over sorted, non-overlapping ranges: O(log n), ~10 steps for
// the 677 letter ranges. ASCII gets a fast path since it dominates real text.
template <size_t N>
static bool in_ranges(const CodepointRange (&r)[N], uint32_t cp) {
    auto it = std::upper_bound(std::begin(r), std::end(r), cp,
                               [](uint32_t c, const CodepointRange& x) { return c < x.lo; });
    return it != std::begin(r) && cp <= std::prev(it)->hi;
}

bool is_letter(uint32_t cp) {
    if (cp < 0x80) return (cp | 0x20) >= 'a' && (cp | 0x20) <= 'z';   // |0x20 lowercases ASCII letters
    return cp != kInvalid && in_ranges(kLetterRanges, cp);
}

bool is_number(uint32_t cp) {
    if (cp < 0x80) return cp >= '0' && cp <= '9';
    return cp != kInvalid && in_ranges(kNumberRanges, cp);
}

bool is_whitespace(uint32_t cp) {
    if (cp < 0x80) return cp == ' ' || (cp >= 0x09 && cp <= 0x0D);
    return cp != kInvalid && in_ranges(kWhitespaceRanges, cp);
}

uint32_t decode_utf8(std::string_view s, size_t i, size_t* len) {
    // UTF-8 encodes a codepoint in 1-4 bytes:
    //   0xxxxxxx                                 U+0000  .. U+007F
    //   110xxxxx 10xxxxxx                        U+0080  .. U+07FF
    //   1110xxxx 10xxxxxx 10xxxxxx               U+0800  .. U+FFFF
    //   11110xxx 10xxxxxx 10xxxxxx 10xxxxxx      U+10000 .. U+10FFFF
    const auto b = [&](size_t k) { return (uint8_t)s[i + k]; };
    const uint8_t b0 = b(0);
    *len = 1;
    if (b0 < 0x80) return b0;

    size_t n;
    uint32_t cp, min;
    if ((b0 & 0xE0) == 0xC0) { n = 2; cp = b0 & 0x1F; min = 0x80; }
    else if ((b0 & 0xF0) == 0xE0) { n = 3; cp = b0 & 0x0F; min = 0x800; }
    else if ((b0 & 0xF8) == 0xF0) { n = 4; cp = b0 & 0x07; min = 0x10000; }
    else return kInvalid;                                   // stray continuation byte or 0xF8+

    if (i + n > s.size()) return kInvalid;                  // truncated sequence
    for (size_t k = 1; k < n; ++k) {
        if ((b(k) & 0xC0) != 0x80) return kInvalid;         // not a continuation byte
        cp = (cp << 6) | (b(k) & 0x3F);
    }
    // Overlong encodings (e.g. '/' as C0 AF) are a classic security bug:
    // they let "../" slip past naive filters. Reject them, and surrogates.
    if (cp < min || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return kInvalid;
    *len = n;
    return cp;
}

std::string encode_utf8(uint32_t cp) {
    std::string out;
    if (cp < 0x80) {
        out += (char)cp;
    } else if (cp < 0x800) {
        out += (char)(0xC0 | (cp >> 6));
        out += (char)(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += (char)(0xE0 | (cp >> 12));
        out += (char)(0x80 | ((cp >> 6) & 0x3F));
        out += (char)(0x80 | (cp & 0x3F));
    } else {
        out += (char)(0xF0 | (cp >> 18));
        out += (char)(0x80 | ((cp >> 12) & 0x3F));
        out += (char)(0x80 | ((cp >> 6) & 0x3F));
        out += (char)(0x80 | (cp & 0x3F));
    }
    return out;
}

size_t utf8_complete_prefix(std::string_view s) {
    // Look back at most 3 bytes for a lead byte that promises more than is there.
    for (size_t back = 1; back <= 3 && back <= s.size(); ++back) {
        const unsigned char c = (unsigned char)s[s.size() - back];
        if ((c & 0xC0) == 0x80) continue;   // continuation byte: keep looking
        const size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
        return need > back ? s.size() - back : s.size();
    }
    return s.size();
}

}  // namespace wisteria::unicode
