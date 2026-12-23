#include "tokenizer.h"

#include <algorithm>
#include <queue>
#include <stdexcept>

#include "unicode.h"

namespace wisteria {

// ----------------------------------------------------------------------------
// The GPT-2 byte <-> unicode trick
// ----------------------------------------------------------------------------
// BPE vocabularies are stored as TEXT, but we want to merge raw BYTES. GPT-2
// solves this by giving each of the 256 byte values a visible unicode
// character: printable bytes map to themselves ('a' -> 'a'), and the rest
// (control chars, space, 0x80-0xFF...) map to U+0100 onwards. That is why a
// space shows up in vocab files as 'Ġ' (U+0120) and a newline as 'Ċ'.

static std::array<uint32_t, 256> byte_to_codepoint() {
    std::array<uint32_t, 256> map{};
    std::array<bool, 256> printable{};
    for (int b = '!'; b <= '~'; ++b) printable[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) printable[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) printable[b] = true;
    uint32_t next = 256;
    for (int b = 0; b < 256; ++b) map[b] = printable[b] ? (uint32_t)b : next++;
    return map;
}

// ----------------------------------------------------------------------------
// Construction from GGUF metadata
// ----------------------------------------------------------------------------

Tokenizer::Tokenizer(const GgufFile& f) {
    const std::string_view model = f.get_string("tokenizer.ggml.model");
    if (model != "gpt2")
        throw std::runtime_error("unsupported tokenizer model '" + std::string(model) + "' (only gpt2-style BPE)");
    const GgufValue* pre = f.find("tokenizer.ggml.pre");
    const std::string_view pre_name = pre ? pre->as_string() : "default";
    qwen2_ = pre_name == "qwen2";
    if (pre_name != "smollm" && !qwen2_)
        throw std::runtime_error("unsupported pre-tokenizer '" + std::string(pre_name) +
                                 "' (implemented: smollm, qwen2)");

    // Vocabulary.
    const GgufValue& toks = f.get("tokenizer.ggml.tokens");
    tokens_.reserve(toks.arr.size());
    for (const GgufValue& v : toks.arr) tokens_.push_back(v.as_string());
    token_to_id_.reserve(tokens_.size());
    for (size_t i = 0; i < tokens_.size(); ++i) token_to_id_.emplace(tokens_[i], (int32_t)i);

    token_types_.assign(tokens_.size(), 1);
    if (const GgufValue* tt = f.find("tokenizer.ggml.token_type"))
        for (size_t i = 0; i < tt->arr.size() && i < tokens_.size(); ++i) token_types_[i] = (int32_t)tt->arr[i].as_int();

    // Byte mapping, both directions.
    const auto b2c = byte_to_codepoint();
    cp_to_byte_.fill(-1);
    for (int b = 0; b < 256; ++b) {
        cp_to_byte_[b2c[b]] = (int16_t)b;
        // Not every byte has a token: SmolLM's vocab lacks 21 bytes that never
        // occurred in training (0x04, 0xC0, 0xF5..0xFF, ...). With no
        // unknown-token configured, Hugging Face silently DROPS such bytes,
        // so we mark them -1 and skip them in bpe().
        auto it = token_to_id_.find(unicode::encode_utf8(b2c[b]));
        byte_to_id_[b] = it == token_to_id_.end() ? -1 : it->second;
    }

    // Merge rules: "left right" strings, earlier = higher priority.
    const GgufValue& merges = f.get("tokenizer.ggml.merges");
    merges_.reserve(merges.arr.size());
    for (size_t rank = 0; rank < merges.arr.size(); ++rank) {
        std::string_view m = merges.arr[rank].as_string();
        size_t sp = m.find(' ');   // byte-level tokens never contain a literal space ('Ġ' instead)
        if (sp == std::string_view::npos) throw std::runtime_error("malformed merge rule");
        auto l = token_to_id_.find(m.substr(0, sp));
        auto r = token_to_id_.find(m.substr(sp + 1));
        auto res = token_to_id_.find(std::string(m.substr(0, sp)) + std::string(m.substr(sp + 1)));
        if (l == token_to_id_.end() || r == token_to_id_.end() || res == token_to_id_.end()) continue;
        const uint64_t key = ((uint64_t)(uint32_t)l->second << 32) | (uint32_t)r->second;
        merges_.emplace(key, Merge{(int32_t)rank, res->second});   // emplace keeps the first (best) rank
    }

    // Special tokens: control (3) and user-defined (4) tokens are matched
    // verbatim. Longest first, so a longer special wins over its prefix.
    for (size_t i = 0; i < tokens_.size(); ++i)
        if ((token_types_[i] == 3 || token_types_[i] == 4) && !tokens_[i].empty())
            specials_.emplace_back(tokens_[i], (int32_t)i);
    std::sort(specials_.begin(), specials_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    bos_id_ = (int32_t)f.get_uint("tokenizer.ggml.bos_token_id", (uint64_t)-1);
    eos_id_ = (int32_t)f.get_uint("tokenizer.ggml.eos_token_id", (uint64_t)-1);
    for (const auto& [text, id] : specials_) {
        if (text == "<|im_end|>") im_end_id_ = id;
        if (text == "<|endoftext|>") endoftext_id_ = id;
    }
    if (const GgufValue* ab = f.find("tokenizer.ggml.add_bos_token")) add_bos_ = ab->u64 != 0;
}

// ----------------------------------------------------------------------------
// Stage 2: pre-tokenization
// ----------------------------------------------------------------------------
// SmolLM's pre-tokenizer, in Hugging Face terms:
//   Sequence[ Digits(individual_digits=true),
//             ByteLevel(regex = 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+) ]
// The regex is applied to each digit-split chunk SEPARATELY, so its
// lookahead never sees past a chunk boundary. We hand-code it as a scanner.

namespace {

struct Cp {
    uint32_t cp;
    size_t off, len;   // byte span in the original text
};

enum class Cls { Letter, Number, Space, Other };

Cls classify(uint32_t cp) {
    if (unicode::is_letter(cp)) return Cls::Letter;
    if (unicode::is_number(cp)) return Cls::Number;
    if (unicode::is_whitespace(cp)) return Cls::Space;
    return Cls::Other;   // includes invalid bytes
}

// The GPT-2 regex over cps[lo, hi). Calls emit(begin_index, end_index).
template <typename Emit>
void gpt2_split(const std::vector<Cp>& cps, size_t lo, size_t hi, Emit emit) {
    auto cp = [&](size_t k) { return cps[k].cp; };
    size_t i = lo;
    while (i < hi) {
        // 's 't 're 've 'm 'll 'd   (lowercase only, exactly like the regex)
        if (cp(i) == '\'' && i + 1 < hi) {
            const uint32_t c1 = cp(i + 1);
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') { emit(i, i + 2); i += 2; continue; }
            if (i + 2 < hi) {
                const uint32_t c2 = cp(i + 2);
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    emit(i, i + 3); i += 3; continue;
                }
            }
        }

        //  ?\p{L}+   |   ?\p{N}+   |   ?[^\s\p{L}\p{N}]+
        // An optional single ' ' (U+0020 only) glued to the run that follows.
        size_t k = i;
        if (cp(k) == ' ' && k + 1 < hi && classify(cp(k + 1)) != Cls::Space) ++k;
        const Cls c = classify(cp(k));
        if (c != Cls::Space) {
            size_t j = k + 1;
            while (j < hi && classify(cp(j)) == c) ++j;
            emit(i, j);
            i = j;
            continue;
        }

        // \s+(?!\S) | \s+
        // A whitespace run followed by a non-space char gives up its LAST
        // char, which then becomes the ' ' of the next word (" world").
        size_t j = i;
        while (j < hi && classify(cp(j)) == Cls::Space) ++j;
        if (j == hi || j - i == 1) { emit(i, j); i = j; }
        else { emit(i, j - 1); i = j - 1; }
    }
}

// Qwen2's regex over all of cps. Alternatives are tried in this order:
//   1  (?i:'s|'t|'re|'ve|'m|'ll|'d)      contractions, now in any case
//   2  [^\r\n\p{L}\p{N}]?\p{L}+          a word, with ANY one symbol glued in front
//   3  \p{N}                             a single digit
//   4   ?[^\s\p{L}\p{N}]+[\r\n]*        punctuation, with the line breaks after it
//   5  \s*[\r\n]+                       white space up to its last line break
//   6  \s+(?!\S) | \s+                  other white space, as in GPT-2
// Keeping line breaks together suits source code: ";\n" is one word.
template <typename Emit>
void qwen2_split(const std::vector<Cp>& cps, Emit emit) {
    const size_t n = cps.size();
    auto cp = [&](size_t k) { return k < n ? cps[k].cp : 0; };
    auto is = [&](size_t k, Cls c) { return k < n && classify(cps[k].cp) == c; };
    auto newline = [&](size_t k) { return cp(k) == '\n' || cp(k) == '\r'; };
    auto lower = [&](size_t k) { const uint32_t c = cp(k); return c >= 'A' && c <= 'Z' ? c + 32 : c; };
    for (size_t i = 0, j; i < n; i = j) {
        j = i;
        if (cp(i) == '\'') {   // 1
            const uint32_t c1 = lower(i + 1), c2 = lower(i + 2);
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') j = i + 2;
            else if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) j = i + 3;
        }
        if (j == i) {   // 2
            size_t k = i;
            if (!is(i, Cls::Letter) && !is(i, Cls::Number) && !newline(i)) ++k;
            if (is(k, Cls::Letter)) for (j = k; is(j, Cls::Letter);) ++j;
        }
        if (j == i && is(i, Cls::Number)) j = i + 1;   // 3
        if (j == i) {   // 4
            const size_t k = cp(i) == ' ' ? i + 1 : i;
            if (is(k, Cls::Other)) {
                for (j = k; is(j, Cls::Other);) ++j;
                while (newline(j)) ++j;
            }
        }
        if (j == i) {   // 5 and 6: only white space is left
            size_t end = i, last_break = i;
            for (; is(end, Cls::Space); ++end) if (newline(end)) last_break = end + 1;
            if (last_break > i) j = last_break;
            else j = end == n || end - i == 1 ? end : end - 1;
        }
        emit(i, j);
    }
}

}  // namespace

std::vector<std::string_view> Tokenizer::pre_tokenize(std::string_view text) const {
    std::vector<Cp> cps;
    for (size_t i = 0; i < text.size();) {
        size_t len;
        uint32_t c = unicode::decode_utf8(text, i, &len);
        cps.push_back({c, i, len});
        i += len;
    }

    std::vector<std::string_view> words;
    auto emit = [&](size_t a, size_t b) {
        words.push_back(text.substr(cps[a].off, cps[b - 1].off + cps[b - 1].len - cps[a].off));
    };

    if (qwen2_) {
        qwen2_split(cps, emit);
        return words;
    }

    // Digits(individual_digits): each \p{N} char is its own chunk; the
    // regex then runs on each chunk independently.
    size_t start = 0;
    for (size_t i = 0; i <= cps.size(); ++i) {
        if (i == cps.size() || unicode::is_number(cps[i].cp)) {
            if (i > start) gpt2_split(cps, start, i, emit);
            if (i < cps.size()) emit(i, i + 1);
            start = i + 1;
        }
    }
    return words;
}

// ----------------------------------------------------------------------------
// Stages 3+4: bytes -> symbols -> BPE merges
// ----------------------------------------------------------------------------

void Tokenizer::bpe(std::string_view word, std::vector<int32_t>& out) const {
    // Symbols live in a doubly linked list (over arrays) so a merge is O(1):
    // the right symbol is unlinked instead of shifting the whole array.
    std::vector<int32_t> id;
    id.reserve(word.size());
    for (char ch : word)
        if (int32_t b = byte_to_id_[(uint8_t)ch]; b >= 0) id.push_back(b);   // drop bytes with no token
    const int n = (int)id.size();
    std::vector<int> prev(n), next(n);
    for (int i = 0; i < n; ++i) {
        prev[i] = i - 1;
        next[i] = i + 1 < n ? i + 1 : -1;
    }

    // Min-heap of candidate merges ordered by (rank, position): lowest rank
    // wins; on a tie the LEFTMOST pair merges first (matches Hugging Face).
    struct Cand {
        int32_t rank;
        int left;
        int32_t left_id, right_id;   // to detect stale entries
        bool operator>(const Cand& o) const { return rank != o.rank ? rank > o.rank : left > o.left; }
    };
    std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> heap;
    auto push = [&](int l) {
        if (l < 0 || next[l] < 0) return;
        const int r = next[l];
        auto it = merges_.find(((uint64_t)(uint32_t)id[l] << 32) | (uint32_t)id[r]);
        if (it != merges_.end()) heap.push({it->second.rank, l, id[l], id[r]});
    };
    for (int i = 0; i + 1 < n; ++i) push(i);

    while (!heap.empty()) {
        const Cand c = heap.top();
        heap.pop();
        // "Lazy deletion": entries made obsolete by earlier merges are not
        // removed from the heap, just skipped when they surface.
        const int l = c.left, r = next[l];
        if (id[l] != c.left_id || r < 0 || id[r] != c.right_id) continue;

        id[l] = merges_.at(((uint64_t)(uint32_t)id[l] << 32) | (uint32_t)id[r]).result;
        id[r] = -1;                       // tombstone
        next[l] = next[r];
        if (next[r] >= 0) prev[next[r]] = l;
        push(prev[l]);                    // new pair (prev, merged)
        push(l);                          // new pair (merged, next)
    }

    for (int i = 0; i >= 0 && n > 0; i = next[i]) out.push_back(id[i]);
}

std::vector<int32_t> Tokenizer::encode(std::string_view text, bool parse_special) const {
    std::vector<int32_t> out;
    if (add_bos_ && bos_id_ >= 0) out.push_back(bos_id_);

    auto encode_plain = [&](std::string_view seg) {
        for (std::string_view w : pre_tokenize(seg)) bpe(w, out);
    };

    if (!parse_special) {
        encode_plain(text);
        return out;
    }
    size_t seg_start = 0;
    for (size_t i = 0; i < text.size();) {
        bool matched = false;
        for (const auto& [s, sid] : specials_) {
            if (text.compare(i, s.size(), s) == 0) {
                encode_plain(text.substr(seg_start, i - seg_start));
                out.push_back(sid);
                i += s.size();
                seg_start = i;
                matched = true;
                break;
            }
        }
        if (!matched) ++i;
    }
    encode_plain(text.substr(seg_start));
    return out;
}

// ----------------------------------------------------------------------------
// Decoding
// ----------------------------------------------------------------------------

std::string Tokenizer::token_bytes(int32_t id) const {
    if (id < 0 || (size_t)id >= tokens_.size()) throw std::runtime_error("token id out of range");
    const std::string_view t = tokens_[(size_t)id];
    if (token_types_[(size_t)id] == 3 || token_types_[(size_t)id] == 4) return std::string(t);   // literal text

    // Map each visible unicode char back to the byte it stands for.
    std::string out;
    for (size_t i = 0; i < t.size();) {
        size_t len;
        const uint32_t cp = unicode::decode_utf8(t, i, &len);
        if (cp < cp_to_byte_.size() && cp_to_byte_[cp] >= 0) out += (char)cp_to_byte_[cp];
        else out.append(t.substr(i, len));
        i += len;
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) out += token_bytes(id);
    return out;
}

}  // namespace wisteria
