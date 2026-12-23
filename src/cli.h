// Small helpers shared by the command line tools.
#pragma once

#include <charconv>
#include <stdexcept>
#include <string>

namespace wisteria::cli {

// Strict parsing: the WHOLE string must be a number that fits in T.
// (atoi would silently turn "hot" into 0.)
template <typename T>
T parse_num(const std::string& what, const std::string& s) {
    T v{};
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (ec != std::errc() || end != s.data() + s.size())
        throw std::runtime_error("invalid value for " + what + ": '" + s + "'");
    return v;
}

}  // namespace wisteria::cli
