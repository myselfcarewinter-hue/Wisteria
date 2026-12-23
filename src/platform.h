// Wisteria - small OS helpers for command-line tools.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace wisteria::platform {

// Command-line arguments as UTF-8. On Windows, argv[] is in the legacy ANSI
// code page, so a prompt like "नमस्ते" would arrive as '?????'. We re-read the
// UTF-16 command line and convert it. On other systems argv is returned as-is.
std::vector<std::string> utf8_args(int argc, char** argv);

// Make the Windows console interpret our output bytes as UTF-8. No-op elsewhere.
void enable_utf8_console();

// Ask Windows not to run this process in "Efficiency Mode". Windows 11 may treat
// a console program as background work and keep it on the slow E-cores at low
// clocks; that made our kernels 3.5x slower, seemingly at random. Affects only
// this process. Does nothing on other systems. Call at the start of main().
void disable_power_throttling();

// Read one line of UTF-8 from standard input, without the line ending. Returns
// false at end of input. (On a Windows console, std::getline loses non-ASCII.)
bool read_line(std::string& line);

// Memory of this computer in bytes; 0 if unknown.
struct Memory { uint64_t total = 0, free = 0; };
Memory memory();

}  // namespace wisteria::platform
