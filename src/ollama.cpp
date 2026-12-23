#include "ollama.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace wisteria {

namespace fs = std::filesystem;

static fs::path store_root() {
    const char* store = std::getenv("OLLAMA_MODELS");
    const char* home = std::getenv("USERPROFILE");
    if (!home) home = std::getenv("HOME");
    return store && *store ? fs::path(store) : fs::path(home ? home : ".") / ".ollama" / "models";
}
static fs::path library() { return store_root() / "manifests" / "registry.ollama.ai" / "library"; }

std::vector<std::string> ollama_models() {
    std::vector<std::string> names;
    std::error_code ec, ec2;
    for (fs::directory_iterator m(library(), ec), end; !ec && m != end; m.increment(ec))
        for (fs::directory_iterator t(m->path(), ec2), end2; !ec2 && t != end2; t.increment(ec2))
            names.push_back(m->path().filename().string() + ":" + t->path().filename().string());
    std::sort(names.begin(), names.end());
    return names;
}

// Ollama keeps a small JSON "manifest" per model, which lists the files it is
// made of by SHA-256 digest:
//   manifests/registry.ollama.ai/library/<name>/<tag>
//   blobs/sha256-<digest>            <- one of them is a plain GGUF file
std::string resolve_model(const std::string& name) {
    const std::string prefix = "ollama:";
    if (name.rfind(prefix, 0) != 0) return name;
    const std::string id = name.substr(prefix.size());
    const size_t colon = id.find(':');
    const std::string model = id.substr(0, colon), tag = colon == std::string::npos ? "latest" : id.substr(colon + 1);
    for (const std::string& part : {model, tag}) {   // they become file names: allow nothing that leaves the folder
        bool ok = !part.empty() && part[0] != '.';
        for (char c : part) ok = ok && (std::isalnum((unsigned char)c) || c == '.' || c == '-' || c == '_');
        if (!ok) throw std::runtime_error("bad Ollama model name '" + id + "' (expected something like qwen2.5-coder:7b)");
    }

    std::ifstream in(library() / model / tag);
    if (!in) throw std::runtime_error("Ollama has no model '" + model + ":" + tag + "' (see: ollama list)");
    const std::string json((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

    // The manifest is machine-written and tiny, so instead of a JSON parser: find
    // the model layer, then the digest inside the same {...}.
    const size_t layer = json.find("\"application/vnd.ollama.image.model\"");
    if (layer != std::string::npos) {
        const size_t open = json.rfind('{', layer), close = json.find('}', layer);
        const size_t digest = json.find("sha256:", open);
        if (digest < close && digest + 7 + 64 <= json.size()) {
            const std::string hex = json.substr(digest + 7, 64);
            if (hex.find_first_not_of("0123456789abcdef") == std::string::npos)
                return (store_root() / "blobs" / ("sha256-" + hex)).string();
        }
    }
    throw std::runtime_error("cannot understand Ollama's manifest for '" + model + ":" + tag + "'");
}

}  // namespace wisteria
