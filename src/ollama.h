// Wisteria - find models that Ollama has already downloaded.
#pragma once

#include <string>
#include <vector>

namespace wisteria {

// "ollama:qwen2.5-coder:7b" -> path of the GGUF file in Ollama's store (read
// only; Ollama itself need not be running). Any other string is returned as is.
std::string resolve_model(const std::string& name);

// Every model in the store, as "qwen2.5-coder:7b". Empty if there is no store.
std::vector<std::string> ollama_models();

}  // namespace wisteria
