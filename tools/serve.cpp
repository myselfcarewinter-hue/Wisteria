// wisteria-serve: chat with a model in the browser. See USAGE below, or --help.
//
//   GET  /            the page, with /style.css, /app.js, /practice.js, /wisteria.jpg and /icon.png
//   GET  /api/commands  what /teach, /code, ... do, as JSON
//   GET  /api/state   the conversation so far, as JSON
//   POST /api/chat    body: the question. Answers with one JSON object per line:
//                     {"text":..,"guessed":0|1} per token, then {"done":true,..} or {"error":..}.
//                     Options in the URL: temp, penalty, max, seed, guess (0|1), mode (a command).
//                     Hanging up stops the answer.
//   POST /api/reset   start a new conversation
//   POST /api/find-model  look for a model again, if there was none
//   POST /api/leave-quiz  forget everything since /quiz; the conversation before it stays
//
// There is one conversation, because its KV cache takes a lot of memory.
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>

#include "chat.h"
#include "cli.h"
#include "commands.h"
#include "drafter.h"
#include "http.h"
#include "kernels.h"
#include "model_choice.h"
#include "ollama.h"
#include "platform.h"

using namespace wisteria;

static const char* const PAGE =
#include "page/index.html.inc"
    ;
static const char* const STYLE =
#include "page/style.css.inc"
    ;
static const char* const PRACTICE =
#include "page/practice.js.inc"
    ;
static const char* const SCRIPT =
#include "page/app.js.inc"
    ;
// Made by tools/page/make_images.py.
static const unsigned char LOGO[] = {
#include "page/wisteria.jpg.inc"
};
static const unsigned char ICON[] = {
#include "page/icon.png.inc"
};

// Fixed, because it is the start of the KV cache. What changes goes after the question (commands.h).
static const char* const SYSTEM =
    "You are Wisteria, a friendly coding tutor for a student who is preparing for job interviews. When you explain something, "
    "be thorough: give the idea in plain words, take a small example with real values, work through it step by step so the "
    "student sees how the values change, then show the code and say why it is written that way. Use Markdown headings, bold "
    "for key terms and short paragraphs. When only code is asked for, give only code. Never write links; you cannot check them.";

static const char* const USAGE = R"(usage: wisteria-serve [model] [options]

Chat in the browser with a ChatML model: a .gguf file, or one that Ollama has
downloaded, such as ollama:qwen2.5-coder:7b. Without a name, or if that model
cannot run here, it uses the best one it finds in Ollama and in models/.
Only this computer can open the page. Press Ctrl+C to stop.

  --port N         default 8090
  --ctx N          how many tokens a conversation can hold (default 4096)
  --draft MODEL    guess ahead with a smaller model of the same family
                   (default: lookup, which searches the conversation)
  --threads N      default: half the hardware threads, at most 8
  --kernel NAME    scalar, avx2 or avxvnni (default: best for this CPU)
  --folder DIR     look for .gguf files here instead of in models/
  --min-size N     do not choose models below N million weights (default 1000);
                   a model that you name is used whatever its size
  --memory GB      act as if the computer had this much memory
)";

struct BadRequest : std::runtime_error { using std::runtime_error::runtime_error; };

struct Options {
    SamplerConfig sampler;
    int max_tokens = 2048;
    bool guess = false;
    const Command* command = nullptr;
};

static Options parse_options(const std::map<std::string, std::string>& query) {
    Options o;
    o.sampler.temperature = 0.7f;
    o.sampler.top_p = 0.9f;
    o.sampler.seed = std::random_device{}();
    try {
        for (const auto& [k, v] : query) {
            if (k == "temp") o.sampler.temperature = cli::parse_num<float>(k, v);
            else if (k == "penalty") o.sampler.repeat_penalty = cli::parse_num<float>(k, v);
            else if (k == "seed") o.sampler.seed = cli::parse_num<uint64_t>(k, v);
            else if (k == "max") o.max_tokens = cli::parse_num<int>(k, v);
            else if (k == "guess") o.guess = cli::parse_num<int>(k, v) != 0;
            else if (k == "mode") {
                if (!(o.command = find_command(v))) throw std::runtime_error("unknown command: " + v);
            }
            else throw std::runtime_error("unknown option: " + k);
        }
        if (o.max_tokens < 1) throw std::runtime_error("max must be at least 1");
        Sampler check(o.sampler);
    } catch (const std::exception& e) {
        throw BadRequest(e.what());
    }
    return o;
}

struct Settings {
    std::string asked_for;               // the model on the command line, or empty
    std::vector<std::string> folders;
    std::string draft = "lookup";
    size_t ctx = 4096;
    uint64_t memory = 0, min_weights = 1'000'000'000;
};

// A loaded model with its conversation.
struct Engine {
    Engine(const ModelInfo& m, const Settings& s)
        : name(m.name), model(m.path), tok(model.gguf()), drafter(make_drafter(s.draft, tok, s.ctx)), chat(model, tok, s.ctx, SYSTEM) {}
    const std::string name;
    const LlamaModel model;
    const Tokenizer tok;
    const std::unique_ptr<Drafter> drafter;
    Chat chat;
};

class ChatServer {
public:
    explicit ChatServer(Settings s) : settings_(std::move(s)) { find_model(); }

    std::string status() const {   // for the terminal
        std::string s;
        if (!why_not_.empty()) s = "Cannot use " + plain_name(settings_.asked_for) + ": " + why_not_ + "\n";
        return s + (engine_ ? "Model: " + engine_->name + "\n" : "No model on this computer can run. The page explains what is needed.\n");
    }

    void handle(const http::Request& r, http::Response& out) {
        const auto file = files().find(r.path);
        const bool page = file != files().end(), state = r.path == "/api/state";
        const bool chat = r.path == "/api/chat", reset = r.path == "/api/reset";
        const bool leave = r.path == "/api/leave-quiz", find = r.path == "/api/find-model";
        if (!page && !state && !chat && !reset && !leave && !find) return out.send(404, "text/plain", "Not Found");
        if (r.method != (page || state ? "GET" : "POST")) return out.send(405, "text/plain", "Method Not Allowed");
        if (page) return out.send(200, file->second.first, file->second.second);

        // One request at a time may use the conversation. While an answer is being
        // written (maybe in another tab), say so instead of waiting.
        const std::unique_lock lock(busy_, std::try_to_lock);
        if (!lock) {
            if (state) return out.send(200, "application/json", "{\"busy\":true}");
            return out.send(409, "text/plain", "The model is still answering. Wait for it to finish, or stop it.");
        }
        if (find && !engine_) find_model();
        if (!engine_) {
            if (chat) return out.send(503, "text/plain", "There is no model on this computer that can answer. Reload the page to see what is needed.");
            return out.send(200, "application/json", no_model_json());
        }
        if (reset) engine_->chat.reset();
        if (leave) engine_->chat.end_aside();
        if (!chat) return out.send(200, "application/json", state_json());
        try {
            ask(r, out);
        } catch (const BadRequest& e) {
            out.send(400, "text/plain", e.what());
        }
    }

private:
    static std::string plain_name(const std::string& asked) {
        return asked.starts_with("ollama:") ? asked.substr(7) : std::filesystem::path(asked).stem().string();
    }

    // Load the model asked for. If it cannot run here, the best other one.
    void find_model() {
        why_not_.clear();
        found_.clear();
        if (!settings_.asked_for.empty()) {
            ModelInfo m;
            try {
                m = inspect_model(plain_name(settings_.asked_for), resolve_model(settings_.asked_for), settings_.ctx);
            } catch (const std::exception& e) {
                m.problem = e.what();   // not there
            }
            if (check_memory(m, settings_.memory) && load(m)) return;
            why_not_ = m.problem;
        }
        found_ = find_models(settings_.folders, settings_.ctx);
        for (int i; (i = choose_model(found_, settings_.memory, settings_.min_weights)) >= 0;)
            if (load(found_[(size_t)i])) return;   // if not, it has a problem now, and the next best is tried
    }

    bool load(ModelInfo& m) {
        try {
            engine_ = std::make_unique<Engine>(m, settings_);
            about_ = about_json(engine_->model, m.name);
        } catch (const std::bad_alloc&) {
            m.problem = "there is not enough free memory right now; close other programs";
        } catch (const std::exception& e) {
            m.problem = e.what();
        }
        if (!m.problem.empty()) engine_.reset();
        return engine_ != nullptr;
    }

    std::string asked_json() const {   // only if we could not do as asked
        return why_not_.empty() ? "" : ",\"asked_for\":" + http::json_string(plain_name(settings_.asked_for)) + ",\"why_not\":" + http::json_string(why_not_);
    }
    std::string no_model_json() const {
        std::string s = "{\"no_model\":true,\"memory\":" + std::to_string(settings_.memory) + asked_json() + ",\"found\":[";
        for (const ModelInfo& m : found_) {
            if (s.back() == '}') s += ',';
            s += "{\"name\":" + http::json_string(m.name) + ",\"problem\":" + http::json_string(m.problem) + "}";
        }
        return s + "]}";
    }

    // Everything that never changes: path -> content type and body.
    static const std::map<std::string, std::pair<std::string, std::string>>& files() {
        static const std::map<std::string, std::pair<std::string, std::string>> all = {
            {"/", {"text/html; charset=utf-8", PAGE}},
            {"/style.css", {"text/css; charset=utf-8", STYLE}},
            {"/app.js", {"text/javascript; charset=utf-8", SCRIPT}},
            {"/practice.js", {"text/javascript; charset=utf-8", PRACTICE}},
            {"/wisteria.jpg", {"image/jpeg", std::string((const char*)LOGO, sizeof LOGO)}},
            {"/icon.png", {"image/png", std::string((const char*)ICON, sizeof ICON)}},
            {"/api/commands", {"application/json", commands_json()}},
        };
        return all;
    }

    static std::string commands_json() {
        std::string s = "[";
        for (const Command& c : commands()) {
            if (s.back() == '}') s += ',';
            s += "{\"name\":" + http::json_string(c.name) + ",\"summary\":" + http::json_string(c.summary) +
                 ",\"purpose\":" + http::json_string(c.purpose) + ",\"example\":" + http::json_string(c.example) +
                 ",\"instruction\":" + http::json_string(c.instruction) + "}";
        }
        return s + "]";
    }

    // Facts about the model, counted from the file itself.
    static std::string about_json(const LlamaModel& model, const std::string& name) {
        uint64_t weights = 0, most = 0;
        std::map<std::string, uint64_t> by_type;
        std::string type;
        for (const TensorInfo& t : model.gguf().tensors()) {
            weights += t.n_elements;
            const GgmlTypeTraits* traits = ggml_type_traits(t.type);
            const std::string type_name = traits ? traits->name : "?";
            if ((by_type[type_name] += t.n_elements) > most) { most = by_type[type_name]; type = type_name; }
        }
        return "\"model\":" + http::json_string(name) + ",\"weights\":" + std::to_string(weights) +
               ",\"bytes\":" + std::to_string(model.gguf().file_size()) + ",\"type\":" + http::json_string(type) +
               ",\"layers\":" + std::to_string(model.config().n_layers);
    }

    std::string state_json() {
        Chat& chat_ = engine_->chat;
        std::string s = "{" + about_ + asked_json() + ",\"memory\":" + std::to_string(settings_.memory) + ",\"context\":" + std::to_string(chat_.session().size()) +
                        ",\"capacity\":" + std::to_string(chat_.session().capacity()) + ",\"quiz\":" + (chat_.in_aside() ? "true" : "false") + ",\"messages\":[";
        for (size_t i = 0; i < chat_.kept_messages(); ++i) {
            const Chat::Message& m = chat_.messages()[i];
            if (s.back() == '}') s += ',';
            s += std::string("{\"role\":\"") + (m.from_user ? "user" : "assistant") + "\",\"text\":" +
                 http::json_string(m.text) + ",\"trace\":\"" + m.trace + "\",\"mode\":\"" + m.mode + "\"}";
        }
        return s + "]}";
    }

    void ask(const http::Request& r, http::Response& out) {
        const Options o = parse_options(r.query);
        Chat& chat_ = engine_->chat;
        if (r.body.find_first_not_of(" \t\r\n") == std::string::npos) throw BadRequest("the message is empty");
        if (o.command && o.command->name.starts_with("quiz-") && !chat_.in_aside()) throw BadRequest("This quiz has ended.");
        const bool starts_quiz = o.command && o.command->name == "quiz" && !chat_.in_aside();
        if (starts_quiz) chat_.begin_aside();
        Sampler sampler(o.sampler);
        chat_.session().set_drafter(o.guess ? engine_->drafter.get() : nullptr);
        out.start(200, "application/x-ndjson; charset=utf-8");
        LlamaModel::GenerateStats st;
        try {
            chat_.ask(r.body, o.max_tokens, sampler, [&](std::string_view text, bool guessed) {
                return out.write("{\"text\":" + http::json_string(text) + ",\"guessed\":" + (guessed ? "1" : "0") + "}\n");
            }, &st, o.command);
        } catch (const std::bad_alloc&) {
            if (starts_quiz) chat_.end_aside();
            out.write("{\"error\":\"There is not enough free memory to answer. Close other programs and try again.\"}\n");
            return;
        } catch (const std::exception& e) {
            if (starts_quiz) chat_.end_aside();
            out.write("{\"error\":" + http::json_string(e.what()) + "}\n");
            return;
        }
        const size_t tokens = chat_.messages().back().trace.size();
        char buf[400];
        std::snprintf(buf, sizeof buf,
                      "{\"done\":true,\"tokens\":%zu,\"seconds\":%.3f,\"prompt_tokens\":%zu,\"prompt_seconds\":%.3f,"
                      "\"guessed\":%zu,\"context\":%zu,\"capacity\":%zu,\"cut\":%s}\n",
                      tokens, st.decode_ms / 1000, st.n_prompt, st.prefill_ms / 1000,
                      st.n_accepted, chat_.session().size(), chat_.session().capacity(),
                      tokens >= (size_t)o.max_tokens || chat_.session().size() >= chat_.session().capacity() ? "true" : "false");
        out.write(buf);
    }

    std::mutex busy_;
    const Settings settings_;
    std::unique_ptr<Engine> engine_;   // null: no model can run here
    std::string about_;                // the model's facts, as JSON members
    std::string why_not_;              // why the model asked for is not used
    std::vector<ModelInfo> found_;     // what else is here, with the reasons against it
};

int main(int argc, char** argv) {
    platform::enable_utf8_console();
    platform::disable_power_throttling();
    const std::vector<std::string> args = platform::utf8_args(argc, argv);
    for (const std::string& a : args)
        if (a == "--help" || a == "-h") { std::fputs(USAGE, stdout); return 0; }
    try {
        uint16_t port = 8090;
        Settings s;
        s.memory = platform::memory().total;
        if (!s.memory) s.memory = UINT64_MAX;   // unknown: let it try
        s.folders = {"models", (std::filesystem::path(args.at(0)).parent_path() / ".." / "models").string()};
        const bool named = args.size() > 1 && !args[1].starts_with("--");
        if (named) s.asked_for = args[1];
        ops::set_num_threads(std::clamp(std::thread::hardware_concurrency() / 2, 1u, 8u));
        for (size_t i = named ? 2 : 1; i < args.size(); i += 2) {
            const std::string& a = args[i];
            if (i + 1 >= args.size()) throw std::runtime_error("unknown argument or missing value: " + a);
            const std::string& v = args[i + 1];
            if (a == "--port") port = cli::parse_num<uint16_t>(a, v);
            else if (a == "--ctx") s.ctx = cli::parse_num<size_t>(a, v);
            else if (a == "--draft") s.draft = v;
            else if (a == "--folder") s.folders = {v};
            else if (a == "--min-size") s.min_weights = cli::parse_num<uint64_t>(a, v) * 1'000'000;
            else if (a == "--memory") s.memory = cli::parse_num<uint64_t>(a, v) << 30;
            else if (a == "--threads") ops::set_num_threads(cli::parse_num<size_t>(a, v));
            else if (a == "--kernel") select_kernels(v);
            else throw std::runtime_error("unknown argument: " + a);
        }
        ChatServer server(std::move(s));
        std::fputs(server.status().c_str(), stdout);
        http::serve(port, [](uint16_t p) {
            std::printf("Open http://127.0.0.1:%u in your browser. Press Ctrl+C to stop.\n", (unsigned)p);
            std::fflush(stdout);
        }, [&](const http::Request& r, http::Response& out) { server.handle(r, out); });
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
