// Wisteria - a very small HTTP server, for the chat page only.
//
// It listens on 127.0.0.1, so other computers cannot connect. That does not keep out
// other WEBSITES open in the same browser, so two checks do:
//   - The Host header must be this server's own address. (DNS rebinding: a website
//     points its own name at 127.0.0.1, but the browser still sends that name.)
//   - /api/ requests must carry the header X-Wisteria. A page from another site cannot
//     add one without asking us first (CORS), and we never say yes.
//
// Every request gets its own connection and thread; handlers must be thread-safe.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <string_view>

namespace wisteria::http {

struct Request {
    std::string method, path, body;
    std::map<std::string, std::string> query;     // ?a=1&b=2, not percent-decoded
    std::map<std::string, std::string> headers;   // names in lower case
};

class Response {
public:
    explicit Response(intptr_t socket) : socket_(socket) {}
    void send(int status, std::string_view type, std::string_view body);
    // Or in pieces: start, then write as often as needed. write() returns false once
    // the browser has hung up.
    void start(int status, std::string_view type);
    bool write(std::string_view data);
    bool started() const { return started_; }

private:
    intptr_t socket_;
    bool started_ = false;
};

// Serves until the process ends. Port 0 lets the system choose. on_ready gets the
// port. Throws if the port cannot be used.
void serve(uint16_t port, const std::function<void(uint16_t)>& on_ready,
           const std::function<void(const Request&, Response&)>& handler);

// `s` as a JSON string, with quotes.
std::string json_string(std::string_view s);

}  // namespace wisteria::http
