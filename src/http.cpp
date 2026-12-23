#include "http.h"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <stdexcept>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
using socklen_type = int;
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
using SOCKET = int;
using socklen_type = socklen_t;
constexpr SOCKET INVALID_SOCKET = -1;
static int closesocket(SOCKET s) { return close(s); }
#endif

#ifdef MSG_NOSIGNAL
constexpr int SEND_FLAGS = MSG_NOSIGNAL;   // a closed connection is an error code, not a signal
#else
constexpr int SEND_FLAGS = 0;
#endif

namespace wisteria::http {

constexpr size_t MAX_HEAD = 16 << 10, MAX_BODY = 1 << 20;
constexpr int TIMEOUT_S = 10;

static const char* reason(int status) {
    switch (status) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 409: return "Conflict";
        case 413: return "Content Too Large";
        case 431: return "Request Header Fields Too Large";
        default: return "Internal Server Error";
    }
}

bool Response::write(std::string_view data) {
    while (!data.empty()) {
        const auto n = ::send((SOCKET)socket_, data.data(), (int)std::min<size_t>(data.size(), 1 << 20), SEND_FLAGS);
        if (n <= 0) return false;
        data.remove_prefix((size_t)n);
    }
    return true;
}

void Response::start(int status, std::string_view type) {
    started_ = true;
    // The page may use this server's own files and API, nothing else, and no inline code.
    write("HTTP/1.1 " + std::to_string(status) + " " + reason(status) + "\r\nContent-Type: " + std::string(type) +
          "\r\nConnection: close\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n"
          "Content-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self'; "
          "img-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'\r\n\r\n");
}

void Response::send(int status, std::string_view type, std::string_view body) {
    start(status, type);
    write(body);
}

std::string json_string(std::string_view s) {
    std::string out = "\"";
    for (const char c : s) {
        if (c == '"' || c == '\\') { out += '\\'; out += c; }
        else if (c == '\n') out += "\\n";
        else if ((unsigned char)c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof buf, "\\u%04x", (unsigned)(unsigned char)c);
            out += buf;
        } else out += c;
    }
    return out + "\"";
}

static std::string lower(std::string s) {
    for (char& c : s)
        if (c >= 'A' && c <= 'Z') c = (char)(c + 32);
    return s;
}

// Reads one request. Returns 0, or the HTTP status to refuse it with (-1: say nothing).
static int read_request(SOCKET s, Request& r) {
    std::string data;
    char buf[4096];
    size_t head_end;
    const auto more = [&] {
        const auto n = recv(s, buf, sizeof buf, 0);
        if (n > 0) data.append(buf, (size_t)n);
        return n > 0;
    };
    while ((head_end = data.find("\r\n\r\n")) == std::string::npos) {
        if (data.size() > MAX_HEAD) return 431;
        if (!more()) return -1;   // hung up, or silent for too long
    }
    if (head_end > MAX_HEAD) return 431;

    // "GET /path?query HTTP/1.1", then "Name: value" lines.
    const size_t line_end = data.find("\r\n");
    const std::string line = data.substr(0, line_end);
    const size_t a = line.find(' '), b = line.rfind(' ');
    if (a == std::string::npos || b <= a + 1 || line[a + 1] != '/' || line.compare(b, 8, " HTTP/1.") != 0) return 400;
    r.method = line.substr(0, a);
    std::string target = line.substr(a + 1, b - a - 1);
    if (const size_t q = target.find('?'); q != std::string::npos) {
        for (size_t i = q + 1; i < target.size();) {
            const size_t end = std::min(target.find('&', i), target.size());
            const std::string pair = target.substr(i, end - i);
            const size_t eq = std::min(pair.find('='), pair.size());
            r.query[pair.substr(0, eq)] = eq < pair.size() ? pair.substr(eq + 1) : "";
            i = end + 1;
        }
        target.resize(q);
    }
    r.path = target;
    for (size_t i = line_end + 2; i < head_end;) {
        const size_t end = data.find("\r\n", i), colon = data.find(':', i);
        if (colon == std::string::npos || colon >= end) return 400;
        const size_t v = data.find_first_not_of(" \t", colon + 1);
        r.headers[lower(data.substr(i, colon - i))] = v < end ? data.substr(v, end - v) : "";
        i = end + 2;
    }
    if (r.headers.count("transfer-encoding")) return 400;   // browsers do not use it here
    size_t length = 0;
    if (const auto it = r.headers.find("content-length"); it != r.headers.end()) {
        const std::string& v = it->second;
        const auto [end, ec] = std::from_chars(v.data(), v.data() + v.size(), length);
        if (ec == std::errc::result_out_of_range) return 413;
        if (ec != std::errc() || end != v.data() + v.size()) return 400;
    }
    if (length > MAX_BODY) return 413;
    data.erase(0, head_end + 4);
    while (data.size() < length)
        if (!more()) return -1;
    r.body = data.substr(0, length);
    return 0;
}

static void handle(SOCKET s, const std::string& port, const std::function<void(const Request&, Response&)>& handler) {
#ifdef _WIN32
    const DWORD timeout = TIMEOUT_S * 1000;
#else
    const timeval timeout{TIMEOUT_S, 0};
#endif
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char*)&timeout, sizeof timeout);
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, (const char*)&timeout, sizeof timeout);
    Response response((intptr_t)s);
    try {
        Request r;
        int status = read_request(s, r);
        if (status == 0) {
            const std::string host = lower(r.headers["host"]);
            if (host != "127.0.0.1:" + port && host != "localhost:" + port) status = 403;
            if (r.path.rfind("/api/", 0) == 0 && !r.headers.count("x-wisteria")) status = 403;
        }
        if (status > 0) response.send(status, "text/plain", reason(status));
        else if (status == 0) handler(r, response);
    } catch (const std::exception& e) {
        if (!response.started()) response.send(500, "text/plain", e.what());
    }
#ifdef _WIN32
    shutdown(s, SD_SEND);
#else
    shutdown(s, SHUT_WR);
#endif
    closesocket(s);
}

void serve(uint16_t port, const std::function<void(uint16_t)>& on_ready,
           const std::function<void(const Request&, Response&)>& handler) {
#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) throw std::runtime_error("cannot start Windows networking");
#endif
    const SOCKET listener = socket(AF_INET, SOCK_STREAM, 0);
    if (listener == INVALID_SOCKET) throw std::runtime_error("cannot create a network socket");
    const int on = 1;
#ifdef _WIN32   // without this, Windows lets a second program take over the same port
    setsockopt(listener, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (const char*)&on, sizeof on);
#else
    setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, (const char*)&on, sizeof on);
#endif
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(port);
    socklen_type len = sizeof addr;
    if (bind(listener, (sockaddr*)&addr, sizeof addr) != 0 || listen(listener, 16) != 0 ||
        getsockname(listener, (sockaddr*)&addr, &len) != 0) {
        closesocket(listener);
        throw std::runtime_error("cannot use port " + std::to_string(port) + "; is another program using it? Try --port");
    }
    port = ntohs(addr.sin_port);
    on_ready(port);
    for (;;) {
        const SOCKET s = accept(listener, nullptr, nullptr);
        if (s == INVALID_SOCKET) continue;
        std::thread(handle, s, std::to_string(port), std::cref(handler)).detach();
    }
}

}  // namespace wisteria::http
