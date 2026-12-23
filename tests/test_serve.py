"""
The chat server, tested over real HTTP with the tiny random Qwen2 model.

Run:  cmake --build build && python tests/test_serve.py
"""

import hashlib
import http.client
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from test_qwen2 import make_model, write_gguf

ROOT = Path(__file__).resolve().parent.parent
EXE = ROOT / os.environ.get("WISTERIA_BUILD", "build") / ("wisteria-serve.exe" if sys.platform == "win32" else "wisteria-serve")
OURS = {"X-Wisteria": "1"}


def test_other_laptops(tiny: Path, check) -> None:
    """The model asked for may be missing, unusable or too large. Ollama's folder is faked."""
    with tempfile.TemporaryDirectory() as td:
        def add(name: str, data: bytes) -> None:
            digest = hashlib.sha256(data).hexdigest()
            manifest = Path(td) / "manifests/registry.ollama.ai/library" / name.replace(":", "/")
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_text(json.dumps({"layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:" + digest}]}))
            (Path(td) / "blobs").mkdir(exist_ok=True)
            (Path(td) / "blobs" / ("sha256-" + digest)).write_bytes(data)

        def start(*args: str):
            p = subprocess.Popen([str(EXE), *args, "--port", "0", "--ctx", "4000", "--threads", "2"], cwd=td, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, encoding="utf-8", env={**os.environ, "OLLAMA_MODELS": td})
            port = next((int(m[1]) for line in p.stdout if (m := re.search(r"http://127\.0\.0\.1:(\d+)", line))), None)
            threading.Thread(target=p.stdout.read, daemon=True).start()

            def ask(method: str, url: str, body: str = "") -> tuple[int, str]:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
                c.request(method, url, body.encode(), OURS)
                r = c.getresponse()
                out = r.status, r.read().decode()
                c.close()
                return out
            return p, ask, lambda: json.loads(ask("GET", "/api/state")[1])

        # --folder: do not look at the real models next to the program
        alone = ("--folder", td)
        p, ask, state = start("ollama:big:7b", *alone, "--min-size", "0")
        try:
            s = state()
            check("without any model the page still opens", ask("GET", "/")[0] == 200)
            check("and says what is missing", s["no_model"] is True and s["asked_for"] == "big:7b" and s["found"] == [] and s["memory"] > 0, s)
            status, text = ask("POST", "/api/chat", "Hi")
            check("a question is refused with a reason", status == 503 and "model" in text, (status, text))
            add("notes:latest", b"GGUF but broken")
            s = json.loads(ask("POST", "/api/find-model")[1])
            check("a model that cannot run is listed with the reason", s["no_model"] and s["found"][0]["name"] == "notes:latest"
                  and s["found"][0]["problem"], s)
            add("tiny:1b", tiny.read_bytes())
            s = json.loads(ask("POST", "/api/find-model")[1])
            check("a model installed later is found without a restart", s.get("model") == "tiny:1b" and s["asked_for"] == "big:7b", s)
            check("and answers", ask("POST", "/api/chat?temp=0&max=5", "Hi")[0] == 200 and state()["context"] > 0)
            again = json.loads(ask("POST", "/api/find-model")[1])
            check("looking again keeps a conversation", again["context"] == state()["context"] > 0, again)
        finally:
            p.kill(); p.wait()
        for name, args, want in (
            ("another model is used when the one asked for is missing", ("ollama:big:7b", "--min-size", "0"), "tiny:1b"),
            ("no name: it finds a model itself", ("--min-size", "0"), "tiny:1b"),
            ("a model that is there is used as asked, whatever its size", ("ollama:tiny:1b",), "tiny:1b"),
            ("a toy model is not chosen by itself", (), None),
            ("too little memory", ("ollama:tiny:1b", "--memory", "1"), None),
        ):
            p, ask, state = start(*args, *alone)
            try:
                s = state()
                check(name, s.get("model") == want and ("asked_for" in s) == (args[:1] == ("ollama:big:7b",) or "--memory" in args), s)
                if want is None:
                    check(name + ": says why", all(f["problem"] for f in s["found"]), s)
            finally:
                p.kill(); p.wait()


def main() -> int:
    failures = []

    def check(name: str, ok: bool, detail: object = "") -> None:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + ("" if ok else f"\n      {str(detail)[:600]}"))
        if not ok:
            failures.append(name)

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "tiny.gguf"
        model = make_model()
        model.config.max_position_embeddings = 4096   # the commands are long, and this model reads one byte per token
        write_gguf(model, path, False)
        # Port 0: the system picks a free one, and the server prints it.
        server = subprocess.Popen([str(EXE), str(path), "--port", "0", "--ctx", "4000", "--threads", "2"],
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
        try:
            log = []
            for line in server.stdout:
                log.append(line)
                if m := re.search(r"http://127\.0\.0\.1:(\d+)", line):
                    break
            else:
                check("starts", False, "".join(log))
                return 1
            port = int(m[1])
            threading.Thread(target=server.stdout.read, daemon=True).start()

            def ask(method: str, url: str, body: str = "", headers: dict = OURS) -> tuple[int, str, dict]:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
                c.request(method, url, body.encode(), headers)
                r = c.getresponse()
                out = r.status, r.read().decode("utf-8", "replace"), dict(r.getheaders())
                c.close()
                return out

            def state() -> dict:
                return json.loads(ask("GET", "/api/state")[1])

            def chat(text: str, query: str = "?temp=0&max=20") -> list[dict]:
                status, body, _ = ask("POST", "/api/chat" + query, text)
                return [{"status": status}] + ([json.loads(line) for line in body.splitlines()] if status == 200 else [])

            status, page, headers = ask("GET", "/", headers={})
            check("serves the page", status == 200 and "<title>Wisteria" in page and "text/html" in headers["Content-Type"],
                  (status, headers))
            css, js, practice = (ask("GET", url, headers={}) for url in ("/style.css", "/app.js", "/practice.js"))
            check("serves the style and the script", css[0] == js[0] == practice[0] == 200 and "text/css" in css[2]["Content-Type"]
                  and "text/javascript" in js[2]["Content-Type"], (css[2], js[2]))
            for url, kind in (("/icon.png", "image/png"), ("/wisteria.jpg", "image/jpeg")):
                got = ask("GET", url, headers={})
                check(f"serves {url}", got[0] == 200 and got[2]["Content-Type"] == kind and len(got[1]) > 1000 and url in page, got[2])
            check("the page loads nothing from the internet",
                  not re.search(r"(src|href)=.?https?:|@import|url\(.?http|fetch\(.?http", re.sub(r"<a [^>]*>", "", page) + css[1] + js[1] + practice[1]))
            policy = headers["Content-Security-Policy"]
            check("only our own files may run", "script-src 'self'" in policy and "unsafe" not in policy
                  and "<script>" not in page and "<style" not in page and " style=" not in page, policy)

            commands = json.loads(ask("GET", "/api/commands")[1])
            names = [c["name"] for c in commands]
            check("lists the commands", {"teach", "code", "explain"} <= set(names) and len(names) == len(set(names)), names)
            check("every command says what it is for, how it works, and gives an example",
                  all(c[k].strip() for c in commands for k in ("name", "summary", "purpose", "example", "instruction")), commands)
            s = state()
            check("describes the model", s["weights"] > 0 and s["bytes"] == path.stat().st_size and s["layers"] > 0
                  and s["type"] == "F32", s)
            check("starts empty", s["messages"] == [] and s["model"] == "tiny" and s["capacity"] == 4000, s)

            first = chat("Hello नमस्ते 😀")
            text = "".join(x.get("text", "") for x in first)
            done = first[-1]
            check("streams an answer and ends with statistics",
                  first[0]["status"] == 200 and done.get("done") and 0 < done["tokens"] <= 20 and len(first) > 3, first[-3:])
            s = state()
            check("remembers the conversation", [m["role"] for m in s["messages"]] == ["user", "assistant"]
                  and s["messages"][0]["text"] == "Hello नमस्ते 😀" and s["messages"][1]["text"] == text, s)
            check("counts the context", s["context"] == done["context"] > 50, (s["context"], done))
            trace = s["messages"][1]["trace"]
            check("the trace has one mark per token", 0 < len(trace) <= 20 and set(trace) <= set("01"), trace)
            second = chat("Again")
            check("the second turn only reads the new text", second[-1]["prompt_tokens"] < 40, second[-1])

            ask("POST", "/api/reset")
            plain = chat("Sort a list")
            ask("POST", "/api/reset")
            taught = chat("Sort a list", "?temp=0&max=20&mode=teach")
            check("a command adds its instruction to the prompt",
                  taught[-1]["prompt_tokens"] > plain[-1]["prompt_tokens"] + 20, (plain[-1], taught[-1]))
            s = state()
            check("but the conversation shows the question as typed, and the command",
                  [(m["text"], m["mode"]) for m in s["messages"] if m["role"] == "user"] == [("Sort a list", "teach")], s)
            # A quiz is temporary: leaving it takes the conversation back to where it was.
            before = state()
            check("a quiz answer without a quiz is refused", chat("42", "?mode=quiz-next")[0]["status"] == 400 and state() == before)
            quiz = chat("Lists", "?temp=0&max=5&mode=quiz")
            for step in ("quiz-next-skip", "quiz-end-skip", "quiz-end"):
                check(f"knows {step}", chat("no idea", f"?temp=0&max=2&mode={step}")[-1].get("done"))
            chat("42", "?temp=0&max=5&mode=quiz-next")
            during = state()
            check("a quiz continues the conversation, but is not listed as part of it",
                  quiz[-1]["context"] > before["context"] and during["messages"] == before["messages"] and during["quiz"] is True, during)
            check("leaving the quiz erases it", ask("POST", "/api/leave-quiz")[0] == 200 and state() == before and not before["quiz"], state())
            check("leaving twice does no harm", ask("POST", "/api/leave-quiz")[0] == 200 and state() == before)
            after = "".join(x.get("text", "") for x in chat("And then?", "?temp=0&max=10"))
            ask("POST", "/api/reset")
            chat("Sort a list", "?temp=0&max=20&mode=teach")
            check("and it leaves no trace in later answers",
                  "".join(x.get("text", "") for x in chat("And then?", "?temp=0&max=10")) == after)
            ask("POST", "/api/reset")
            chat("Lists", "?temp=0&max=5&mode=quiz")
            ask("POST", "/api/leave-quiz")
            check("a quiz can also come first", state()["context"] == 0 and state()["messages"] == [])
            err = chat("x" * 4000, "?mode=quiz")
            check("a quiz that does not fit does not start", "context" in err[-1].get("error", "") and not state()["quiz"], err)

            ask("POST", "/api/reset")
            check("says when an answer was cut off at the limit", chat("Hi", "?temp=0&max=1")[-1]["cut"] is True)

            check("starts over", ask("POST", "/api/reset")[0] == 200 and state()["messages"] == [] and state()["context"] == 0)
            check("same question, same answer", "".join(x.get("text", "") for x in chat("Hello नमस्ते 😀")) == text)
            ask("POST", "/api/reset")
            check("guessing ahead gives the same answer",
                  "".join(x.get("text", "") for x in chat("Hello नमस्ते 😀", "?temp=0&max=20&guess=1")) == text)
            before = state()
            err = chat("x" * 4000)
            check("a message that does not fit is explained and changes nothing",
                  "context" in err[-1].get("error", "") and state() == before, err)
            for q in ("?temp=-1", "?temp=abc", "?penalty=0.5", "?max=0", "?nonsense=1", "?mode=nope"):
                check(f"rejects {q}", chat("Hi", q)[0]["status"] == 400 and state() == before)
            check("rejects an empty message", chat("  \n")[0]["status"] == 400)

            # Other websites open in the same browser must not reach the model.
            check("rejects requests without our header", ask("POST", "/api/reset", headers={})[0] == 403 and state() == before)
            check("rejects a foreign Host (DNS rebinding)", ask("GET", "/api/state", headers={**OURS, "Host": "evil.example"})[0] == 403)
            check("gives no cross-origin permission", not any(k.lower().startswith("access-control") for k in headers))
            check("unknown page: 404", ask("GET", "/nope")[0] == 404)
            check("wrong method: 405", ask("GET", "/api/chat")[0] == 405)
            check("too large: 413", ask("POST", "/api/chat", headers={**OURS, "Content-Length": "99999999"})[0] == 413)
            with socket.create_connection(("127.0.0.1", port), timeout=10) as c:
                c.sendall(b"garbage\r\n\r\n")
                check("garbage: 400", b" 400 " in c.recv(100))

            # Browsers open spare connections and leave them silent.
            idle = [socket.create_connection(("127.0.0.1", port)) for _ in range(5)]
            t0 = time.perf_counter()
            state()
            check("silent connections block nobody", time.perf_counter() - t0 < 2)
            for c in idle:
                c.close()

            # Stop = the browser hangs up. The server must notice and keep what was said.
            ask("POST", "/api/reset")
            with socket.create_connection(("127.0.0.1", port), timeout=10) as c:
                c.sendall(b"POST /api/chat?temp=1&max=400&seed=1 HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nX-Wisteria: 1\r\n"
                          b"Content-Length: 2\r\n\r\nHi" % port)
                c.recv(200)
            deadline = time.time() + 10
            while (s := state()).get("busy") and time.time() < deadline:
                time.sleep(0.02)
            check("hanging up stops the answer and keeps the part so far",
                  not s.get("busy") and len(s["messages"]) == 2 and len(s["messages"][1]["trace"]) < 400, s.get("context"))
            check("and the conversation goes on", chat("Go on", "?temp=0&max=5")[-1].get("done"))

            p = subprocess.run([str(EXE), str(path), "--port", str(port)], capture_output=True, text=True, timeout=30)
            check("explains a port that is taken", p.returncode == 1 and "port" in p.stderr, p.stderr)
            check("still running", server.poll() is None)
            test_other_laptops(path, check)
        finally:
            server.kill()
            server.wait()
    print("\nALL PASSED" if not failures else f"\n{len(failures)} CHECK(S) FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
