R"WISTERIA("use strict";
const $ = id => document.getElementById(id);
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};
const button = (text, onclick, cls) => { const b = el("button", cls, text); b.type = "button"; b.onclick = onclick; return b; };
const api = (path, options) => fetch("/api/" + path, { ...options, headers: { "X-Wisteria": "1" } });

let commands = [], about = null, ready = null;   // ready: the page has loaded
let running = null;      // the AbortController of the answer being written
let command = null;      // the command chosen for the next question
let turns = [];          // the conversation: {question, mode, text, trace, files, ...}
const FEATURED = ["teach", "code", "explain", "hint"];   // on the start page, each with its own plant

// ---- Settings, kept in this browser
const settings = { temp: "0.3", penalty: "1", guess: "1", motion: "1" };
for (const key in settings) settings[key] = localStorage.getItem("wisteria-" + key) ?? settings[key];
const wantsStill = matchMedia("(prefers-reduced-motion: reduce)");
const still = () => settings.motion === "0" || wantsStill.matches;
function set(key, value) {
  settings[key] = value;
  localStorage.setItem("wisteria-" + key, value);
  if (key === "motion") showMotion();
}

// ---- Code: colours, file names
const EXT = { cpp: "cpp", "c++": "cpp", c: "c", python: "py", py: "py", java: "java", javascript: "js", js: "js", typescript: "ts",
  ts: "ts", go: "go", rust: "rs", csharp: "cs", "c#": "cs", sql: "sql", html: "html", css: "css", bash: "sh", sh: "sh", json: "json",
  kotlin: "kt", swift: "swift", php: "php", ruby: "rb" };
const KEYWORDS = "abstract alignas and as async await auto bool boolean break case catch char class const constexpr continue def default " +
  "del delete do double elif else enum except export extends extern false False final finally float fn for foreach from func function if " +
  "impl implements import in include inline int interface is lambda let long match mut namespace new None not null nullptr NULL operator or " +
  "override package pass private protected pub public raise range return self short signed sizeof static string struct super switch " +
  "template this throw throws true True try type typedef typename union unsigned use using var virtual void while with yield";
const SQL = "select from where join inner left right on group by order having insert into values update set delete create table and or not null as distinct limit";
function highlight(code, lang) {
  const hash = /^(py|python|bash|sh|ruby|rb)$/.test(lang), sql = lang === "sql";
  const comment = hash ? "#[^\\n]*" : sql ? "--[^\\n]*" : "\\/\\/[^\\n]*|\\/\\*[^]*?(?:\\*\\/|$)|^[ \\t]*#[ \\t]*\\w+";
  const token = new RegExp(`(${comment})|("""[^]*?(?:"""|$)|"(?:\\\\.|[^"\\\\\\n])*"?|'(?:\\\\.|[^'\\\\\\n])*'?|\`[^\`]*\`?)|(\\b\\d[\\w.]*)|` +
    `(\\b(?:${(sql ? SQL : KEYWORDS).replaceAll(" ", "|")})\\b)|(\\b[A-Za-z_]\\w*(?=\\())`, sql ? "gim" : "gm");
  const out = document.createDocumentFragment();
  let at = 0;
  for (const m of code.matchAll(token)) {
    out.append(code.slice(at, m.index));
    const kind = m[1] ? (/^\s*#/.test(m[1]) && !hash ? "k" : "c") : m[2] ? "s" : m[3] ? "n" : m[4] ? "k" : "f";
    out.append(el("span", kind, m[0]));
    at = m.index + m[0].length;
  }
  out.append(code.slice(at));
  return out;
}
function fileName(code, lang, fallback) {
  const braces = !/^(py|python|rb|ruby|bash|sh|sql|html|css|json)$/.test(lang);   // "int f(int x) {"
  const names = [...code.matchAll(/\b(?:def|function|func|fn)\s+(\w+)|^[ \t]*(?:[\w:<>,*&]+[ \t]+)+[*&]?(\w+)\([^;{}]*\)[^;{}]*\{/gm)]
    .map(m => m[1] || (braces && m[2])).filter(n => n && !/^(main|if|for|while|switch|else|catch|return)$/.test(n));
  const type = code.match(/\bclass\s+(\w+)/);
  return ((type && type[1]) || names[0] || fallback) + "." + (EXT[lang] || "txt");
}
function copyText(b, text) {
  const label = b.textContent;
  navigator.clipboard.writeText(text).then(() => "Copied", () => "Select it and press Ctrl+C").then(said => {
    b.textContent = said;
    setTimeout(() => b.textContent = label, 1500);
  });
}
function save(name, text) {
  const a = el("a");
  a.href = URL.createObjectURL(new Blob([text], { type: "text/plain" }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

// ---- Answers are Markdown. Only text nodes are created, so nothing in them can run.
function inline(parent, text) {
  text = text.replace(/\\[([](.+?)\\[)\]]/g, "`$1`");   // formulas: \( O(n) \) or \[ ... \]
  for (const part of text.split(/(`[^`\n]+`|\*\*[^*\n]+\*\*)/)) {
    if (/^`[^`]+`$/.test(part)) parent.append(el("code", "", part.slice(1, -1).trim()));
    else if (/^\*\*[^*]+\*\*$/.test(part)) { const b = el("strong"); inline(b, part.slice(2, -2)); parent.append(b); }
    else if (part) parent.append(part);
  }
  return parent;
}
function prose(box, text) {
  let list = null, para = null, table = null, item = null;
  const close = () => { list = para = table = item = null; };
  for (const line of text.split("\n")) {
    let m;
    if (!line.trim()) { para = table = null; continue; }
    if (/^\s*\|/.test(line)) {
      if (/^[\s|:-]+$/.test(line)) continue;
      const cells = line.trim().replace(/^\||\|$/g, "").split("|"), first = !table;
      if (first) { close(); table = el("table"); const wrap = el("div", "table"); wrap.append(table); box.append(wrap); }
      const row = el("tr");
      for (const c of cells) row.append(inline(el(first ? "th" : "td"), c.trim()));
      table.append(row);
    } else if (/^\s*(-{3,}|\*{3,})\s*$/.test(line)) {
      close();
      box.append(el("hr"));
    } else if ((m = line.match(/^>\s?(.*)/))) {
      close();
      box.append(inline(el("blockquote"), m[1]));
    } else if ((m = line.match(/^\s*#{1,6}\s+(.*)/))) {
      close();
      box.append(inline(el("h3"), m[1].replace(/\*\*/g, "")));
    } else if ((m = line.match(/^(\s*)(?:([-*\u2022])|(\d+)[.)])\s+(.*)/))) {
      const tag = m[2] ? "ul" : "ol", nested = m[1].length > 1 && item;
      const parent = nested ? item : box;
      if (nested) {
        let sub = item.lastElementChild;
        if (!sub || sub.localName !== tag) item.append(sub = el(tag));
        sub.append(inline(el("li"), m[4]));
      } else {
        if (!list || list.localName !== tag) { close(); list = el(tag); if (m[3]) list.start = +m[3]; parent.append(list); }
        list.append(item = inline(el("li"), m[4]));
      }
      para = table = null;
    } else if (item && /^\s{2,}/.test(line)) {
      const p = el("p");
      item.append(inline(p, line.trim()));
    } else {
      if (!para) { close(); box.append(para = el("p")); } else para.append("\n");
      inline(para, line.trim());
    }
  }
}
// Splits an answer into text and code: [{text}, {code, lang, done}, ...]
function split(answer) {
  const parts = answer.split(/^([ \t]*)```/m), out = [{ text: parts[0] }];
  for (let i = 1; i < parts.length; i += 2) {
    if (i % 4 === 1) {
      const nl = parts[i + 1].indexOf("\n"), indent = parts[i].length;
      let code = nl < 0 ? "" : parts[i + 1].slice(nl + 1).replace(/\n$/, "");
      if (indent) code = code.replace(new RegExp(`^[ \\t]{1,${indent}}`, "gm"), "");
      out.push({ code, lang: (nl < 0 ? parts[i + 1] : parts[i + 1].slice(0, nl)).trim().toLowerCase(), done: i + 2 < parts.length });
    } else out.push({ text: parts[i + 1] });
  }
  return out;
}
// Long code goes to the panel and leaves a card behind; short snippets stay in the text.
function render(box, turn, all) {
  box.replaceChildren();
  turn.files = [];
  for (const part of split(turn.text)) {
    if (part.code === undefined) { prose(box, part.text); continue; }
    const lines = part.code.split("\n").length;
    if (all || (lines <= 6 && turn.mode !== "code")) {
      const pre = el("pre"), code = el("code"), wrap = el("div", "snippet");
      code.append(highlight(part.code, part.lang));
      pre.append(code);
      pre.tabIndex = 0;
      const copy = button("Copy", () => copyText(copy, part.code));
      wrap.append(pre, copy);
      box.append(wrap);
      if (all) turn.files.push(null);
      continue;
    }
    const file = { ...part, name: fileName(part.code, part.lang, turn.mode === "test" ? "tests" : "code"), turn, index: turn.files.length };
    turn.files.push(file);
    const card = button("", () => { choose(turn, file.index); document.body.classList.add("panel-open"); }, "card");
    card.append(el("code", "", file.name), el("span", "", `${lines} line${lines === 1 ? "" : "s"}`),
      el("span", "", part.done || turn !== writing ? "Open" : "Writing\u2026"));
    file.card = card;
    box.append(card);
  }
}

// ---- The code panel
let writing = null, chosen = null, follow = true, tab = "code";
const allFiles = () => turns.flatMap(t => t.files);
function choose(turn, index, byUser = true) {
  chosen = { turn, index };
  if (byUser) follow = !!writing && turn === writing && index === turn.files.length - 1;
  showPanel();
}
function showPanel() {
  const files = allFiles();
  if (follow && files.length) chosen = { turn: files.at(-1).turn, index: files.at(-1).index };
  const file = document.body.dataset.view === "chat" && chosen && chosen.turn.files[chosen.index];
  $("panel").hidden = !file;
  document.body.classList.toggle("with-panel", !!file);
  if (!file) return;
  for (const f of files) f.card.setAttribute("aria-current", f === file);
  $("file").textContent = $("file").title = file.name;
  $("tab-code").setAttribute("aria-selected", tab === "code");
  $("tab-notes").setAttribute("aria-selected", tab === "notes");
  $("versions").hidden = files.length < 2;
  $("versions").replaceChildren(...files.map((f, i) => {
    const b = button(i + 1, () => choose(f.turn, f.index));
    b.title = `${f.name}, from \u201c${f.turn.question.slice(0, 60)}\u201d`;
    b.setAttribute("aria-pressed", f === file);
    return b;
  }));
  showCodeTools(file, last(file));
  const body = $("body"), atEnd = body.scrollTop + body.clientHeight > body.scrollHeight - 60, key = file.turn.id + "/" + file.index + tab;
  const top = body.scrollTop;
  const code = codeOf(file), busy = writing === file.turn;
  if (body.dataset.key === key && editing && editing.code === code && editing.busy === busy && tab === "code") return;   // keep the caret
  editing = { code, busy };
  if (tab === "code") {
    const box = el("div", "editor"), area = el("textarea");
    area.value = code;
    area.readOnly = busy;
    area.spellcheck = false;
    area.setAttribute("aria-label", `${file.name}, you can edit it. Press Escape, then Tab, to leave.`);
    let leave = false;
    area.oninput = () => {
      edit(file, area.value);
      editing.code = area.value;
      box.firstChild.replaceWith(numbered(area.value, file.lang));
      showCodeTools(file, last(file));
    };
    area.onselect = area.onkeyup = area.onmouseup = () => showCodeTools(file, last(file));
    area.onkeydown = e => {
      if (e.key === "Tab" && !leave && !area.readOnly) { e.preventDefault(); document.execCommand("insertText", false, "    "); }   // keeps Ctrl+Z working
      leave = e.key === "Escape";
    };
    box.append(numbered(code, file.lang), area);
    body.replaceChildren(box);
  } else {
    const text = el("div", "text");
    render(text, { ...file.turn }, true);
    body.replaceChildren(text);
  }
  body.scrollTop = body.dataset.key !== key ? 0 : busy && atEnd ? body.scrollHeight : top;
  body.dataset.key = key;
}
// Code with colours and line numbers
function numbered(text, lang) {
  const pre = el("pre"), code = el("code"), whole = el("code");
  whole.append(highlight(text, lang));
  let line = el("span", "line"), n = 1;
  const next = () => { line.dataset.n = n++; code.append(line); line = el("span", "line"); };
  for (const node of whole.childNodes) {   // a comment or string may run over several lines
    node.textContent.split("\n").forEach((piece, i) => {
      if (i) next();
      if (piece) line.append(node.nodeType === 3 ? piece : el("span", node.className, piece));
    });
  }
  next();
  pre.append(code);
  return pre;
}

// ---- Changing the code, and asking about it
let editing = null;
let edits = JSON.parse(sessionStorage.getItem("wisteria-edits") || "{}");   // "turn/file" -> {from, to}; survives a reload
const last = file => allFiles().at(-1) === file;
const editKey = file => file.turn.id + "/" + file.index;
const codeOf = file => { const e = edits[editKey(file)]; return e && e.from === file.code ? e.to : file.code; };
function edit(file, text) {
  if (text === file.code) delete edits[editKey(file)]; else edits[editKey(file)] = { from: file.code, to: text };
  sessionStorage.setItem("wisteria-edits", JSON.stringify(edits));
}
function selection() {   // whole lines, because half a line says little
  const area = $("body").querySelector(".editor textarea");
  if (!area || area.selectionStart === area.selectionEnd) return null;
  const lineAt = i => area.value.slice(0, i).split("\n").length, from = lineAt(area.selectionStart), to = lineAt(area.selectionEnd - 1);
  return { from, to, text: area.value.split("\n").slice(from - 1, to).join("\n") };
}
const linesOf = s => s.from === s.to ? `line ${s.from}` : `lines ${s.from}\u2013${s.to}`;
function showCodeTools(file, isLast) {
  const chosenLines = tab === "code" && selection(), edited = codeOf(file) !== file.code;
  $("undo").hidden = !edited;
  $("code-question").placeholder = chosenLines ? `Ask about ${linesOf(chosenLines)}` : "Ask about this code, or select some lines first";
  $("code-ask").disabled = !!running;
  $("code-commands").replaceChildren(...["explain", "dryrun", "debug", "test", "optimize"].map(name => {
    const c = commands.find(c => c.name === name), b = button("/" + name, () => askAboutCode(file, isLast, "", c));
    b.title = c.summary;
    b.disabled = !!running;
    return b;
  }));
}
function askAboutCode(file, isLast, words, using) {
  if (running) return;
  const lines = selection(), code = codeOf(file), edited = code !== file.code, fence = "```";
  let question = words || (lines ? "Use these lines." : "Use this code.");
  if (lines) question += `\n\nI mean ${linesOf(lines)} of ${file.name}:\n${fence}${file.lang}\n${lines.text}\n${fence}`;
  if (edited) question += `\n\nThis is ${lines ? "the whole of " : ""}${file.name} as I changed it:\n${fence}${file.lang}\n${code}\n${fence}`;
  else if (!isLast) question += `\n\nIt is ${file.name}, which you wrote for \u201c${file.turn.question.split("\n")[0].slice(0, 120)}\u201d.`;
  else if (!lines) question += ` It is ${file.name} from your last answer.`;
  $("code-question").value = "";
  document.body.classList.remove("panel-open");
  ask(question, using);
}
const askCode = () => { const words = $("code-question").value.trim(); if (words && chosen) askAboutCode(current(), last(current()), words); };
$("code-ask").onclick = askCode;
$("code-question").onkeydown = e => { if (e.key === "Enter" && !e.isComposing) askCode(); };
$("undo").onclick = () => { edit(current(), current().code); showPanel(); };

// ---- Real problems to practise on (practice.js)
const topicOf = text => PRACTICE.find(([, words]) => words.test(text));
const PRACTISED = ["teach", "explain", "hint", "dryrun", "quiz-end", "quiz-end-skip"];
function showPractice(t) {
  if (!PRACTISED.includes(t.mode) || !t.text) return;
  const topic = t.mode.startsWith("quiz-end") ? topicOf(quiz ? quiz.about : "") : topicOf(t.question) || topicOf(t.text.slice(0, 300));
  if (!topic) return;
  const box = el("section", "practice"), list = el("ul");
  for (const [slug, title, level] of topic[2]) {
    const li = el("li"), a = el("a", "", title);
    a.href = problemUrl(slug);
    a.target = "_blank";
    a.rel = "noopener noreferrer";
    li.append(a, el("span", "", level), button("Get a hint", () => ask(`${title} (LeetCode)`, commands.find(c => c.name === "hint"))));
    list.append(li);
  }
  box.append(el("h3", "", `Practise on LeetCode: ${topic[0]}`), list);
  t.facts.after(box);
}

// ---- The flower beside each answer: petals fill rows from the top; the lowest rows narrow to a tip.
function drawFlower(canvas, trace) {
  const width = canvas.clientWidth, per = width > 30 ? 5 : 3, step = width / (per + .4), n = trace.length;
  const rows = [];
  for (let left = n, tip = 1; left > 0; tip = Math.min(tip + (rows.length % 2 ? 0 : 1), per)) {
    const size = Math.min(tip, left);
    rows.unshift(size);
    left -= size;
  }
  const height = rows.length * step * .82 + step, scale = devicePixelRatio || 1;
  canvas.style.height = height + "px";
  canvas.width = width * scale;
  canvas.height = height * scale;
  const g = canvas.getContext("2d");
  g.scale(scale, scale);
  let i = 0;
  rows.forEach((size, row) => {
    for (let k = 0; k < size; ++k, ++i) {
      const x = width / 2 + (k - (size - 1) / 2) * step + (row % 2 ? 1 : -1) * step * .12;
      g.fillStyle = trace[i] === "1" ? "#6fa65a" : "#a48fdc";
      g.beginPath();
      g.ellipse(x, step * .6 + row * step * .82, step * .36, step * .46, (k - (size - 1) / 2) * -.25, 0, 7);
      g.fill();
    }
  });
}

// ---- The conversation
function addTurn(question, mode) {
  const box = el("article", "turn"), flower = el("canvas", "flower"), reply = el("div", "reply"), answer = el("div", "text");
  const facts = el("p", "facts"), asked = el("div", "question");
  if (mode && !mode.includes("-")) asked.append(el("b", "", "/" + mode));
  for (const part of split(question)) {
    if (part.code === undefined) { asked.append(part.text.replace(/^\n+|\n+$/g, "")); continue; }
    const pre = el("pre"), code = el("code"), wrap = el("div", "snippet");
    code.append(highlight(part.code, part.lang));
    pre.append(code);
    wrap.append(pre);
    const lines = part.code.trimEnd().split("\n").length;
    if (lines <= 8) { asked.append(wrap); continue; }
    const fold = el("details");   // long code is folded, so the question stays readable
    fold.append(el("summary", "", `Show the ${lines} lines`), wrap);
    asked.append(fold);
  }
  flower.setAttribute("aria-hidden", "true");
  reply.append(answer, facts);
  box.append(asked, flower, reply);
  $(quiz ? "quiz-turns" : "turns").append(box);
  const t = { id: (quiz ? "quiz" : "") + turns.length, question, mode, text: "", trace: "", files: [], facts };
  t.drawFlower = () => drawFlower(flower, t.trace);
  t.draw = () => { render(answer, t); t.drawFlower(); };
  turns.push(t);
  return t;
}
function showFacts(t, seconds) {
  const n = t.trace.length, guessed = t.trace.split("1").length - 1;
  const speed = seconds > 0 && n > 1 ? `, ${((n - 1) / seconds).toFixed(1)} per second` : "";
  t.facts.replaceChildren(el("span", "", `${n} token${n === 1 ? "" : "s"}${speed}`));
  if (guessed) t.facts.append(el("b", "", `${guessed} guessed ahead`));
}
const showContext = (used, all) =>
  $("context").textContent = `${Math.min(used, all).toLocaleString("en")} of ${all.toLocaleString("en")} tokens used in this conversation`;
const note = text => $("note").textContent = text;

function show(view) {
  if (document.body.dataset.view === view) return;
  document.body.dataset.view = view;
  placeholder();
  showPanel();
  $("back").hidden = !turns.length;
  if (view === "chat") {   // nothing could be measured while it was hidden
    turns.forEach(t => t.drawFlower());
    $("scroll").scrollTop = $("scroll").scrollHeight;
  }
  startScene();
}
function setRunning(controller) {
  running = controller;
  $("send").textContent = running ? "Stop" : "Send";
  $("turns").setAttribute("aria-busy", !!running);
}

async function ask(question, using) {
  if (running) return;
  if (using && using.name === "quiz" && (!quiz || quiz.n)) return startQuiz(question);
  note("");
  show("chat");
  const t = addTurn(question, using ? using.name : ""), scroll = $("scroll");
  const nearEnd = () => scroll.scrollTop + scroll.clientHeight > scroll.scrollHeight - 120, toEnd = () => scroll.scrollTop = scroll.scrollHeight;
  t.facts.textContent = "Reading your question\u2026";
  writing = t;
  follow = true;
  setRunning(new AbortController());
  toEnd();
  let frame = 0, error = "", result = null;
  const paint = () => { frame = 0; const down = nearEnd(); t.draw(); showPanel(); if (down) toEnd(); };
  try {
    const query = new URLSearchParams({ temp: settings.temp, penalty: settings.penalty, guess: settings.guess });
    if (using) query.set("mode", using.name);
    const r = await api("chat?" + query, { method: "POST", body: question, signal: running.signal });
    if (!r.ok) throw new Error(await r.text());
    const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
    for (let rest = "";;) {
      const { value, done } = await reader.read();
      if (done) break;
      const lines = (rest + value).split("\n");
      rest = lines.pop();
      for (const line of lines) {
        const m = JSON.parse(line);
        if (m.error) error = m.error;
        else if (m.done) result = m;
        else {
          if (!t.trace) t.facts.textContent = "Writing\u2026";
          t.text += m.text;
          t.trace += m.guessed;
          frame ||= requestAnimationFrame(paint);
        }
      }
    }
    if (!result && !error) error = "The connection to Wisteria was lost. Check that it is still running, then reload this page.";
  } catch (e) {
    if (e.name !== "AbortError") error = e instanceof TypeError ? "Cannot reach Wisteria. Start wisteria-serve again, then reload this page." : e.message;
  }
  cancelAnimationFrame(frame);
  writing = null;
  setRunning(null);
  paint();
  if (t.trace || !error) showFacts(t, result && result.seconds); else t.facts.textContent = "";
  const full = /context/.test(error) || (result && result.context >= result.capacity);
  if (full) {
    t.facts.append(el("span", "error", "This conversation is full."), quiz ? button("Leave the quiz", () => leaveQuiz()) : button("Start a new one", newChat));
  } else if (error) t.facts.append(el("span", "error", error));
  else if (!result) t.facts.append("Stopped");
  else if (result.cut) t.facts.append("Stopped at the length limit", button("Continue", () => ask("Continue exactly where you stopped.")));
  if (error && !t.trace && !$("text").value) { $("text").value = question; choosePlain(commands.includes(using) ? using : null); grow(); }   // nothing was answered: give it back
  if (result && !error) { quizStep(t); showPractice(t); }
  if (nearEnd()) toEnd();
  if (result) showContext(result.context, result.capacity);
  else setTimeout(async () => {   // stopped: the server needs a moment to notice
    try { const s = await (await api("state")).json(); if (!s.busy) showContext(s.context, s.capacity); } catch { }
  }, 700);
}

// ---- A quiz is temporary. It is asked and answered beside the conversation, and the server
//      forgets it when it ends (Chat::end_aside), so the next one starts on a clean page.
const QUESTIONS = 5;
const GAVE_UP = /^\W*(i\s+)?(don.?t|do not|no)\s+(know|idea)/i;   // then there is nothing to mark
let quiz = null;
async function startQuiz(topic) {
  if (running) return;
  const again = quiz && quiz.about;
  if (quiz) await leaveQuiz(false);
  const recent = turns.slice(-3).map(t => t.question).reverse().join("\n");   // the newest question decides
  const known = topicOf(topic || again || recent);
  if (!topic && !again && !recent) {
    useCommand(commands.find(c => c.name === "quiz"));
    return note("Type what the quiz should be about, such as \u201clinked lists\u201d.");
  }
  const name = known ? known[0] : (topic || again || turns.at(-1).question).split("\n")[0].slice(0, 60);
  quiz = { about: topic || again || recent, name, n: 0, marks: { correct: 0, partly: 0, not: 0 }, done: false, turns, chosen };
  turns = [];
  chosen = null;
  $("quiz-turns").replaceChildren();
  showQuiz();
  await ask(topic || (again ? `Quiz me on ${name} again, with different questions.` : `Quiz me on what we have been talking about: ${name}.`), { name: "quiz" });
}
function showQuiz() {
  $("quiz-bar").hidden = $("quiz-turns").hidden = !quiz;
  $("turns").hidden = !!quiz;
  placeholder();
  if (!quiz) return;
  const { correct, partly, not } = quiz.marks;
  const marks = correct + partly + not ? `${correct} correct, ${partly} partly, ${not} to revise` : "";
  $("quiz-topic").textContent = `Quiz: ${quiz.name}`;
  $("quiz-progress").textContent = quiz.done ? `Finished. ${marks}. The marks are the model\u2019s guess, so compare with the right answers.` : `Question ${Math.max(quiz.n, 1)} of ${QUESTIONS}${marks && ". " + marks}`;
  $("quiz-again").hidden = !quiz.done;
}
function quizStep(t) {   // after a complete answer from the model
  if (!quiz || !t.text) return;
  if (t.mode === "quiz") quiz.n = 1;
  if (t.mode.startsWith("quiz-")) {
    const mark = t.text.match(/\bMark:?\W*(partly|not|incorrect|correct)/i);
    if (t.mode.endsWith("-skip")) ++quiz.marks.not;
    else if (mark) ++quiz.marks[mark[1].toLowerCase().replace("incorrect", "not")];
    if (t.mode.startsWith("quiz-end")) quiz.done = true; else ++quiz.n;
  }
  showQuiz();
}
async function postWhenFree(path) {   // after a stop, the server needs a moment to notice
  for (let i = 0; ; ++i) {
    const r = await api(path, { method: "POST" });
    if (r.status !== 409 || i === 100) return r;
    await new Promise(r => setTimeout(r, 100));
  }
}
async function leaveQuiz(view = true) {
  if (!quiz) return;
  if (running) running.abort();
  while (running) await new Promise(r => setTimeout(r, 30));
  try { await postWhenFree("leave-quiz"); } catch { /* the next message explains it */ }
  ({ turns, chosen } = quiz);
  quiz = null;
  note("");
  $("quiz-turns").replaceChildren();
  showQuiz();
  showPanel();
  if (view) show(turns.length ? "chat" : "hero");
  turns.forEach(t => t.drawFlower());
  $("scroll").scrollTop = $("scroll").scrollHeight;
  try { const s = await (await api("state")).json(); if (!s.busy) showContext(s.context, s.capacity); } catch { }
}
$("quiz-leave").onclick = () => leaveQuiz();
$("quiz-again").onclick = () => startQuiz("");
addEventListener("pagehide", () => { if (quiz) api("leave-quiz", { method: "POST", keepalive: true }); });
addEventListener("pageshow", e => { if (e.persisted) location.reload(); });

// ---- No model can run here: say what is missing, and what to do
const SIZES = [   // memory: the least that works, in GB as Windows counts it
  { name: "qwen2.5-coder:1.5b", least: 3.2, memory: "4 GB", disk: "1 GB", use: "Short code, simple explanations" },
  { name: "qwen2.5-coder:3b", least: 4.3, memory: "6 GB", disk: "2 GB", use: "Better explanations" },
  { name: "qwen2.5-coder:7b", least: 6.9, memory: "8 GB (16 GB is better)", disk: "5 GB", use: "Full lessons and quizzes" },
];
function showSetup(s) {
  const here = s.memory / 2 ** 30, best = SIZES.findLast(m => m.least <= here), known = here < 1e6;
  const found = s.found.some(f => f.name === s.asked_for) || !s.asked_for ? s.found : [{ name: s.asked_for, problem: s.why_not }, ...s.found];
  $("missing").textContent = (s.found.length ? "I looked at the models on this computer, but none of them can be used:" : "There is no AI model on this computer that I can use.");
  $("unusable").replaceChildren(...found.map(f => {
    const li = el("li");
    li.append(el("b", "", f.name), ": " + f.problem);
    return li;
  }));
  $("sizes").replaceChildren(...SIZES.map(m => {
    const tr = el("tr", m === best ? "fits" : "");
    tr.append(...[m.name, m.memory, m.disk, m.use].map(x => el("td", "", x)));
    return tr;
  }));
  $("steps").hidden = !best;
  $("fit").textContent = !known ? "" : best ? `This computer has ${here.toFixed(1)} GB of memory, so ${best.name} is the right size for it.`
    : `This computer has ${here.toFixed(1)} GB of memory. That is not enough to write answers: the smallest useful model needs 4 GB.`;
  if (best) $("pull").textContent = "ollama pull " + best.name;
  show("setup");
}
$("copy-pull").onclick = () => copyText($("copy-pull"), $("pull").textContent);
$("check-again").onclick = async () => {
  $("check-again").disabled = true;
  $("checked").textContent = "Looking\u2026";
  try { await api("find-model", { method: "POST" }); } catch { /* load() explains it */ }
  await load();
  $("check-again").disabled = false;
  $("checked").textContent = "Still no model that can run here.";
};

async function load() {
  try {
    if (!commands.length) { commands = await (await api("commands")).json(); showWords(); }
    let s = await (await api("state")).json();
    if (s.busy) { show("chat"); $("context").textContent = "Another tab is still getting an answer"; setTimeout(load, 1000); return; }
    if (s.no_model) return showSetup(s);
    if (s.quiz) {   // left by closing or reloading the page
      await postWhenFree("leave-quiz");
      s = await (await api("state")).json();
    }
    about = s;
    showModel();
    $("turns").replaceChildren();
    turns = [];
    chosen = null;
    follow = true;
    show(s.messages.length ? "chat" : "hero");
    let t;
    for (const m of s.messages) {
      if (m.role === "user") t = addTurn(m.text, m.mode);
      else { t.text = m.text; t.trace = m.trace; t.draw(); showFacts(t); showPractice(t); }
    }
    showPanel();
    showContext(s.context, s.capacity);
    $("scroll").scrollTop = $("scroll").scrollHeight;
  } catch {
    show("chat");
    note("Cannot reach Wisteria. Start wisteria-serve again, then reload this page.");
  }
}
async function newChat() {
  if (running) return;
  await leaveQuiz(false);
  edits = {};
  sessionStorage.removeItem("wisteria-edits");
  try {
    const r = await postWhenFree("reset");
    if (!r.ok) return note(await r.text());
  } catch { /* load() explains it */ }
  note("");
  document.body.classList.remove("panel-open");
  await load();
  $("text").focus();
}

// ---- What is running: one click away, on "On this computer"
const billions = n => n >= 1e9 ? `${(n / 1e9).toFixed(1)} billion` : `${Math.round(n / 1e6)} million`;
const gigabytes = n => n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : `${Math.round(n / 1e6)} MB`;
function showModel() {
  $("about-text").textContent = `${about.model} writes the answers. Wisteria is the engine that runs it: it reads the model file, does all the ` +
    "arithmetic on the processor and picks each next token. There is no cloud service behind it.";
  $("instead").hidden = !about.asked_for;
  $("instead").textContent = `${about.asked_for} was asked for, but cannot be used here: ${about.why_not}. This is the best other model on this computer.`;
  const facts = { Model: about.model, Weights: billions(about.weights), "Size on disk": gigabytes(about.bytes), "Mostly stored as": about.type,
    Layers: about.layers, "Conversation limit": about.capacity.toLocaleString("en") + " tokens" };
  $("facts").replaceChildren(...Object.entries(facts).flatMap(([k, v]) => [el("dt", "", k), el("dd", "", v)]));
}
$("model").onclick = () => $("about").showModal();
$("home").onclick = async e => {   // the conversation is kept, and an answer being written goes on; a quiz ends
  if (e.ctrlKey || e.metaKey || e.shiftKey) return;
  e.preventDefault();
  await leaveQuiz(false);
  showQuote();
  show("hero");
};
$("back").onclick = () => show("chat");
const QUOTES = [
  ["What I cannot create, I do not understand.", "Richard Feynman"],
  ["Programs must be written for people to read, and only incidentally for machines to execute.", "Abelson and Sussman"],
  ["Simplicity is prerequisite for reliability.", "Edsger Dijkstra"],
  ["The purpose of computing is insight, not numbers.", "Richard Hamming"],
  ["Talk is cheap. Show me the code.", "Linus Torvalds"],
];
let quote = Math.floor(Math.random() * QUOTES.length);
function showQuote() {   // the next one on every visit
  const [words, author] = QUOTES[quote++ % QUOTES.length];
  $("quote").textContent = `\u201c${words}\u201d`;
  $("author").textContent = author;
}
$("close-about").onclick = () => $("about").close();

// ---- Writing a question
const text = $("text");
let typed = "";   // the word that turned into the command, to give back on Backspace
const grow = () => { text.style.height = "auto"; text.style.height = text.scrollHeight + "px"; };
function placeholder() {
  const hero = document.body.dataset.view === "hero";
  text.placeholder = quiz && !command ? (quiz.done ? "Ask about the quiz, or leave it" : "Type your answer. \u201cI don\u2019t know\u201d is fine too") : command ? `Try: ${command.example.split("\n")[0]}` : hero ? "What do you want to code? Type / for commands" : "Ask a follow-up, or type / for commands";
}
function choosePlain(c) {
  command = c || null;
  $("chip").hidden = !command;
  if (command) { $("chip").textContent = "/" + command.name; $("chip").title = `${command.summary}. Click to remove.`; }
  placeholder();
  if (command && FEATURED.includes(command.name)) showWord(command.name);
  document.querySelectorAll("#words button").forEach(b => b.setAttribute("aria-pressed", !!command && b.dataset.name === command.name));
}
function useCommand(c) { typed = ""; choosePlain(c); text.focus(); }
text.oninput = () => {
  note("");
  if (text.value === "/") { text.value = ""; openPalette(); return; }
  // "/teach ..." always works; "teach", "code" and "explain" also work without the slash.
  const m = !command && (text.value.match(/^\/(\w+)\s/) || (typed !== text.value.split(" ")[0] && text.value.match(/^(teach|code|explain)\s/i)));
  const c = m && commands.find(c => c.name === m[1].toLowerCase());
  if (c) { typed = m[0].trim(); choosePlain(c); text.value = text.value.slice(m[0].length); }
  else if (!text.value) typed = "";
  grow();
};
text.onkeydown = e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!running) submit(); }
  if (e.key === "Backspace" && command && !text.selectionStart && !text.selectionEnd) {
    e.preventDefault();
    choosePlain(null);
    text.value = (typed && !typed.startsWith("/") ? typed + " " : "") + text.value;
    text.setSelectionRange(typed.length, typed.length);
    grow();
  }
};
async function submit() {
  await ready;   // a command typed before the list has arrived would be sent as plain text
  let question = text.value.trim();
  const word = !command && question.match(/^\/(\w+)$|^(teach|code|explain)$/i);
  if (word || /^\/\w+\s/.test(question)) {
    const name = question.replace(/^\//, "").split(/\s/)[0].toLowerCase(), c = commands.find(c => c.name === name);
    if (!c) return note(`There is no /${name} command. Press Ctrl+K to see them all.`);
    useCommand(c);
    text.value = question = question.replace(/^\/?\w+\s*/, "");
  }
  if (!question && command && command.name === "quiz") { choosePlain(null); return startQuiz(""); }
  if (!question && command && turns.some(t => t.text)) question = "Use your last answer.";
  if (!question) return;
  const using = command || (quiz && quiz.n && !quiz.done ? { name: (quiz.n < QUESTIONS ? "quiz-next" : "quiz-end") + (GAVE_UP.test(question) ? "-skip" : "") } : null);
  text.value = typed = "";
  choosePlain(null);
  grow();
  ask(question, using);
}
document.querySelector("form").onsubmit = e => { e.preventDefault(); running ? running.abort() : submit(); };
$("chip").onclick = () => useCommand(null);
$("slash").onclick = $("open-commands").onclick = () => openPalette();

// ---- Start page: the big words
function showWords() {
  $("words").replaceChildren(...FEATURED.map(name => {
    const b = button(name[0].toUpperCase() + name.slice(1), () => useCommand(command && command.name === name ? null : commands.find(c => c.name === name)));
    b.dataset.name = name;
    b.setAttribute("aria-pressed", "false");
    b.onmouseenter = b.onfocus = () => showWord(name);
    b.onmouseleave = () => { if (command && FEATURED.includes(command.name)) showWord(command.name); };
    return b;
  }));
  showWord(FEATURED[0]);
}
function showWord(name) {
  if (plant.name === name && $("picked").firstChild) return;
  const c = commands.find(c => c.name === name);
  document.querySelectorAll("#words button").forEach(b => b.classList.toggle("shown", b.dataset.name === name));
  plant = { name, before: plant.name, since: performance.now() };
  $("picked").replaceChildren(el("p", "", c.purpose), button(`Try: ${c.example}`, () => ask(c.example, c)));
  if (still()) drawScene(0);
}

// ---- All commands: click one to read what it is for and how it works
const palette = $("palette"), search = $("search");
let found = [], at = 0;
function openPalette() {
  if (palette.open) return;
  search.value = "";
  palette.showModal();
  find();
  search.focus();
}
function find() {
  const q = search.value.replace(/^\//, "").trim().toLowerCase();
  const score = c => c.name.startsWith(q) ? 0 : (c.name + c.summary).toLowerCase().includes(q) ? 1 : c.purpose.toLowerCase().includes(q) ? 2 : 3;
  found = commands.filter(c => score(c) < 3).sort((a, b) => score(a) - score(b));
  at = 0;
  $("found").replaceChildren(...found.map((c, i) => {
    const li = el("li");
    li.id = "command-" + c.name;
    li.setAttribute("role", "option");
    li.append(el("b", "", "/" + c.name), el("span", "", c.summary));
    li.onclick = () => { at = i; look(); search.focus(); };
    li.ondblclick = () => pick(c);
    return li;
  }));
  if (!found.length) $("found").append(el("p", "", "No command matches. Try \u201cbug\u201d, \u201cfaster\u201d or \u201cinterview\u201d."));
  look();
}
function look() {
  const c = found[at], box = $("preview");
  [...$("found").querySelectorAll("li")].forEach((li, i) => li.setAttribute("aria-selected", i === at));
  if (!c) { box.replaceChildren(); search.removeAttribute("aria-activedescendant"); return; }
  search.setAttribute("aria-activedescendant", "command-" + c.name);
  $("command-" + c.name).scrollIntoView({ block: "nearest" });
  box.replaceChildren(el("h2", "", "/" + c.name), el("p", "", c.summary + "."), el("h3", "", "What it is for"), el("p", "", c.purpose),
    el("h3", "", "How it works"), el("p", "", "Wisteria adds this to your question before the model reads it:"), el("blockquote", "", c.instruction),
    el("h3", "", "Example"), el("pre", "", `/${c.name} ${c.example}`), button(`Use /${c.name}`, () => pick(c), "use"));
  box.scrollTop = 0;
}
function pick(c) { palette.close(); useCommand(c); }
search.oninput = () => {
  const c = /\s$/.test(search.value) && commands.find(c => c.name === search.value.replace(/^\//, "").trim().toLowerCase());
  c ? pick(c) : find();
};
search.onkeydown = e => {
  const step = { ArrowDown: 1, ArrowUp: -1 }[e.key];
  if (step && found.length) { e.preventDefault(); at = (at + step + found.length) % found.length; look(); }
  if (e.key === "Enter" && !e.isComposing) { e.preventDefault(); if (found[at]) pick(found[at]); }
};
for (const d of [palette, $("about")]) d.addEventListener("mousedown", e => {   // a click outside closes it
  const r = d.getBoundingClientRect();
  if (e.target === d && (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom)) d.close();
});

// ---- The menu, with submenus and shortcuts
const asMarkdown = () => turns.map(t => `## ${t.mode ? `/${t.mode} ` : ""}${t.question}\n\n${t.text}\n`).join("\n");
const lastCode = () => allFiles().at(-1);
const radio = (key, options) => Object.entries(options).map(([label, value]) =>
  ({ label, role: "menuitemradio", checked: +settings[key] === +value, run: () => set(key, value) }));
const toggle = (label, key) => ({ label, role: "menuitemcheckbox", checked: settings[key] === "1", run: () => set(key, settings[key] === "1" ? "0" : "1") });
const menuItems = () => [
  { label: "New conversation", run: newChat, off: !!running || !turns.length },
  { label: "All commands", keys: "Ctrl K", run: openPalette },
  null,
  { label: "Copy last code", keys: "Alt C", run: copyLast, off: !lastCode() },
  { label: "Save conversation as", off: !turns.length, items: () => [
    { label: "Markdown", keys: "Alt S", run: saveMarkdown },
    { label: "JSON", run: () => save("wisteria-chat.json", JSON.stringify(turns.map(({ question, mode, text }) => ({ command: mode, question, answer: text })), null, 2)) },
  ] },
  null,
  { label: "Answer style", items: () => radio("temp", { "Precise": "0.3", "Balanced": "0.7", "Creative": "1.1" }) },
  { label: "Avoid repeating", items: () => radio("penalty", { "Off": "1", "A little": "1.1", "A lot": "1.3" }) },
  toggle("Guess ahead (faster)", "guess"),
  toggle("Moving background", "motion"),
  null,
  { label: "About this model", run: () => $("about").showModal() },
];
function copyLast() { if (lastCode()) navigator.clipboard.writeText(codeOf(lastCode())).then(() => note("Copied " + lastCode().name), () => note("The browser did not allow copying.")); setTimeout(() => note(""), 2000); }
function saveMarkdown() { if (turns.length) save("wisteria-chat.md", asMarkdown()); }

const opener = $("open-menu");
let menus = [];
function closeMenus(from = 0) {
  for (const m of menus.splice(from)) { m.owner.setAttribute("aria-expanded", "false"); m.box.remove(); }
}
function openMenu(owner, items, focus) {
  const level = menus.findIndex(m => m.box.contains(owner)) + 1;
  closeMenus(level);
  const box = el("div", "menu"), r = owner.getBoundingClientRect();
  box.setAttribute("role", "menu");
  box.setAttribute("aria-label", owner.firstChild.textContent);
  for (const item of items) {
    if (!item) { box.append(el("hr")); continue; }
    const b = button(item.label, () => {
      if (item.items) return openMenu(b, item.items(), true);
      closeMenus();
      opener.focus();
      item.run();
    });
    b.setAttribute("role", item.role || "menuitem");
    if (item.role) b.setAttribute("aria-checked", item.checked);
    if (item.items) { b.setAttribute("aria-haspopup", "menu"); b.setAttribute("aria-expanded", "false"); b.append(el("span", "", "\u203a")); }
    if (item.keys) b.append(el("span", "", item.keys));
    b.disabled = !!item.off;
    b.onmouseenter = () => { if (item.items && !item.off) openMenu(b, item.items(), false); else closeMenus(level + 1); };
    box.append(b);
  }
  document.body.append(box);
  const w = box.offsetWidth, h = box.offsetHeight;
  let x = level ? r.right + 2 : r.right - w, y = level ? r.top - 6 : r.bottom + 6;
  if (level && x + w > innerWidth - 8) x = r.left - w - 2;
  if (level && x < 8) { x = Math.max(8, r.right - w); y = r.bottom; }   // a phone: below it
  box.style.left = Math.max(8, x) + "px";
  box.style.top = Math.max(8, Math.min(y, innerHeight - h - 8)) + "px";
  owner.setAttribute("aria-expanded", "true");
  menus.push({ box, owner });
  if (focus) box.querySelector("button:enabled").focus();
  box.onkeydown = e => {
    const all = [...box.querySelectorAll("button:enabled")], i = all.indexOf(document.activeElement);
    const to = { ArrowDown: i + 1, ArrowUp: i - 1 + all.length, Home: 0, End: all.length - 1 }[e.key];
    if (to !== undefined) all[to % all.length].focus();
    else if (e.key === "ArrowRight" && document.activeElement.hasAttribute("aria-haspopup")) document.activeElement.click();
    else if (e.key === "Escape" || (e.key === "ArrowLeft" && level)) { closeMenus(level); owner.focus(); }
    else if (e.key === "Tab") { closeMenus(); return; }
    else return;
    e.preventDefault();
    e.stopPropagation();
  };
}
opener.onclick = e => { menus.length ? closeMenus() : openMenu(opener, menuItems(), true); e.stopPropagation(); };
document.addEventListener("pointerdown", e => { if (menus.length && !e.target.closest(".menu, #open-menu")) closeMenus(); });
document.addEventListener("keydown", e => {
  const key = e.key.toLowerCase();
  if ((e.ctrlKey || e.metaKey) && key === "k") { e.preventDefault(); closeMenus(); palette.open ? palette.close() : openPalette(); }
  if (e.altKey && !e.ctrlKey && key === "c") { e.preventDefault(); copyLast(); }
  if (e.altKey && !e.ctrlKey && key === "s") { e.preventDefault(); saveMarkdown(); }
});

// ---- Panel buttons
const current = () => chosen.turn.files[chosen.index];
$("copy").onclick = () => copyText($("copy"), codeOf(current()));
$("download").onclick = () => save(current().name, codeOf(current()));
$("close-panel").onclick = () => document.body.classList.remove("panel-open");
for (const name of ["code", "notes"]) $("tab-" + name).onclick = () => { tab = name; showPanel(); };

// ---- The name: letters jump away from the pointer and fall back into place
for (const name of document.querySelectorAll(".scatter")) {
  const letters = [...name.textContent].map(c => ({ box: el("span", "", c), x: 0, y: 0, turn: 0, vx: 0, vy: 0, vturn: 0 }));
  name.setAttribute("aria-label", name.textContent);
  name.replaceChildren(...letters.map(l => (l.box.setAttribute("aria-hidden", "true"), l.box)));
  let moving = false, before = 0;
  const step = now => {
    const dt = Math.min((now - before) / 1000, .033);
    before = now;
    moving = false;
    for (const l of letters) {   // a spring pulls each letter home
      for (const [p, v, pull, drag] of [["x", "vx", 130, 9], ["y", "vy", 130, 9], ["turn", "vturn", 110, 8]]) {
        l[v] += (-pull * l[p] - drag * l[v]) * dt;
        l[p] += l[v] * dt;
        if (Math.abs(l[p]) > .05 || Math.abs(l[v]) > 1) moving = true;
      }
      l.box.style.transform = moving ? `translate(${l.x}px, ${l.y}px) rotate(${l.turn}deg)` : "";
    }
    if (moving) requestAnimationFrame(step);
  };
  name.onpointermove = e => {
    if (still()) return;
    const size = parseFloat(getComputedStyle(name).fontSize), home = name.getBoundingClientRect();
    for (const l of letters) {
      const x = home.left + l.box.offsetLeft - name.offsetLeft + l.box.offsetWidth / 2 - e.clientX, y = home.top + home.height / 2 - e.clientY;
      const near = 1 - Math.hypot(x, y) / (size * .75);
      if (near <= 0 || Math.hypot(l.vx, l.vy) > size * 3) continue;
      const push = near * size * 5, angle = Math.atan2(y, x) + (Math.random() - .5);
      l.vx += Math.cos(angle) * push;
      l.vy += Math.sin(angle) * push - size;
      l.vturn += (Math.random() - .5) * 900 * near;
    }
    if (!moving) { moving = true; before = performance.now(); requestAnimationFrame(step); }
  };
}

// ---- The background. Start page: window light on a wall, with the shadow of a plant.
//      It is drawn small and stretched, which is soft and cheap.
//      Conversation: dark filaments drifting outwards. They are drawn once, on a few
//      layers; the style sheet then moves the layers. The graphics chip does that alone, so
//      it stays smooth while the model keeps the processor busy.
const scene = $("scene"), pen = scene.getContext("2d");
let plant = { name: "", before: "", since: 0 }, sceneTimer = 0;
const random = seed => () => (seed = (seed * 16807) % 2147483647) / 2147483647;

function leaf(x, y, angle, length, width) {
  const c = Math.cos(angle), s = Math.sin(angle), to = (a, b) => [x + a * c - b * s, y + a * s + b * c];
  pen.beginPath();
  pen.moveTo(x, y);
  pen.bezierCurveTo(...to(length * .3, -width), ...to(length * .75, -width * .8), ...to(length, 0));
  pen.bezierCurveTo(...to(length * .75, width * .8), ...to(length * .3, width), x, y);
  pen.fill();
}
function stem(points, width) {
  pen.lineWidth = width;
  pen.beginPath();
  pen.moveTo(...points[0]);
  pen.quadraticCurveTo(...points[1], ...points[2]);
  pen.stroke();
}
const PLANTS = {   // u is a hundredth of the picture's height; the light is centred on 0, 0
  teach(u, t) {   // wisteria: hanging clusters that narrow to a tip
    const r = random(7);
    for (let i = 0; i < 6; ++i) {
      const x = (i - 2.5) * 19 * u + r() * 5 * u, long = (58 + r() * 40) * u, sway = Math.sin(t * .7 + i) * 4 * u;
      stem([[x, -60 * u], [x, -60 * u + long / 2], [x + sway, -60 * u + long]], .7 * u);
      for (let k = 0; k < 90; ++k) {
        const d = k / 90, wide = (1 - d) ** .7 * Math.min(1, d * 6 + .4) * 6.5 * u;
        leaf(x + sway * d * d + (r() - .5) * 2 * wide, -58 * u + long * d, .6 + r() * 2, 4.2 * u, 1.9 * u);
      }
    }
  },
  code(u, t) {   // bamboo: straight, jointed, regular
    const r = random(23);
    for (let i = 0; i < 5; ++i) {
      const x = (i - 2) * 24 * u + r() * 6 * u, lean = (Math.sin(t * .5 + i * 2) * 2.5 + 5) * u;
      for (let k = 0; k < 6; ++k) {
        const y = (55 - k * 21) * u, x0 = x + lean * k / 2;
        stem([[x0, y], [x0, y - 10 * u], [x0 + lean / 2, y - 19.5 * u]], 2.8 * u);
        for (let n = 0; n < 3; ++n) leaf(x0 + lean / 2, y - 20 * u, (r() < .5 ? .5 : 2.5) + r() * .5 + Math.sin(t + k + n) * .06, (15 + r() * 9) * u, 1.9 * u);
      }
    }
  },
  explain(u, t) {   // a fig: broad leaves, each with room around it
    const r = random(5), sway = Math.sin(t * .5) * 2 * u;
    stem([[45 * u, 62 * u], [12 * u + sway, 5 * u], [-22 * u + sway, -56 * u]], 2.2 * u);
    for (let i = 0; i < 11; ++i) {
      const d = i / 10, x = (45 - 67 * d) * u + sway * d, y = (52 - 104 * d) * u, side = i % 2 ? -.35 : -2.5;
      leaf(x, y, side + Math.sin(t * .8 + i) * .07 + r() * .3, (32 - 9 * d) * u, (13 - 3 * d) * u);
    }
  },
  hint(u, t) {   // ferns: thin, a glimpse
    for (let f = 0; f < 4; ++f) {
      const bend = Math.sin(t * .6 + f * 1.7) * .05 + (f - 1.5) * .42;
      let x = (f - 1.5) * 12 * u, y = 58 * u, a = -1.57 + bend * .3;
      for (let k = 0; k < 30; ++k) {
        const size = 15 * Math.sin(Math.PI * (k + 3) / 34) * u;
        leaf(x, y, a - 1.2, size, 1.5 * u);
        leaf(x, y, a + 1.2, size, 1.5 * u);
        x += Math.cos(a) * 3.4 * u; y += Math.sin(a) * 3.4 * u; a += bend * .055;
      }
    }
  },
};
function drawWall(now) {
  const w = scene.width, h = scene.height, u = Math.min(h, w * .9) / 100, t = now / 1000;
  pen.save();
  pen.translate(w * (w > h ? .72 : .6), h * .44);
  pen.transform(1, -.22, .3, 1, 0, 0);   // the sun comes in at an angle
  const glow = pen.createLinearGradient(-50 * u, 0, 55 * u, 0);
  glow.addColorStop(0, "#fff8e200");
  glow.addColorStop(.25, "#fff8e2e8");
  glow.addColorStop(1, "#fffbf0");
  pen.fillStyle = glow;
  for (const x of [-49, 2]) for (const y of [-47, 2]) pen.fillRect(x * u, y * u, 47 * u, 45 * u);
  pen.globalCompositeOperation = "source-atop";   // shadows fall only where there is light
  pen.fillStyle = pen.strokeStyle = "#6a4fb3";
  const mix = still() ? 1 : Math.min((now - plant.since) / 700, 1);
  for (const [name, strength] of [[plant.before, 1 - mix], [plant.name, mix]]) {
    if (!PLANTS[name] || strength <= 0) continue;
    pen.globalAlpha = strength * .5;
    PLANTS[name](u, t);
  }
  pen.restore();
}
const layers = [...$("strands").children];
let layerSize = 0;
function drawStrands() {
  const size = Math.ceil(Math.hypot(innerWidth, innerHeight) / 2);   // half the resolution is enough
  if (size === layerSize) return;
  layerSize = size;
  layers.forEach((canvas, layer) => {
    canvas.width = canvas.height = size;
    const ink = canvas.getContext("2d"), r = random(layer * 7919 + 11), reach = size / 2, N = 24, COUNT = 13;
    ink.translate(reach, reach);
    for (let i = 0; i < COUNT; ++i) {
      const angle = (i + r() * .8) / COUNT * 6.283, long = .24 + r() * .3, start = .2 + r() * (.76 - long);
      const bend = (r() - .5) * .8, wide = .6 + r() * .9, green = r() < .16, points = [];
      for (let k = 0; k <= N; ++k) {
        const d = k / N, far = (start + d * long) * reach, a = angle + bend * (d - .5) + Math.sin(d * 5 + i) * .03;
        points.push([Math.cos(a) * far, Math.sin(a) * far]);
      }
      const color = ink.createLinearGradient(...points[0], ...points[N]);
      color.addColorStop(0, green ? "#2f6b1f" : "#3f2593");
      color.addColorStop(1, green ? "#5b9a45" : "#84309c");
      ink.fillStyle = color;
      for (const [thick, alpha] of [[5, .13], [1.3, .85]]) {   // a glow, and the thread inside it
        const sides = [[], []];
        points.forEach(([x, y], k) => {
          const [x0, y0] = points[Math.max(k - 1, 0)], [x1, y1] = points[Math.min(k + 1, N)], step = Math.hypot(x1 - x0, y1 - y0) || 1;
          const half = Math.sin(Math.PI * k / N) ** 1.5 * thick * wide * size / 620;
          const nx = -(y1 - y0) / step * half, ny = (x1 - x0) / step * half;
          sides[0].push([x + nx, y + ny]);
          sides[1].unshift([x - nx, y - ny]);
        });
        ink.globalAlpha = alpha;
        ink.beginPath();
        for (const q of sides.flat()) ink.lineTo(...q);
        ink.fill();
      }
    }
  });
}
function drawScene(now) {
  const w = Math.ceil(innerWidth / 3), h = Math.ceil(innerHeight / 3);
  if (scene.width !== w || scene.height !== h) { scene.width = w; scene.height = h; } else pen.clearRect(0, 0, w, h);
  drawWall(now);
}
function startScene() {
  clearTimeout(sceneTimer);
  if (document.body.dataset.view !== "hero") return drawStrands();
  if (still()) return drawScene(20000);
  const tick = () => {
    if (!document.hidden) requestAnimationFrame(drawScene);
    sceneTimer = setTimeout(tick, 40);
  };
  tick();
}
function showMotion() { document.body.classList.toggle("still", still()); startScene(); }
wantsStill.addEventListener("change", showMotion);
addEventListener("resize", () => { turns.forEach(t => t.drawFlower()); startScene(); closeMenus(); });

showQuote();
showMotion();
ready = load();
)WISTERIA"
