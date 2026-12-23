R"WISTERIA(<!DOCTYPE html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Wisteria</title>
<link rel="icon" type="image/png" href="/icon.png">
<link rel="stylesheet" href="/style.css">
<script src="/practice.js" defer></script>
<script src="/app.js" defer></script>

<body data-view="loading">
<canvas id="scene" aria-hidden="true"></canvas>
<div id="strands" aria-hidden="true"><canvas></canvas><canvas></canvas><canvas></canvas><canvas></canvas></div>

<header>
  <a id="home" class="brand small" href="/" title="Go to the start page">
    <span class="arch" aria-hidden="true"><img src="/wisteria.jpg" alt=""><img src="/wisteria.jpg" alt=""></span>
    <h1 class="scatter">Wisteria</h1>
  </a>
  <button id="model" type="button" title="See what is running">On this computer</button>
  <button id="back" type="button" hidden>Back to your conversation</button>
  <span class="gap"></span>
  <button id="open-commands" type="button">Commands <kbd>Ctrl K</kbd></button>
  <button id="open-menu" type="button" aria-haspopup="menu" aria-expanded="false">Menu</button>
</header>

<section id="hero">
  <div class="brand">
    <span class="arch" aria-hidden="true">
      <img src="/wisteria.jpg" alt=""><img src="/wisteria.jpg" alt=""><i></i><i></i><i></i><i></i><i></i><i></i>
    </span>
    <h1 class="scatter">Wisteria</h1>
  </div>
  <div class="intro">
    <p class="lead">Hi, I’m Wisteria. Ask me for code, and I’ll help you understand it.</p>
    <p id="hello">I can teach you step by step, write the program, find the bug or quiz you before an interview.
      I live on this computer, so what you type stays here.</p>
    <figure><blockquote id="quote"></blockquote><figcaption id="author"></figcaption></figure>
  </div>
  <div class="pick">
    <div id="words" role="group" aria-label="Choose how to be answered"></div>
    <div id="picked" aria-live="polite"></div>
  </div>
</section>

<main id="setup">
  <div class="brand small"><span class="arch" aria-hidden="true"><img src="/wisteria.jpg" alt=""><img src="/wisteria.jpg" alt=""></span><h1>Wisteria</h1></div>
  <h2>I need a model before I can answer</h2>
  <p id="missing"></p>
  <ul id="unusable"></ul>
  <p id="fit"></p>
  <h3>What this website needs</h3>
  <div class="table"><table>
    <thead><tr><th>Model</th><th>Computer memory</th><th>Free disk space</th><th>Good for</th></tr></thead>
    <tbody id="sizes"></tbody>
  </table></div>
  <p>Also: 64-bit Windows 10 or 11, and a processor with AVX2 (most since 2013); without it, answers are very slow.
    You do not need a graphics card. You need the internet only to download the model.</p>
  <div id="steps">
    <h3>Get a model</h3>
    <ol>
      <li>Install <a href="https://ollama.com/download" target="_blank" rel="noopener noreferrer">Ollama</a>, a free program that downloads models.</li>
      <li>Open a terminal and run <code id="pull"></code> <button id="copy-pull" type="button">Copy</button></li>
      <li>When it has finished, choose <strong>Check again</strong>.</li>
    </ol>
  </div>
  <button id="check-again" type="button">Check again</button> <span id="checked" role="status"></span>
</main>

<main id="chat">
  <div id="quiz-bar" hidden>
    <strong id="quiz-topic"></strong>
    <span id="quiz-progress" role="status"></span>
    <button id="quiz-again" type="button">New quiz</button>
    <button id="quiz-leave" type="button" title="The quiz is erased. Your conversation stays.">Leave quiz</button>
  </div>
  <div id="scroll">
    <div id="turns" aria-live="polite" aria-busy="false"></div>
    <div id="quiz-turns" aria-live="polite" hidden></div>
  </div>
</main>

<aside id="panel" aria-label="Code panel" hidden>
  <div class="bar">
    <strong id="file"></strong>
    <button id="undo" type="button" hidden>Undo my changes</button>
    <button id="copy" type="button">Copy</button>
    <button id="download" type="button">Download</button>
    <button id="close-panel" type="button" aria-label="Close the code panel">Close</button>
  </div>
  <div class="bar">
    <div role="tablist" class="tabs">
      <button role="tab" id="tab-code" type="button" aria-controls="body">Code</button>
      <button role="tab" id="tab-notes" type="button" aria-controls="body">Full answer</button>
    </div>
    <div id="versions" class="tabs" role="group" aria-label="Code from this conversation"></div>
  </div>
  <div id="body" role="tabpanel" tabindex="0"></div>
  <div id="about-code">
    <div class="ask">
      <input id="code-question" type="text" autocomplete="off" aria-label="Ask about this code">
      <button id="code-ask" type="button">Ask</button>
    </div>
    <div id="code-commands"></div>
  </div>
</aside>

<form>
  <p id="note" role="status"></p>
  <div class="box">
    <button id="chip" type="button" hidden></button>
    <textarea id="text" rows="1" aria-label="Your question" autofocus></textarea>
    <button id="slash" type="button" aria-label="Choose a command" title="Choose a command">/</button>
    <button id="send">Send</button>
  </div>
  <span id="context"></span>
</form>

<dialog id="palette" aria-label="Commands">
  <input id="search" type="text" role="combobox" aria-expanded="true" aria-controls="found" aria-label="Search commands"
         placeholder="Search commands" autocomplete="off" spellcheck="false">
  <div class="columns">
    <ul id="found" role="listbox" aria-label="Commands"></ul>
    <div id="preview"></div>
  </div>
  <p class="keys"><span><kbd>&uarr;</kbd> <kbd>&darr;</kbd> to look</span><span><kbd>Enter</kbd> to use</span><span><kbd>Esc</kbd> to close</span></p>
</dialog>

<dialog id="about" aria-label="About this model">
  <h2>The model behind the answers</h2>
  <p id="about-text"></p>
  <p id="instead" hidden></p>
  <dl id="facts"></dl>
  <button id="close-about" type="button">Close</button>
</dialog>
</body>
</html>
)WISTERIA"
