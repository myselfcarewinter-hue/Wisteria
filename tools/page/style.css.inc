R"WISTERIA(
:root {
  color-scheme: light;
  --wall: #e3ddf3; --mist: #f1eef9; --sheet: #fbfaff; --leaf: #1f3a30; --soft: #4d5f57; --line: #cdc4e4;
  --bloom: #6a4fb3; --petal: #a48fdc; --bud: #4f8a3c; --warn: #a3341f;
  --code: "Cascadia Code", Consolas, "SF Mono", Menlo, monospace;
}
* { box-sizing: border-box; }
[hidden] { display: none !important; }
body {
  margin: 0; height: 100dvh; overflow: hidden; color: var(--leaf); background: var(--mist);
  font: 1.0625rem/1.6 Candara, Optima, "Gill Sans Nova", "Segoe UI", sans-serif; font-variant-numeric: lining-nums;
  display: grid; grid-template: auto minmax(0, 1fr) auto / minmax(0, 1fr); padding: 0 clamp(1rem, 4vw, 3.5rem);
}
body[data-view="hero"] { background: linear-gradient(200deg, #ece7f8, var(--wall) 60%, #d6cdec); }
body[data-view="loading"] > :not(#scene) { visibility: hidden; }
#scene { position: fixed; inset: 0; width: 100%; height: 100%; z-index: -1; pointer-events: none; }
body[data-view="hero"] #scene { filter: blur(3px); }
body:not([data-view="hero"]) #scene, body[data-view="hero"] #strands { display: none; }
#strands { position: fixed; inset: 0; z-index: -1; overflow: hidden; pointer-events: none;
  background: radial-gradient(circle, #cfc0f3a0, #cfc0f300 60%); }
/* only transform and opacity: the graphics chip can change those without the processor */
#strands canvas { position: absolute; left: calc(50% - hypot(50vw, 50vh)); top: calc(50% - hypot(50vw, 50vh)); width: hypot(100vw, 100vh); aspect-ratio: 1;
  opacity: 0; will-change: transform, opacity; animation: drift 56s linear infinite; }
#strands canvas:nth-child(2) { animation-delay: -14s; } #strands canvas:nth-child(3) { animation-delay: -28s; } #strands canvas:nth-child(4) { animation-delay: -42s; }
@keyframes drift {
  0% { transform: scale(.3); opacity: 0; } 25%, 70% { opacity: 1; } 100% { transform: scale(1.7) rotate(14deg); opacity: 0; }
}

button { font: inherit; color: var(--leaf); background: var(--sheet); border: 1px solid var(--line); border-radius: 8px;
  padding: .3rem .8rem; cursor: pointer; }
button:hover { border-color: var(--bloom); }
button:disabled { opacity: .5; cursor: default; border-color: var(--line); }
button.plain { background: none; border-color: transparent; color: var(--soft); }
button.plain:hover { color: var(--bloom); }
:focus-visible { outline: 2px solid var(--bloom); outline-offset: 2px; }
kbd { font: inherit; font-size: .85em; color: var(--soft); background: var(--mist); border-radius: 4px; padding: .05em .4em; }
h1, h2, h3 { line-height: 1.2; text-wrap: balance; }

/* ---- the name, and the walk through the tunnel beside it */
.brand { display: flex; align-items: center; gap: .6rem; }
.brand h1 { margin: 0; font-size: 1.6rem; font-weight: 700; letter-spacing: -.01em; color: var(--bloom); cursor: default;
  user-select: none; white-space: nowrap; }
.scatter span { display: inline-block; will-change: transform; }
.arch { position: relative; flex: none; width: 1.9rem; height: 2.3rem; overflow: hidden; background: var(--petal);
  border-radius: 99rem 99rem .35rem .35rem; }
.arch img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; transform-origin: 50% 70%;
  animation: walk 16s linear infinite; }
.arch img + img { animation-delay: -8s; }
@keyframes walk {
  0% { transform: scale(1); opacity: 0; } 25%, 75% { opacity: 1; } 100% { transform: scale(2.1); opacity: 0; }
}
.arch i { position: absolute; top: -8%; width: 5%; height: 3.4%; background: #e9dcff; border-radius: 80% 10% 80% 30%;
  animation: fall 7s linear infinite; }
.arch i:nth-of-type(1) { left: 12%; } .arch i:nth-of-type(2) { left: 34%; animation-delay: -2.1s; animation-duration: 9s; }
.arch i:nth-of-type(3) { left: 52%; animation-delay: -4.4s; } .arch i:nth-of-type(4) { left: 68%; animation-delay: -1.2s; animation-duration: 8s; }
.arch i:nth-of-type(5) { left: 84%; animation-delay: -5.6s; animation-duration: 10s; } .arch i:nth-of-type(6) { left: 25%; animation-delay: -6.3s; }
@keyframes fall { to { transform: translate(180%, 3400%) rotate(520deg); } }

header { display: flex; align-items: center; gap: .5rem .8rem; padding-block: .9rem; }
.gap { flex: 1; }
#home { text-decoration: none; border-radius: 8px; padding-right: .5rem; background: #f1eef9d9; } #home h1 { cursor: pointer; }
#model { color: var(--soft); background: color-mix(in srgb, var(--sheet) 70%, transparent); }
body[data-view="hero"] header :is(.brand, #model), body[data-view="chat"] #back { display: none; }

/* ---- start page */
#hero { display: none; align-content: safe center; gap: clamp(1rem, 3.5vh, 2.4rem); overflow: auto; padding: .4rem; }
body[data-view="hero"] #hero { display: grid; }
#hero .brand { gap: clamp(.8rem, 2vw, 1.8rem); }
#hero .brand h1 { font-size: clamp(3.4rem, min(11vw, 19vh), 9rem); line-height: .95; letter-spacing: -.035em; }
#hero .arch { width: clamp(4rem, min(11vw, 18vh), 8.5rem); height: clamp(5rem, min(13.8vw, 22.5vh), 10.6rem); }
.intro { max-width: 34rem; }
.intro p { margin: 0; }
.lead { font-size: clamp(1.3rem, 2.4vw, 1.8rem); line-height: 1.25; font-weight: 700; }
#hello { margin-top: .5rem; color: #3d4f47; }
.intro figure { margin: clamp(.7rem, 2vh, 1.2rem) 0 0; padding-left: .9rem; border-left: 3px solid var(--petal); }
.intro blockquote { margin: 0; font-size: 1.15rem; font-style: italic; color: #4c3492; }
.intro figcaption { color: var(--soft); font-size: .95rem; }
.pick { display: grid; grid-template-columns: auto minmax(0, 26rem); gap: 1rem clamp(1.5rem, 5vw, 5rem); align-items: center; justify-content: start; }
#words { display: grid; justify-items: start; }
#words button { background: none; border: 0; padding: .05rem .2rem; font-weight: 700; line-height: 1.15;
  font-size: clamp(1.5rem, min(4vw, 5.4vh), 2.7rem); letter-spacing: -.02em; color: #8577ab; transition: color .2s; }
#words button.shown { color: var(--bloom); }
#picked { background: color-mix(in srgb, var(--sheet) 84%, transparent); border-radius: 12px; padding: .9rem 1.1rem; }
#picked p { margin: 0 0 .5rem; }
#picked button { text-align: left; }

/* ---- conversation: chat on the left, code on the right */
#chat { display: none; min-height: 0; }
#setup { display: none; }
body[data-view="setup"] #setup { display: block; overflow-y: auto; max-width: 46rem; width: 100%; margin: 1rem auto; grid-row: 1 / -1; padding: 1.2rem 1.6rem 1.6rem;
  background: var(--sheet); border-radius: 16px; }
body[data-view="setup"] > :is(header, form) { display: none; }
#setup h2 { margin: .8rem 0 .3rem; color: #4c3492; } #setup h3 { margin: 1.2rem 0 .3rem; font-size: 1.1rem; }
#setup li { margin: .35rem 0; } #setup a { color: var(--bloom); font-weight: 600; } #unusable { margin: .4rem 0; padding-left: 1.2rem; } #unusable b { color: var(--warn); } #unusable:empty { display: none; } #fit { font-weight: 600; }
#setup tr.fits { background: #f1eafc; font-weight: 600; }
#setup code { font: .95rem var(--code); background: var(--mist); padding: .15rem .45rem; border-radius: 6px; }
#check-again { background: var(--bloom); color: #fff; border-color: var(--bloom); margin-top: .6rem; }
#instead { padding: .5rem .8rem; background: #fff8e2; border-radius: 8px; }
body[data-view="chat"] #chat { display: flex; flex-direction: column; }
#scroll { flex: 1; min-height: 0; overflow-y: auto; scrollbar-gutter: stable; scrollbar-color: var(--petal) transparent; }
#quiz-bar { display: flex; flex-wrap: wrap; align-items: center; gap: .3rem .8rem; width: 100%; max-width: 52rem; margin: 0 auto .3rem;
  padding: .5rem .8rem .5rem 1rem; background: #fff8e2; border: 1px solid #e6d9a8; border-radius: 12px; }
#quiz-topic { color: #4c3492; } #quiz-progress { flex: 1; color: var(--soft); }
#quiz-bar button { padding: .1rem .7rem; }
#turns, #quiz-turns { max-width: 52rem; margin-inline: auto; padding-block: .5rem 1.5rem; }
body.with-panel { grid-template-columns: minmax(0, 1fr) minmax(0, 1.05fr); column-gap: 1.5rem; }
body.with-panel header { grid-column: 1 / -1; }
body.with-panel #panel { grid-column: 2; grid-row: 2 / 4; margin-bottom: 1rem; }
.turn { display: grid; grid-template-columns: 2.6rem minmax(0, 1fr); gap: .9rem .9rem; margin-top: 1.6rem; }
.question { grid-column: 1 / -1; justify-self: end; max-width: 85%; background: var(--bloom); color: #fff; white-space: pre-wrap;
  overflow-wrap: anywhere; border-radius: 16px 16px 4px 16px; padding: .55rem 1rem; max-height: 40vh; overflow-y: auto; }
.question summary { cursor: pointer; margin-top: .2rem; }
.question .snippet { color: var(--leaf); margin: .5rem 0 .2rem; white-space: normal; }
.question b { display: inline-block; margin-right: .5rem; background: #fff; color: var(--bloom); border-radius: 6px; padding: 0 .45rem; }
.flower { width: 2.6rem; display: block; margin-top: .7rem; }
.reply { min-width: 0; align-self: start; background: color-mix(in srgb, var(--sheet) 90%, transparent); border-radius: 4px 16px 16px 16px; padding: .8rem 1.1rem; }
.facts { margin: .5rem 0 0; color: var(--soft); font-size: .95rem; display: flex; flex-wrap: wrap; align-items: center; gap: .2rem .7rem; }
.facts b { font-weight: 600; color: #3d7030; }
.practice { margin-top: .9rem; padding-top: .8rem; border-top: 1px solid var(--line); }
.practice h3 { margin: 0 0 .3rem; font-size: 1.05rem; }
.practice ul { list-style: none; margin: 0; padding: 0; }
.practice li { display: flex; flex-wrap: wrap; align-items: baseline; gap: .1rem .8rem; padding: .25rem 0; }
.practice a { color: var(--bloom); font-weight: 600; } .practice span { color: var(--soft); font-size: .95rem; }
.practice button { margin-left: auto; padding: 0 .6rem; font-size: .95rem; }
.error { color: var(--warn); }

.text { overflow-wrap: anywhere; }
.text > :first-child { margin-top: 0; } .text > :last-child { margin-bottom: 0; }
.text p { margin: 0 0 .8rem; white-space: pre-line; }
.text :is(ul, ol) { margin: 0 0 .8rem; padding-left: 1.5rem; }
.text h3 { margin: 1.2rem 0 .4rem; font-size: 1.15rem; }
.text hr { border: 0; border-top: 1px solid var(--line); margin: 1.1rem 0; }
.text blockquote { margin: 0 0 .8rem; padding: .5rem .9rem; background: var(--mist); border-radius: 8px; }
.table { overflow-x: auto; margin: 0 0 1rem; }
table { border-collapse: collapse; font-size: .95rem; }
th, td { border-bottom: 1px solid var(--line); padding: .3rem .8rem .3rem 0; text-align: left; vertical-align: top; }
code, pre { font-family: var(--code); font-size: .9rem; font-variant-ligatures: none; }   /* != must look like != */
:not(pre) > code { background: var(--mist); padding: .1em .35em; border-radius: 4px; }
pre { margin: 0; line-height: 1.55; tab-size: 4; }
.snippet { position: relative; margin: 0 0 1rem; background: var(--mist); border-radius: 8px; }
.snippet pre { padding: .7rem .9rem; overflow-x: auto; }
.snippet button { position: absolute; top: .35rem; right: .35rem; padding: 0 .6rem; font-size: .85rem; opacity: 0; }
.snippet:is(:hover, :focus-within) button { opacity: 1; }
.card { display: flex; align-items: baseline; gap: .3rem .9rem; width: 100%; margin: 0 0 1rem; text-align: left; background: var(--mist); padding: .6rem .9rem; }
.card code { background: none; padding: 0; font-weight: 600; overflow-wrap: anywhere; }
.card span { color: var(--soft); font-size: .95rem; white-space: nowrap; }
.card span:last-child { margin-left: auto; color: var(--bloom); font-weight: 600; }
.card[aria-current="true"] { border-color: var(--bloom); }
.k { color: #6a4fb3; font-weight: 600; } .s { color: #3a6f2b; } .c { color: #66756d; font-style: italic; }
.n { color: #9b3568; } .f { color: #24608a; }

#panel { display: flex; flex-direction: column; min-height: 0; background: var(--sheet); border: 1px solid var(--line); border-radius: 14px; overflow: hidden; }
.bar { display: flex; flex-wrap: wrap; align-items: center; gap: .4rem .5rem; padding: .6rem .8rem; border-bottom: 1px solid var(--line); }
.bar button { padding: .1rem .7rem; }
#file { flex: 1; min-width: 6rem; font-family: var(--code); font-size: .95rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.tabs { display: flex; flex-wrap: wrap; gap: .2rem; background: var(--mist); border-radius: 8px; padding: .2rem; }
.tabs button { border-color: transparent; background: none; color: var(--soft); border-radius: 6px; }
.tabs button:is([aria-selected="true"], [aria-pressed="true"]) { background: var(--sheet); color: var(--leaf); font-weight: 600; }
#versions { margin-left: auto; }
#body { flex: 1; min-height: 0; overflow: auto; outline-offset: -2px; scrollbar-color: var(--petal) transparent; }
#body .text { padding: 1rem 1.2rem; max-width: 46rem; }
/* The editor: a see-through text box lies exactly on top of the coloured code. */
.editor { position: relative; width: max-content; min-width: 100%; min-height: 100%; }
.editor pre { padding: .8rem 1rem .8rem 0; }
.editor textarea { position: absolute; inset: 0; width: 100%; height: 100%; max-height: none; margin: 0; padding: .8rem 1rem .8rem 3.6rem;
  font: .9rem/1.55 var(--code); font-variant-ligatures: none; tab-size: 4; white-space: pre; overflow: hidden; color: transparent; caret-color: var(--bloom); }
.editor textarea::selection { background: #a48fdc66; }
#body .line { display: block; padding-left: 3.6rem; min-height: 1.55em; }
#body .line::before { content: attr(data-n); float: left; width: 2.4rem; margin-left: -3.6rem; text-align: right; color: #7c7396; user-select: none; }
#about-code { border-top: 1px solid var(--line); padding: .6rem .8rem; display: grid; gap: .5rem; }
.ask { display: flex; gap: .5rem; }
#code-question { flex: 1; min-width: 0; font: inherit; color: inherit; background: var(--mist); border: 1px solid var(--line); border-radius: 8px; padding: .3rem .7rem; }
#code-commands { display: flex; flex-wrap: wrap; gap: .4rem; } #code-commands button { padding: .1rem .7rem; }

form { width: 100%; max-width: 52rem; padding-block: .5rem .8rem; justify-self: center; }
body[data-view="hero"] form { justify-self: start; }
#note { margin: 0 0 .4rem; color: var(--warn); } #note:empty { display: none; }
.box { display: flex; align-items: end; gap: .5rem; background: var(--sheet); border: 1px solid var(--petal); border-radius: 14px; padding: .5rem; }
.box:focus-within { border-color: var(--bloom); box-shadow: 0 0 0 1px var(--bloom); }
textarea { flex: 1; min-width: 0; resize: none; border: 0; outline: 0; background: none; color: inherit; font: inherit; padding: .3rem .4rem; max-height: 30vh; }
textarea:focus-visible { outline: 0; }
::placeholder { color: #66756d; opacity: 1; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
#chip { background: #e6dff7; border-color: transparent; color: #4c3492; font-weight: 700; }
#chip::after { content: "\00d7"; margin-left: .45rem; font-weight: 400; }
#send { background: var(--bloom); border-color: var(--bloom); color: #fff; font-weight: 700; }
#context { color: var(--soft); font-size: .95rem; }
body[data-view="hero"] #context { display: none; }
body[data-view="chat"] #context { justify-self: start; padding: 0 .5rem; background: #f1eef9e6; border-radius: 6px; }

/* ---- commands */
dialog { border: 1px solid var(--line); border-radius: 16px; background: var(--sheet); color: inherit; padding: 0;
  box-shadow: 0 1.5rem 4rem #3d2b7340; max-width: calc(100vw - 2rem); }
dialog::backdrop { background: #4a388036; }
#palette { width: 54rem; margin-top: 11vh; }
#palette[open] { display: flex; flex-direction: column; max-height: 78dvh; }
#search { border: 0; outline: 0; border-bottom: 1px solid var(--line); background: none; font: inherit; font-size: 1.2rem; color: inherit; padding: .9rem 1.2rem; }
.columns { display: grid; grid-template-columns: 19rem minmax(0, 1fr); min-height: 0; flex: 1; }
#found { list-style: none; margin: 0; padding: .5rem; overflow-y: auto; border-right: 1px solid var(--line); }
#found li { padding: .45rem .7rem; border-radius: 9px; cursor: pointer; line-height: 1.35; }
#found li:hover { background: var(--mist); }
#found li[aria-selected="true"] { background: #e6dff7; }
#found b { display: block; color: var(--bloom); } #found span { color: var(--soft); font-size: .95rem; }
#found p { margin: .7rem; }
#preview { padding: 1.1rem 1.4rem; overflow-y: auto; }
#preview h2 { margin: 0 0 .2rem; font-size: 1.6rem; color: var(--bloom); }
#preview h3 { margin: 1rem 0 .2rem; font-size: 1rem; }
#preview p { margin: 0; }
#preview blockquote { margin: .3rem 0 0; padding: .6rem .9rem; background: var(--mist); border-radius: 8px; color: #3d4f47; }
#preview pre { margin: .3rem 0 0; white-space: pre-wrap; }
#preview .use { margin-top: 1.1rem; background: var(--bloom); border-color: var(--bloom); color: #fff; font-weight: 700; }
.keys { display: flex; flex-wrap: wrap; gap: .2rem 1.2rem; margin: 0; padding: .6rem 1.2rem; border-top: 1px solid var(--line); color: var(--soft); font-size: .95rem; }
#about { width: 34rem; padding: 1.4rem 1.6rem; }
#about h2 { margin: 0 0 .6rem; }
dl { display: grid; grid-template-columns: auto 1fr; gap: .3rem 1.4rem; margin: 0 0 1.2rem; }
dt { color: var(--soft); } dd { margin: 0; font-weight: 600; overflow-wrap: anywhere; }

/* ---- menus */
.menu { position: fixed; z-index: 10; min-width: 15.5rem; padding: .35rem; background: var(--sheet); border: 1px solid var(--line);
  border-radius: 12px; box-shadow: 0 .8rem 2.4rem #3d2b7333; }
.menu button { display: flex; align-items: center; gap: .6rem; width: 100%; border: 0; background: none; text-align: left; padding: .3rem .6rem; border-radius: 7px; }
.menu button:is(:hover, :focus, [aria-expanded="true"]) { background: #e6dff7; outline: 0; }
.menu button::before { content: ""; width: 1rem; color: var(--bloom); font-weight: 700; }
.menu button[aria-checked="true"]::before { content: "\2713"; }
.menu span { margin-left: auto; color: var(--soft); font-size: .9rem; }
.menu hr { border: 0; border-top: 1px solid var(--line); margin: .3rem .4rem; }

@media (max-width: 62rem) {   /* no room for two columns: the panel covers the page when asked for */
  body.with-panel { grid-template-columns: minmax(0, 1fr); }
  body.with-panel #panel { display: none; }
  body.with-panel.panel-open #panel { display: flex; position: fixed; inset: .6rem; z-index: 5; margin: 0; }
}
@media (min-width: 62.01rem) { #close-panel { display: none; } }
@media (max-width: 40rem) {
  header kbd { display: none; }
  header { flex-wrap: wrap; } header > button { padding-inline: .6rem; }
  #model, #back { order: 1; font-size: .9rem; }
  .pick, .columns { grid-template-columns: minmax(0, 1fr); }
  #words { grid-auto-flow: column; gap: .3rem .8rem; }
  #words button { font-size: 1.35rem; }
  #found { border-right: 0; border-bottom: 1px solid var(--line); max-height: 30dvh; }
  .turn { grid-template-columns: 1.3rem minmax(0, 1fr); column-gap: .5rem; } .flower { width: 1.3rem; }
}
body.still :is(.arch img, .arch i) { animation: none; }
body.still #strands canvas { animation-play-state: paused; }
body.still .arch img + img, body.still .arch i { display: none; }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
)WISTERIA"
