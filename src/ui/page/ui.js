"use strict";
// The page of `pyroclast ui`. File names, logs and answers only ever become text (textContent), never HTML.
const $ = id => document.getElementById(id);
const el = (tag, cls, ...kids) => { const e = document.createElement(tag); if (cls) e.className = cls; e.append(...kids.filter(k => k != null)); return e; };
const put = (e, text) => { if (e.textContent !== text) e.textContent = text; };
const show = (e, on) => { e.hidden = !on; };
const button = (text, cls, go) => { const b = el("button", cls, text); b.type = "button"; b.onclick = go; return b; };
const num = n => Math.round(n).toLocaleString("en-US");
const speed = n => n >= 100 ? num(n) : n.toFixed(1);
const time = s => s < 60 ? `${s < 10 ? s.toFixed(1) : Math.round(s)} s` : `${Math.floor(s / 60)} min ${Math.floor(s % 60)} s`;
const gib = b => b / 2 ** 30;
const size = b => gib(b) >= 1 ? `${gib(b).toFixed(1)} GiB` : `${Math.max(1, Math.round(b / 2 ** 20))} MiB`;

const MONO = getComputedStyle(document.documentElement).getPropertyValue("--mono"), still = matchMedia("(prefers-reduced-motion: reduce)");
let state = null, models = [], scanning = false, folders = [], options = null;

// ---------------------------------------------------------------- questions to the program
async function get(path) { const r = await fetch(path); if (!r.ok) throw new Error(await r.text()); return r.json(); }
async function post(path, body) {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || `It did not work (${r.status}).`);
  return j;
}
function complain(text) { put($("message").firstElementChild, text); show($("message"), !!text); }
$("message").lastElementChild.onclick = () => complain("");
const GONE = "Pyroclast's page program does not answer. Was its window closed? Start it again with: pyroclast ui";
/// Runs what a button does: the button waits, an error is shown at the top.
async function act(b, go) {
  if (b) b.disabled = true;
  complain("");
  try { await go(); } catch (e) { complain(e instanceof TypeError ? GONE : e.message); window.scrollTo(0, 0); }
  if (b) b.disabled = false;
  await look();
}

// ---------------------------------------------------------------- pages
const PAGES = ["status", "chat", "models", "settings", "setup"];
let page = "";
function turn() {
  const want = location.hash.slice(1);
  page = PAGES.includes(want) ? want : "status";
  for (const p of PAGES) show($(p), p === page);
  for (const a of document.querySelectorAll("nav a")) { if (a.hash === "#" + page) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); }
  show($("strip"), page !== "status");
  window.scrollTo(0, 0);
  if (page === "models") loadModels();
  if (page === "settings") loadModels().then(drawSettings);
  if (page === "setup") check();
  draw();
}
addEventListener("hashchange", turn);

// ---------------------------------------------------------------- status
/// The block digits of the live display: 3 x 5.
const DIGITS = { 0: "███ █ █ █ █ █ █ ███", 1: " █  ██   █   █  ███", 2: "███   █ ███ █   ███", 3: "███   █ ███   █ ███", 4: "█ █ █ █ ███   █   █", 5: "███ █   ███   █ ███", 6: "███ █   ███ █ █ ███", 7: "███   █   █   █   █", 8: "███ █ █ ███ █ █ ███", 9: "███ █ █ ███   █ ███" };
function big(at, n, old) {
  at.to = n; at.old = old;
  if (at.now == null || !n) at.now = n; // the first number is there at once, later ones glide
}
function drawBig(at) {
  const text = at.now > 0 ? num(at.now) : "", key = text + at.old;
  if (at.dataset.key === key) return;
  at.dataset.key = key;
  if (!text) return at.replaceChildren("nothing yet");
  let d = "", x = 0;
  for (const c of text) {
    if (c === ",") { d += `M${x} 4h1v1h-.5v.7h-.5z`; x += 2; continue; }
    for (let i = 0; i < 19; i++) if (DIGITS[c][i] === "█") d += `M${x + i % 4} ${i >> 2}h1.02v1.02h-1.02z`;
    x += 4;
  }
  let s = at.querySelector("svg");
  if (!s) {
    s = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    s.append(document.createElementNS(s.namespaceURI, "path")); s.setAttribute("role", "img");
    at.replaceChildren(s, "tokens/s");
  }
  s.setAttribute("viewBox", `0 0 ${x - 1} 5.7`); s.setAttribute("aria-label", text); s.setAttribute("class", at.old ? "old" : "");
  s.firstChild.setAttribute("d", d);
}
const running = () => state && (state.engine === "ready" || state.engine === "loading");
const foreign = () => running() && !state.own;
const modelOf = s => models.find(m => s.id ? m.id === s.id : m.name === s.name);
const plain = m => m.quant ? `${m.title}, ${m.quant}` : m.title;
/// With its folder if there are two of that name.
const title = m => models.some(x => x !== m && plain(x) === plain(m)) ? `${plain(m)} (${m.where.split(/[\\/]/).pop()})` : plain(m);
const nameNow = () => { const m = modelOf(state); return m ? (state.id ? title(m) : plain(m)) : state.name; };
const isIt = m => running() && (state.id ? m.id === state.id : m.name === state.name);

/// The speed to show for reading: of the last long prompt, or else of the last one.
const readSpeed = l => l.read_speed > 0 ? l.read_speed : l.read && l.read[2] > 0 ? l.read[0] / l.read[2] : 0;
const WORDS = { none: "Nothing is running", loading: "Loading", ready: "Ready", crashed: "It has stopped with an error" };

const count = n => n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e4 ? `${Math.round(n / 1e3)}K` : num(n);
const span = s => s >= 3600 ? `${Math.floor(s / 3600)} h ${Math.floor(s % 3600 / 60)} min` : time(s);
/// Shows a list and keeps the elements that are there already, so that they glide to their new values. Each entry begins with its name.
function keep(at, list, make, fill) {
  const have = new Map([...at.children].map(c => [c.dataset.key, c]));
  const out = list.map(x => { let e = have.get(x[0]); if (!e) { e = make(x); e.dataset.key = x[0]; } fill(e, x); return e; });
  if (out.length !== at.children.length || out.some((e, i) => e !== at.children[i])) at.replaceChildren(...out);
}
const bar = () => el("div", "bar", el("i"));
function fillBar(b, part, cls) { b.className = "bar " + (cls || ""); b.firstChild.style.width = `${Math.max(0, Math.min(100, 100 * part))}%`; }
/// Lines with a bar: [name, part, text, class]. Without a number there is no line.
function meters(at, list) {
  keep(at, list.filter(x => x && x[1] != null && !isNaN(x[1])), x => el("div", "", el("dt", "", x[0]), el("dd", "", bar()), el("dd")), (e, x) => { fillBar(e.children[1].firstChild, x[1], x[3]); put(e.children[2], x[2]); });
}

/// The last minute as a curve that moves on by itself. A low dark mark: a prompt was being read. It runs a second late, so that the next
/// number is always there before it is needed.
let pointed = null, offset = null, most = 50; // where the mouse is, from 0 to 1; the program's clock minus ours; the top of the picture
function drawPast(now) {
  const c = $("past"), W = c.clientWidth, H = c.clientHeight, k = devicePixelRatio || 1;
  if (!W || !state || offset == null) return;
  if (c.width !== Math.round(W * k) || c.height !== Math.round(H * k)) { c.width = Math.round(W * k); c.height = Math.round(H * k); }
  const g = c.getContext("2d"), right = W - 42, top = 8, low = H - 5, end = now + offset - 1;
  const x = t => right - (end - t) / 60 * right, y = v => low - (low - top) * v / most;
  const past = state.past, want = Math.ceil(Math.max(50, ...past.map(p => p[2])) / 50) * 50;
  most += (want - most) * (still.matches ? 1 : .08);
  g.setTransform(k, 0, 0, k, 0, 0); g.clearRect(0, 0, W, H);
  g.font = "12px " + MONO; g.fillStyle = "#a89488"; g.strokeStyle = "#4a382e"; g.lineWidth = 1;
  for (const v of [want, want / 2, 0]) { const h = Math.round(y(v)) + .5; if (h < 0) continue; g.beginPath(); g.moveTo(0, h); g.lineTo(right, h); g.stroke(); g.fillText(v, right + 8, h + 4); }
  g.save(); g.beginPath(); g.rect(0, 0, right, H); g.clip();
  g.fillStyle = "#8a3b16";
  past.forEach((p, i) => { if (p[1] === "reading") { const a = x(p[0]), b = x(past[i + 1] ? past[i + 1][0] : p[0] + .4); g.fillRect(a, low - 7, b - a + .5, 7); } });
  // one curve through the middle of every two numbers
  const dots = past.map(p => [x(p[0]), y(p[2])]);
  if (dots.length > 1) {
    const line = new Path2D();
    line.moveTo(...dots[0]);
    for (let i = 1; i < dots.length; i++) line.quadraticCurveTo(...dots[i - 1], (dots[i - 1][0] + dots[i][0]) / 2, (dots[i - 1][1] + dots[i][1]) / 2);
    const area = new Path2D(line), last = dots[dots.length - 1];
    area.lineTo((dots[dots.length - 2][0] + last[0]) / 2, low); area.lineTo(dots[0][0], low);
    const fill = g.createLinearGradient(0, top, 0, low);
    fill.addColorStop(0, "rgb(255 160 77 / .55)"); fill.addColorStop(1, "rgb(217 88 28 / .12)");
    g.fillStyle = fill; g.fill(area);
    // the line only where something is written
    g.beginPath(); g.rect(0, 0, right, low - 1); g.clip();
    g.strokeStyle = "#ffa04d"; g.lineWidth = 2; g.stroke(line);
  }
  g.restore();
  const note = $("past-note");
  if (pointed == null || !past.length) { if (!note.firstElementChild) note.replaceChildren(el("i"), "reading a prompt"); return; }
  const t = end - 60 * (1 - Math.min(1, pointed * W / right)), p = past.reduce((a, b) => Math.abs(b[0] - t) < Math.abs(a[0] - t) ? b : a), near = Math.abs(p[0] - t) < 2.5;
  g.strokeStyle = "#a89488"; g.lineWidth = 1; g.beginPath(); g.moveTo(x(t), top); g.lineTo(x(t), low); g.stroke();
  if (near && p[1] === "writing") { g.fillStyle = "#fff4ec"; g.beginPath(); g.arc(x(p[0]), y(p[2]), 4, 0, 7); g.fill(); }
  put(note, `${Math.max(0, Math.round(end - t))} s ago: ${!near || p[1] === "idle" ? "nothing to do" : p[1] === "reading" ? "reading a prompt" : `${speed(p[2])} tokens/s`}`);
}
$("past").onmousemove = e => { const r = $("past").getBoundingClientRect(); pointed = (e.clientX - r.left) / r.width; };
$("past").onmouseleave = () => { pointed = null; };

/// A lane for every agent: what it is doing, how fast it gets its words, how long its chat is.
function drawAgents(s) {
  const most = Math.max(40, ...s.agents.map(a => a.speed)), busy = s.agents.filter(a => a.state !== "idle").length;
  keep($("agents"), s.agents.map(a => [`${a.slot}`, a]), () => el("div", "", el("span"), el("span", "doing"), bar(), el("span", "fast"), el("span", "more dim")), (e, [, a]) => {
    const part = a.read / Math.max(1, a.prompt), [name, doing, much, fast, more] = e.children;
    const [what, long, right, say] = a.state === "writing" ? ["writing", a.speed / most, `${speed(a.speed)} tok/s`, `${count(a.written)} written, chat of ${count(a.prompt + a.written)}`]
      : a.state === "reading" ? ["reading", part, `${Math.round(100 * part)}%`, `${count(a.read)} of ${count(a.prompt)} tokens`]
      : a.state === "waiting" ? ["paused", 0, "", "waits in RAM for room on the card"] : ["free", 0, "", a.written ? `last answer ${count(a.written)} tokens` : "no agent yet"];
    e.className = "agent " + a.state;
    put(name, `Agent ${a.slot + 1}`); put(doing, what); fillBar(much, long); put(fast, right); put(more, say);
  });
  put($("queue"), `${busy} of ${s.slots} at work${s.speed > 0 ? ` · ${speed(s.speed)} tokens/s in all` : ""}${s.queued ? ` · ${s.queued} in line` : ""}`);
}
/// What the terminal window shows below the speeds.
function drawDetails(s) {
  const live = s.engine === "ready", p = s.pc, busy = s.doing !== "idle";
  show($("agents-panel"), live && s.slots > 1);
  if (live && s.slots > 1) drawAgents(s);
  show($("past-panel"), live);
  // while it loads, the panel at the top says all there is
  show($("verdict"), live && !!s.verdict);
  if (live && s.verdict) {
    const [how, title, why] = s.verdict, [head, first, second] = $("verdict").children;
    if ($("verdict").dataset.key !== title) { $("verdict").dataset.key = title; if (!still.matches) for (const x of [first, second]) x.animate([{ opacity: 0 }, { opacity: 1 }], 400); }
    $("verdict").className = "panel " + how;
    put(head, live && busy ? "What limits the speed right now" : "Status");
    put(first.firstChild, `${{ good: "✓", bad: "!", warn: "▲" }[how] || "→"} ${title}`);
    put(second, why);
  }
  meters($("pc"), [
    ["Graphics card", p.load == null ? null : p.load / 100, `${p.load}%${p.clock ? `  ${num(p.clock)} MHz` : ""}`],
    ["Power", p.power == null ? null : p.power / 400, `${p.power} W`],
    ["Hottest spot", p.hot == null ? null : p.hot / 110, `${p.hot} °C of 110`, p.hot >= 105 ? "bad" : p.hot >= 95 ? "hot" : ""],
    ["Processor", p.cpu == null ? null : p.cpu / 100, `${Math.round(p.cpu)}%${p.own_cpu == null ? "" : `, engine ${Math.round(p.own_cpu)}%`}`],
    s.ram && ["RAM", s.ram[0] / s.ram[1], `${Math.round(gib(s.ram[1] - s.ram[0]))} of ${Math.round(gib(s.ram[1]))} GiB free`]]);
  show($("pc-panel"), $("pc").children.length > 0);
  const dash = "not known yet";
  show($("use-panel"), live);
  if (live) meters($("use"), [
    s.experts ? ["Experts used", s.hit || 0, s.hit == null ? dash : `${Math.round(100 * s.hit)}% on the card`, s.hit != null && s.hit < .8 ? "hot" : ""] : ["On the card", 1, "the whole model"],
    s.experts && ["Experts there", s.fit / s.experts, `${num(s.fit)} of ${num(s.experts)}`],
    ["Per step", (s.step || 0) / 4, s.step == null ? dash : `${s.step.toFixed(1)} tokens`],
    ["Remembered", s.kept || 0, s.kept == null ? dash : `${Math.round(100 * s.kept)}% of prompts`],
    s.ctx && ["Last chat", (s.chat || 0) / s.ctx, `${count(s.chat || 0)} of ${Math.round(s.ctx / 1024)}K`]]);
  const v = s.vram;
  show($("vram-panel"), !!v);
  if (v) {
    const parts = [["model", "model", v.model], ["experts", s.experts ? "experts and chat" : v.model ? "chat" : "Pyroclast", v.own - v.model], ["other", v.own > 0 ? "other programs" : "in use", v.other], ["free", "free", v.free]];
    keep($("vram"), parts, x => el("i", "part-" + x[0]), (e, x) => { e.style.flexGrow = x[2]; show(e, x[2] >= .05); });
    keep($("vram-parts"), parts.filter(x => x[2] >= .05), x => el("li", "", el("i", "part-" + x[0]), el("span"), el("span", "dim")), (e, x) => { put(e.children[1], x[1]); put(e.children[2], `  ${x[2].toFixed(1)} GiB`); });
    put($("vram-note"), `${Math.round(v.all)} GiB`);
  }
  show($("facts-panel"), s.facts.length > 0);
  if ($("facts").dataset.key !== s.facts.join()) { $("facts").dataset.key = s.facts.join(); $("facts").replaceChildren(...s.facts.map(f => el("li", "", f))); }
}
function draw() {
  if (!state) return;
  const s = state, l = s.last, writing = s.doing === "writing", reading = s.doing === "reading";
  for (const x of document.querySelectorAll(".state .lamp, #strip .lamp")) x.className = `lamp ${s.engine}${s.doing === "idle" ? "" : " busy"}`;
  put($("version"), `Pyroclast ${s.version}`);
  document.title = s.engine === "ready" ? (writing ? `${speed(s.speed)} tokens/s - Pyroclast` : "Pyroclast") : s.engine === "none" ? "Pyroclast" : `${WORDS[s.engine]} - Pyroclast`;
  if (page !== "status") {
    put($("strip-name"), s.engine === "none" ? WORDS.none : `${nameNow()}${s.engine === "ready" ? "" : s.engine === "loading" ? ", loading" : ", stopped with an error"}`);
    put($("strip-read"), readSpeed(l) ? `read ${speed(readSpeed(l))}` : "");
    put($("strip-write"), writing && s.speed ? `writing ${speed(s.speed)} tokens/s` : l.write ? `write ${speed(l.write[1])} tokens/s` : "");
    if (page === "chat") drawChatState();
    if (page === "settings") drawSave();
    if (page === "models") drawList();
    return;
  }
  put($("state-word"), s.engine === "ready" && s.doing !== "idle" ? (writing ? "Writing" : "Reading") : WORDS[s.engine]);
  put($("state-time"), s.engine === "loading" && s.since != null ? `${s.stage || "Starting"}, ${time(s.since)}` : s.engine === "ready" && s.doing === "writing" ? `${num(s.tokens)} tokens in ${time(s.busy || 0)}` : s.engine === "ready" && s.doing === "reading" ? `the prompt, for ${time(s.busy || 0)}` : s.engine === "ready" && s.up != null ? `running for ${span(s.up)}${s.answers == null ? "" : `, ${num(s.answers)} answer${s.answers === 1 ? "" : "s"}`}` : "");
  const mine = modelOf(s), about = s.engine === "ready" ? [mine && mine.bits ? `${mine.bits}-bit` : null, s.ctx ? `${Math.round(s.ctx / 1024)}K tokens of chat` : null, s.pictures ? "reads pictures" : null, s.slots < 2 && s.active > 1 ? `${s.active - 1} more waiting` : null].filter(x => x) : [];
  put($("model-about"), about.join(" · ")); show($("model-about"), about.length > 0);
  put($("model-name"), s.engine === "none" ? (s.name ? "" : "Choose a model to start.") : nameNow());
  put($("model-note"), foreign() ? "It was started in another way, so it cannot be stopped here." : s.engine === "none" && s.name ? `Last time: ${nameNow()}` : s.note || "");
  show($("model-name"), !!$("model-name").textContent);
  show($("model-note"), !!$("model-note").textContent);
  show($("loading"), s.engine === "loading");
  show($("why"), s.engine === "crashed"); put($("why"), s.why);
  show($("log"), s.engine === "crashed" && s.log.length > 0); put($("log"), s.log.join("\n"));
  const last = modelOf(s), can = !running() && last && last.ok;
  show($("again"), !!can);
  if (can) put($("again"), s.engine === "crashed" ? "Try again" : "Start it");
  show($("again").parentElement, !foreign());
  $("again").onclick = () => act($("again"), () => post("/api/start", { id: last.id }));
  show($("stop"), s.own); show($("choose"), !foreign()); show($("away"), s.engine === "crashed");
  put($("choose"), running() || can ? "Choose another model" : "Choose a model");

  big($("read-big"), readSpeed(l), !reading);
  put($("read-text"), reading ? "Reading a prompt now." : l.read ? `Last prompt: ${num(l.read[0])} new tokens${l.read[1] > l.read[0] ? ` of ${num(l.read[1])}` : ""}${l.read[2] > 0 ? ` in ${time(l.read[2])}` : ""}` : "");
  const now = writing && s.speed > 0;
  big($("write-big"), now ? s.speed : l.write ? l.write[1] : 0, !now);
  put($("write-text"), writing ? `Now: ${num(s.tokens)} tokens` : l.write ? `Last answer: ${num(l.write[0])} tokens` : "");

  drawDetails(s);
  show($("connect"), s.engine === "ready");
  put($("address"), `http://127.0.0.1:${s.port}/v1`);
}
$("stop").onclick = () => act($("stop"), () => post("/api/stop"));
$("away").onclick = () => act($("away"), () => post("/api/stop"));

let looking = false, lost = 0;
async function look() {
  if (looking) return;
  looking = true;
  try {
    state = await get("/api/state");
    const o = state.clock - performance.now() / 1000;
    offset = offset == null || Math.abs(o - offset) > 1 ? o : offset + (o - offset) * .1;
    if (lost > 1) complain("");
    lost = 0;
    draw();
  } catch (e) { if (++lost === 2) complain(GONE); }
  looking = false;
}

// ---------------------------------------------------------------- models
let waiting = 0;
async function loadModels() {
  clearTimeout(waiting);
  try { const m = await get("/api/models"); models = m.models; folders = m.folders; scanning = m.busy; } catch (e) { return; }
  drawFolders();
  draw();
  if (scanning) waiting = setTimeout(async () => { await loadModels(); if (page === "settings" && !scanning) drawSettings(); }, 700);
}
let drawn = "";
/// Only when something has changed, so that the keyboard's place in the list stays.
function drawList() {
  const key = JSON.stringify([models, scanning, state && [state.engine, state.own, state.id, state.name]]);
  if (key === drawn) return;
  drawn = key;
  const fine = models.filter(m => m.ok).length;
  put($("scan-text"), scanning ? "Looking for models ..." : models.length ? `${fine} of ${models.length} can run` : "");
  const out = [];
  let group = "";
  for (const m of models) {
    if (m.group !== group) out.push(el("h3", "", group = m.group));
    const facts = [m.quant || "unknown quantization", m.bits ? `${m.bits}-bit` : null, size(m.bytes), m.ok && m.pictures ? "sees pictures" : null, m.wrote ? `last wrote ${speed(m.wrote)} tokens/s` : null].filter(x => x);
    const say = m.ok ? (m.known ? null : el("p", "dim", "Should run, going by what is in the file.")) : el("p", "off", m.why);
    const left = el("div", "", el("h4", "", m.title), el("p", "facts", facts.join("  ·  ")), say, m.detail ? el("p", "where", m.detail) : null, el("p", "where", m.where));
    const right = el("div", "do");
    if (m.ok && isIt(m)) {
      right.append(el("span", "dim", state.engine === "ready" ? "Running" : "Loading"));
      if (state.own) right.append(button("Stop", "", e => act(e.target, () => post("/api/stop"))));
    } else if (m.ok && !foreign()) right.append(button(running() ? "Switch to it" : "Start", "main", e => act(e.target, async () => { await post("/api/start", { id: m.id }); location.hash = "#status"; })));
    if (m.ok && m.who !== "-") right.append(button("Settings", "", () => { which = m.id; location.hash = "#settings"; }));
    out.push(el("div", m.ok ? "item" : "item no", left, right));
  }
  if (foreign()) out.unshift(el("p", "dim", "A model is running that was started in another way. Stop it there before you start one here."));
  if (!models.length && !scanning) out.push(el("p", "", "No models were found. Pyroclast looks for .gguf files in the folders below."));
  $("list").replaceChildren(...out);
}
function drawFolders() {
  $("folders").replaceChildren(...folders.map(f => el("li", "", f.path, f.there ? "" : " (not there)", f.picked ? " " : "", f.picked ? button("Remove", "small", e => act(e.target, async () => { await post("/api/folder", { path: "" }); await loadModels(); })) : "")));
  if (!folders.length) $("folders").replaceChildren(el("li", "dim", "There is no folder called models beside Pyroclast."));
}
$("rescan").onclick = () => act($("rescan"), async () => { await post("/api/scan"); await loadModels(); });
$("folder").onsubmit = e => { e.preventDefault(); if ($("path").value.trim()) act(e.submitter, async () => { await post("/api/folder", { path: $("path").value }); $("path").value = ""; await loadModels(); }); };

// ---------------------------------------------------------------- settings
let which = "", values = {}, before = "{}";
const chosen = () => models.find(m => m.id === which);
async function drawSettings() {
  try { options = options || await get("/api/options"); } catch (e) { return; }
  const can = models.filter(m => m.ok);
  if (!chosen() || !chosen().ok) which = (can.find(isIt) || can.find(m => state && m.id === state.id) || can[0] || { id: "" }).id;
  $("which").replaceChildren(...can.map(m => { const o = el("option", "", title(m)); o.value = m.id; o.selected = m.id === which; return o; }));
  show($("which").parentElement, can.length > 0);
  const m = chosen();
  const mine = m ? options.filter(o => o.who.includes(m.who)) : [];
  values = {};
  for (const o of mine) values[o.name] = m.chosen[o.name] || "";
  before = JSON.stringify(values);
  put($("set-text"), !m ? (scanning ? "Looking for models ..." : "There is no model yet that can run.") : mine.length ? "" : "There are no settings for this model yet: Pyroclast chooses everything itself.");
  show($("save-row"), mine.length > 0);
  $("options").replaceChildren(...mine.map(o => {
    const s = el("select"), label = el("label", "", o.label), list = o.values.slice();
    // a value from the terminal or by hand that is not in the list
    if (values[o.name] && !list.some(v => v[0] === values[o.name])) list.push([values[o.name], values[o.name]]);
    s.id = "option-" + o.name; label.htmlFor = s.id;
    s.append(...list.map(v => { const x = el("option", "", v[1]); x.value = v[0]; return x; }));
    s.value = values[o.name];
    const mark = () => s.classList.toggle("set", s.value !== "");
    s.onchange = () => { values[o.name] = s.value; mark(); put($("saved"), ""); drawSave(); };
    mark();
    return el("div", "option", label, s, el("p", "", o.what));
  }));
  put($("saved"), "");
  drawSave();
}
function drawSave() {
  const m = chosen(), changed = JSON.stringify(values) !== before, live = m && state && state.own && isIt(m);
  put($("save"), live ? "Save and start again with them" : "Save");
  $("save").disabled = !changed;
  $("reset").disabled = Object.values(values).every(v => !v);
  if (changed) put($("saved"), live ? "The model has to load again for that." : "");
}
$("which").onchange = () => { which = $("which").value; drawSettings(); };
$("reset").onclick = () => { for (const s of document.querySelectorAll("#options select")) if (s.value) { s.value = ""; s.onchange(); } };
$("save").onclick = () => act($("save"), async () => {
  const live = state.own && isIt(chosen());
  await post("/api/settings", { id: which, values, restart: live });
  await loadModels();
  await drawSettings();
  if (live) location.hash = "#status"; else put($("saved"), isIt(chosen()) ? "Saved. They apply the next time the model starts." : "Saved.");
});

// ---------------------------------------------------------------- setup check
async function check() {
  const MARK = { ok: "✓ OK", look: "! Note", problem: "✕ Problem" };
  try {
    const all = await get("/api/checks");
    $("checks").replaceChildren(...all.map(c => el("li", c.state, el("span", "mark", MARK[c.state]), el("strong", "", c.name), el("div", "", el("p", "", c.found), c.todo ? el("p", "dim", c.todo) : null))));
  } catch (e) { complain(GONE); }
}
$("recheck").onclick = () => act($("recheck"), check);

// ---------------------------------------------------------------- chat
let talk = [], writing = null; // {role, content, reasoning_content}; writing: stops the answer that is on its way
const canChat = () => state && state.engine === "ready";
function drawChatState() {
  $("send").disabled = !canChat() || !!writing;
  show($("halt"), !!writing);
  $("new").disabled = !talk.length;
  if (talk.length) return;
  const text = canChat() ? "The chat is kept only as long as this page is open." : state && state.engine === "loading" ? "The model is still loading." : "Start a model first, then you can chat with it here.";
  if ($("talk").textContent !== text) $("talk").replaceChildren(el("p", "welcome", text));
}
/// **bold**, `code` and links in a line.
function inline(text) {
  const out = [];
  let at = 0;
  for (const m of text.matchAll(/`([^`]+)`|\*\*(.+?)\*\*|\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g)) {
    out.push(text.slice(at, m.index));
    if (m[1]) out.push(el("code", "", m[1])); else if (m[2]) out.push(el("strong", "", ...inline(m[2])));
    else { const a = el("a", "", m[3]); a.href = m[4]; a.target = "_blank"; a.rel = "noopener noreferrer"; out.push(a); }
    at = m.index + m[0].length;
  }
  out.push(text.slice(at));
  return out;
}
/// The common part of Markdown as elements: code, headings, lists, tables, paragraphs.
function markdown(text) {
  const out = [], lines = text.split("\n");
  const cells = l => l.trim().replace(/^\||\|$/g, "").split("|").map(c => c.trim());
  const row = (l, kind) => el("tr", "", ...cells(l).map(c => el(kind, "", ...inline(c))));
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i];
    let m;
    if (m = l.match(/^\s*(```+|~~~+)/)) {
      const code = [];
      while (++i < lines.length && !lines[i].trim().startsWith(m[1])) code.push(lines[i]);
      out.push(el("pre", "", el("code", "", code.join("\n"))));
    } else if (m = l.match(/^#{1,6}\s+(.*)/)) out.push(el("h3", "", ...inline(m[1])));
    else if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(l)) continue;
    else if (/^\s*([-*+]|\d+[.)])\s+/.test(l)) {
      const list = el(/^\s*\d/.test(l) ? "ol" : "ul");
      if (list.tagName === "OL") list.start = parseInt(l, 10) || 1;
      for (; i < lines.length && /^\s*([-*+]|\d+[.)])\s+|^\s{2,}\S/.test(lines[i]); i++) {
        const t = lines[i].match(/^\s*(?:[-*+]|\d+[.)])\s+(.*)/);
        if (t) list.append(el("li", "", ...inline(t[1]))); else list.lastChild.append(" ", ...inline(lines[i].trim()));
      }
      i--;
      out.push(list);
    } else if (l.includes("|") && /^\s*\|?\s*:?-{2,}[-|:\s]*$/.test(lines[i + 1] || "")) {
      const body = el("tbody");
      out.push(el("table", "", el("thead", "", row(l, "th")), body));
      for (i += 2; i < lines.length && lines[i].includes("|"); i++) body.append(row(lines[i], "td"));
      i--;
    } else if (l.trim()) {
      const last = out[out.length - 1];
      if (i && lines[i - 1].trim() && last && last.tagName === "P") last.append(el("br"), ...inline(l)); else out.push(el("p", "", ...inline(l)));
    }
  }
  return out;
}
/// Boxes for one message; `m.box` holds them while an answer grows.
function drawSaid(m, now) {
  if (!m.box) {
    if (m.role === "user") { m.box = el("div", "said user", m.content); $("talk").append(m.box); return; }
    m.box = el("div", "said", el("details", "", el("summary"), el("div", "thoughts")), el("div", "text"), el("p", "embers", el("i"), el("i"), el("i"), el("span")), el("p", "numbers"));
    $("talk").append(m.box);
  }
  const [thoughts, text, embers, numbers] = m.box.children, shown = m.done ? m.content : m.content.slice(0, m.shown);
  show(thoughts, !!m.reasoning_content);
  thoughts.classList.toggle("now", !m.done && !m.content);
  put(thoughts.firstChild, m.thought ? `Thought for ${time(m.thought / 1000)}` : m.done ? "Thoughts" : "Thinking");
  if (thoughts.open || m.done) put(thoughts.lastChild, m.reasoning_content.trim());
  // what has not changed stays, so that text can be marked while more is written
  const blocks = markdown(shown);
  if (!m.done && blocks.length) glowing(blocks, m, now);
  blocks.forEach((b, i) => { const old = text.children[i]; if (!old) text.append(b); else if (!old.isEqualNode(b)) old.replaceWith(b); });
  while (text.children.length > blocks.length) text.lastChild.remove();
  if (m.error) text.append(el("p", "bad", m.error));
  show(embers, !m.done && !shown && !m.reasoning_content);
  put(embers.lastChild, state && state.doing === "reading" ? "Reading" : "");
  put(numbers, m.done ? m.numbers : shown && state && state.slots < 2 && state.speed > 0 ? `${speed(state.speed)} tokens/s` : "");
  show(numbers, !!numbers.textContent);
}
/// New words come in glowing and cool down to the colour of the text, with an ember behind the last one.
const COOL = 650; // ms
function glowing(blocks, m, now) {
  const nodes = [];
  for (const b of blocks) { const w = document.createTreeWalker(b, NodeFilter.SHOW_TEXT); while (w.nextNode()) nodes.push(w.currentNode); }
  const all = nodes.reduce((n, x) => n + x.length, 0), born = m.born;
  while (born.length && born[born.length - 1][0] > all) born.pop(); // a ** that has found its end shortens the text
  if (!born.length || born[born.length - 1][0] < all) born.push([all, now]);
  while (born.length > 1 && now - born[0][1] > COOL) m.cold = born.shift()[0];
  if (!still.matches) {
    let end = all;
    for (let i = nodes.length - 1; i >= 0 && end > m.cold; i--) {
      const node = nodes[i], from = end - node.length, parts = [];
      let cut = from;
      for (const [to, at] of [[m.cold, -1e9], ...born]) {
        if (to <= cut) continue;
        const piece = node.data.slice(cut - from, to - from), hot = Math.max(0, 1 - (now - at) / COOL);
        if (piece) {
          if (hot > 0) { const s = el("span", "", piece); s.style.color = `color-mix(in srgb, #ffb066 ${Math.round(100 * hot)}%, currentColor)`; s.style.opacity = Math.min(1, 1.6 * (1 - hot)).toFixed(2); parts.push(s); } else parts.push(piece);
        }
        cut = Math.max(cut, to);
        if (cut >= end) break;
      }
      if (parts.length) node.replaceWith(...parts);
      end = from;
    }
  }
  // behind the last word, inside its paragraph, list entry or code
  let last = blocks[blocks.length - 1];
  while (last.lastElementChild && /^(UL|OL|LI|PRE|CODE|TABLE|TBODY|TR|TD)$/.test(last.lastElementChild.tagName) && last.lastChild === last.lastElementChild) last = last.lastElementChild;
  last.append(el("i", "ember"));
}
/// While an answer is written the page follows it, until somebody scrolls up; at the end it follows again.
let follow = true, scrolled = 0;
const depth = () => document.documentElement.scrollHeight - innerHeight;
addEventListener("scroll", () => { if (page !== "chat") return; if (scrollY < scrolled - 4) follow = false; else if (scrollY > depth() - 40) follow = true; scrolled = scrollY; }, { passive: true });
function glide(dt) {
  const left = depth() - scrollY;
  if (!follow || !talk.length || left < 1) return;
  scrollTo(0, still.matches ? depth() : scrollY + Math.max(1, left * (1 - Math.exp(-dt / .12))));
  scrolled = scrollY;
}
/// One step of the answer that is being written: the text comes in lumps from the engine and is shown at an even pace.
function flow(now) {
  const m = growing;
  if (!m || now - (m.at || 0) < (m.wait || 0)) return;
  const left = m.content.length - m.shown, step = Math.min(.2, (now - (m.at || now - 16)) / 1000);
  // not later than a third of a second behind the engine
  m.shown += still.matches ? left : Math.min(left, Math.ceil(left * (1 - Math.exp(-step / .15))));
  m.at = now;
  if (m.ended && m.shown >= m.content.length && (still.matches || !m.born.length || now - m.born[m.born.length - 1][1] > COOL)) { m.done = true; growing = null; drawChatState(); }
  drawSaid(m, now);
  m.wait = 4 * (performance.now() - now); // very long answers: draw less often rather than keep the browser busy
}
let growing = null;
async function send(text) {
  if (!talk.length) $("talk").replaceChildren();
  talk.push({ role: "user", content: text });
  drawSaid(talk[talk.length - 1]);
  const a = { role: "assistant", content: "", reasoning_content: "", numbers: "", shown: 0, born: [], cold: 0 }, stop = writing = new AbortController();
  const body = { stream: true, messages: talk.filter(m => m.content).map(m => m.role === "user" ? { role: "user", content: m.content } : { role: "assistant", content: m.content, reasoning_content: m.reasoning_content }) };
  if ($("effort").value) body.reasoning_effort = $("effort").value;
  talk.push(a);
  if (growing) { growing.done = true; drawSaid(growing); }
  growing = a; follow = true;
  drawSaid(a, performance.now()); drawChatState();
  let began = 0;
  try {
    const r = await fetch("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal: stop.signal });
    if (!r.ok) { const j = await r.json().catch(() => ({})); throw new Error(j.error && (j.error.message || j.error) || `The model did not answer (${r.status}).`); }
    const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
    let rest = "", ended = false;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      const lines = (rest + value).split("\n");
      rest = lines.pop();
      for (const l of lines) {
        if (!l.startsWith("data:")) continue;
        const d = l.slice(5).trim();
        if (d === "[DONE]") { ended = true; continue; }
        const j = JSON.parse(d);
        if (j.error) throw new Error(j.error.message || j.error);
        const c = j.choices && j.choices[0];
        if (c && c.delta) {
          if (c.delta.reasoning_content) { began = began || performance.now(); a.reasoning_content += c.delta.reasoning_content; }
          if (c.delta.content) { if (began && !a.thought) a.thought = performance.now() - began; a.content += c.delta.content; }
        }
        const t = j.timings;
        if (t && t.predicted_n) a.numbers = `read ${num(t.prompt_n)} tokens${t.prompt_n >= 20 ? ` at ${speed(t.prompt_per_second)} tokens/s` : ""}  ·  wrote ${num(t.predicted_n)} at ${speed(t.predicted_per_second)} tokens/s`;
      }
    }
    if (!ended) throw new Error("The answer ended early. The Status page says whether the model is still running.");
  } catch (e) {
    if (e.name === "AbortError") { a.numbers = a.numbers || "stopped"; a.shown = a.content.length; }
    else a.error = e instanceof TypeError ? "The answer ended early. The Status page says whether the model is still running." : e.message;
  }
  a.ended = true; // `flow` shows the rest and finishes it
  if (writing === stop) writing = null;
  drawChatState();
}
$("ask").onsubmit = e => { e.preventDefault(); const t = $("text").value.trim(); if (!t || writing || !canChat()) return; $("text").value = ""; send(t); };
$("text").onkeydown = e => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("ask").requestSubmit(); } };
$("halt").onclick = () => { if (writing) writing.abort(); };
$("new").onclick = async () => {
  if (writing) writing.abort();
  writing = growing = null; talk = [];
  $("text").focus(); $("new").disabled = true;
  if (!still.matches) await $("talk").animate([{ opacity: 1 }, { opacity: 0, transform: "translateY(-10px)" }], { duration: 220, easing: "ease-in" }).finished;
  if (!talk.length) { $("talk").replaceChildren(); drawChatState(); }
};

// ---------------------------------------------------------------- the banner: a field of experts, as in the terminal
// The harder the graphics card works, the more of them glow. While a prompt is read a wave runs through them, while Pyroclast writes
// sparks fly, the more the faster it writes. At rest it flickers slowly, with a spark now and then.
const field = $("field");
const FIRE = [[.56, 46, 35, 29], [.69, 138, 59, 22], [.84, 217, 88, 28], [1, 255, 160, 77], [1.5, 255, 244, 236]]; // heat and colour
let dots = [], wide = 1, heat = { load: 0, wave: 0, sparks: 0 }, at = 0;
function lay() {
  const w = field.clientWidth, h = field.clientHeight, k = devicePixelRatio || 1;
  field.width = w * k; field.height = h * k;
  const from = document.querySelector(".logo").getBoundingClientRect().right - field.getBoundingClientRect().left + 24;
  let seed = 7;
  const random = () => (seed = seed * 16807 % 2147483647) / 2147483647;
  dots = []; wide = Math.max(1, w - from);
  for (let y = 6; y < h; y += 13) for (let x = from; x < w - 4; x += 13) dots.push({ x, y, u: (x - from) / wide, noise: (random() + random() + random() - 1.5) * .32, pace: .6 + random() * 1.6, phase: random() * 6.3, spark: 0 });
}
function colour(v) {
  if (v <= FIRE[0][0]) return "rgb(46 35 29)";
  for (let i = 1; i < FIRE.length; i++) if (v < FIRE[i][0] || i === FIRE.length - 1) {
    const a = FIRE[i - 1], b = FIRE[i], p = Math.min(1, (v - a[0]) / (b[0] - a[0]));
    return `rgb(${a[1] + (b[1] - a[1]) * p | 0} ${a[2] + (b[2] - a[2]) * p | 0} ${a[3] + (b[3] - a[3]) * p | 0})`;
  }
}
function glow(t, dt) {
  const s = state, c = field.getContext("2d"), k = devicePixelRatio || 1, soft = 1 - Math.exp(-dt / .6);
  const doing = !s ? "" : s.engine === "loading" ? "loading" : s.engine === "ready" ? s.doing : "";
  const to = { load: s && s.pc.load != null ? s.pc.load / 100 : doing === "writing" || doing === "reading" ? .7 : 0, wave: doing === "reading" || doing === "loading" ? 1 : 0, sparks: doing === "writing" ? Math.min(60, 6 + s.speed / 5) : 2.5 };
  for (const x in heat) heat[x] += (to[x] - heat[x]) * soft;
  // each spark is a dot that flares up and cools down
  for (let n = heat.sparks * dt; n > 0 && dots.length; n--) if (Math.random() < n) dots[Math.random() * dots.length | 0].spark = 1;
  const wave = (t * (doing === "loading" ? .35 : .8)) % 1.5 - .25;
  c.setTransform(k, 0, 0, k, 0, 0);
  c.clearRect(0, 0, field.width, field.height);
  for (const d of dots) {
    d.spark *= Math.exp(-dt / .35);
    const near = (d.u + d.y / 400 - wave) / .11;
    const v = d.u * .62 + d.y / field.clientHeight * .2 + d.noise - .08 + heat.load * .32 + Math.sin(t * d.pace * (1 + heat.load) + d.phase) * (.1 + .03 * heat.load) + heat.wave * .6 * Math.exp(-near * near) + d.spark * .8;
    c.fillStyle = colour(v);
    c.beginPath(); c.arc(d.x, d.y, 3.2 + .9 * Math.min(1, d.spark), 0, 7); c.fill();
  }
}
addEventListener("resize", lay);

/// Everything that moves by itself, up to 60 times a second; the browser stops it while the page is not in sight. Who has switched
/// animations off gets a new picture twice a second.
function frame(ms) {
  requestAnimationFrame(frame);
  if (ms - at < (still.matches ? 500 : 14)) return;
  const dt = Math.min(.1, (ms - at) / 1000);
  at = ms;
  glow(ms / 1000, still.matches ? 9 : dt);
  flow(performance.now());
  if (page === "chat") glide(dt);
  if (page !== "status") return;
  for (const b of [$("read-big"), $("write-big")]) {
    if (b.now == null) continue;
    b.now = still.matches || Math.abs(b.to - b.now) < .5 ? b.to : b.now + (b.to - b.now) * (1 - Math.exp(-dt / .25));
    drawBig(b);
  }
  if (!$("past-panel").hidden) drawPast(performance.now() / 1000);
}

// ---------------------------------------------------------------- start
async function run() {
  await look();
  setTimeout(run, document.hidden ? 3000 : 500);
}
lay();
turn();
if (page !== "models" && page !== "settings") loadModels();
run();
requestAnimationFrame(frame);
