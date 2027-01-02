"use strict";
// The page of `pyroclast ui` and `pyroclast serve --ui`. File names, logs and answers only ever become text (textContent), never HTML.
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
// Plain comma-separated facts without middot separators.
const factLine = list => list.filter(x => x).join(", ");

const AUTH_REQUIRED = "API key required";
let uiApiKey = "";
try { uiApiKey = sessionStorage.getItem("pyroclast-ui-api-key") || ""; } catch (e) { /* only for this tab, if storage is available */ }
function setUiApiKey(key) {
  uiApiKey = key;
  try { sessionStorage.setItem("pyroclast-ui-api-key", key); } catch (e) { /* keep it in memory */ }
}
function apiKeyPrompt() {
  const d = $("api-key-login");
  if (!d) return;
  put($("api-key-login-note"), "Enter the API key required by Pyroclast.");
  if (!d.open) d.showModal();
  $("api-key-login-input").focus();
}
const MONO = getComputedStyle(document.documentElement).getPropertyValue("--mono"), still = matchMedia("(prefers-reduced-motion: reduce)");
let state = null, models = [], scanning = false, folders = [], options = null, network = null;

// ---------------------------------------------------------------- questions to the program
/// Every answer comes through here. 401: nobody is logged in any more, because Pyroclast was started anew or a month has passed. Then the login page comes.
const heard = r => { if (r.status === 401 && state && state.served) location.reload(); return r; };
async function apiFetch(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  if (uiApiKey) headers.Authorization = `Bearer ${uiApiKey}`;
  const r = heard(await fetch(path, { ...options, headers }));
  // Served pages use the cookie login above; only standalone pages open the bearer-key dialog.
  if (r.status === 401 && !(state && state.served)) { apiKeyPrompt(); throw new Error(AUTH_REQUIRED); }
  return r;
}
async function get(path) { const r = await apiFetch(path); if (!r.ok) throw new Error(await r.text()); return r.json(); }
async function post(path, body) {
  const r = await apiFetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
  const j = await r.json().catch(() => ({}));
  const why = (typeof j.error === "string" ? j.error : j.error && j.error.message) || `It did not work (${r.status}).`;
  if (!r.ok) throw new Error(why);
  return j;
}
function complain(text) { put($("message").firstElementChild, text); show($("message"), !!text); }
/// Clipboard write with an HTTP/LAN fallback where navigator.clipboard is unavailable.
async function copyText(text) {
  if (navigator.clipboard && window.isSecureContext) {
    try { await navigator.clipboard.writeText(text); return true; } catch (e) { /* fall back below */ }
  }
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.setAttribute("readonly", "");
  ta.style.cssText = "position:fixed;left:-9999px;top:0;opacity:0;";
  document.body.append(ta);
  ta.select();
  ta.setSelectionRange(0, text.length);
  let ok = false;
  try { ok = document.execCommand("copy"); } catch (e) { ok = false; }
  ta.remove();
  return ok;
}
$("message").lastElementChild.onclick = () => complain("");
let toastTimer = 0;
function toast(text) {
  const t = $("toast");
  if (!t) return;
  clearTimeout(toastTimer); toastTimer = 0;
  put(t, text); show(t, !!text);
  if (text) toastTimer = setTimeout(() => { show(t, false); toastTimer = 0; }, 2600);
}
const GONE = "Pyroclast's page program does not answer. Was its window closed? Start it again with: pyroclast ui";
const STOPPED = "Pyroclast does not answer. Was it stopped, or is there no connection to it?";
const lostIt = () => state && state.served ? STOPPED : GONE;
/// Whether the page is open on the PC that Pyroclast runs on. With `serve --ui` it can be another one.
const atHome = ["127.0.0.1", "localhost", "[::1]"].includes(location.hostname);
/// Runs what a button does: the button waits, an error is shown at the top.
async function act(b, go) {
  if (b) b.disabled = true;
  complain("");
  try { await go(); } catch (e) { complain(e instanceof TypeError ? lostIt() : e.message); window.scrollTo(0, 0); }
  if (b) b.disabled = false;
  await look();
}

// ---------------------------------------------------------------- pages
const PAGES = ["status", "chat", "models", "get", "settings", "setup"];
let page = "", slim = false;
function turn() {
  if ($("delete-dialog") && $("delete-dialog").open) { partingReturn = null; $("delete-dialog").close(); }
  const want = location.hash.slice(1);
  page = PAGES.includes(want) ? want : "status";
  for (const p of PAGES) show($(p), p === page);
  for (const a of document.querySelectorAll("nav a")) { if (a.hash === "#" + page) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); }
  show($("strip"), page !== "status");
  // the chat fills the window and scrolls inside
  if (document.body.classList.toggle("chatting", page === "chat") !== slim) slim = !slim;
  if (page === "status") requestAnimationFrame(lay);
  window.scrollTo(0, 0);
  if (page === "chat" && !models.length) loadModels();
  if (page === "models") loadModels();
  if (page === "get") loadModels().then(loadShop).then(watchJobs);
  if (page === "settings") loadModels().then(drawSettings);
  if (page === "setup") { check(); drawLink(); loadApiKey(); loadModels().then(loadShop).then(watchJobs); }
  draw();
}
addEventListener("hashchange", turn);

// ---------------------------------------------------------------- status
/// Block digits: 3 x 5.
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
/// Its folder, if there are two of that name.
const folderOf = m => models.some(x => x !== m && plain(x) === plain(m)) ? m.where.split(/[\\/]/).pop() : "";
const title = m => folderOf(m) ? `${plain(m)} (${folderOf(m)})` : plain(m);
const modelIcon = m => familyIcon(offerFamily({ id: m.known || m.name, title: m.title, project: m.where }), m.title);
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
/// Whether something may be shown as it is now: only when it has been that way for as long as `waits` says (ms), so that what comes and
/// goes in a moment does not flicker. The first one counts at once.
const calm = new Map();
function settled(key, what, waits) {
  const now = performance.now(), c = calm.get(key);
  if (!c) { calm.set(key, { shown: what, seen: what, since: now }); return true; }
  if (c.seen !== what) { c.seen = what; c.since = now; }
  if (c.shown !== what && now - c.since >= (waits[what] ?? waits.else ?? 0)) c.shown = what;
  return c.shown === what;
}
const CALM = { reading: 600, idle: 1300, waiting: 1000 };
/// How far a prompt is, as [known, all, known from before, seconds]: what was there already darker, then what is new, how much, and how long the
/// rest takes at the speed so far, or how long it took. Prompts of less than two seconds do not count: an agent sends one after the other, and the bar would only flicker.
const paceOf = p => p[3] >= .3 && p[0] > p[2] ? (p[0] - p[2]) / p[3] : 0;
const isLong = p => p && p[1] - p[2] >= 1000 && p[3] >= .4 && (p[3] >= 2 || paceOf(p) > 0 && (p[1] - p[2]) / paceOf(p) >= 2);
function drawFar(at, p, over) {
  if (!at.children.length) at.append(el("span", "bar two-part", el("i"), el("i")), el("b"), el("span", "dim"), el("span", "dim rest"));
  const [track, much, tokens, rest] = at.children, percent = Math.min(100, Math.floor(100 * p[0] / p[1])), left = paceOf(p) ? (p[1] - p[0]) / paceOf(p) : 0;
  track.children[0].style.width = `${100 * p[2] / p[1]}%`; track.children[1].style.width = `${100 * Math.max(0, p[0] - p[2]) / p[1]}%`;
  at.classList.toggle("over", !!over);
  put(much, `${percent}%`); put(tokens, `${count(p[0])} of ${count(p[1])}`); put(rest, over ? (p[3] > 0 ? `in ${time(p[3])}` : "") : left < 59 ? `${Math.max(1, Math.ceil(left))} s left` : `${time(left)} left`);
  if (at.getAttribute("role") === "progressbar") at.setAttribute("aria-valuenow", percent);
}
/// The line in the panel for reading. It is always there: the last long prompt stays, full, until the next one comes.
let far = null, farGone = 0, farLast = "";
function drawReading(s) {
  const l = s.last, last = l.read && l.read[0] >= 1000 && l.read[2] >= 2 ? [l.read[1], l.read[1], l.read[1] - l.read[0], l.read[2]] : null;
  if (far && far.name !== s.name) { far = null; farLast = ""; }
  if (isLong(s.prompt)) { far = { p: s.prompt, live: true, name: s.name }; farGone = 0; }
  else if (!s.prompt && far && far.live && ++farGone >= 2) far = { p: [far.p[1], far.p[1], far.p[2], far.p[3]], live: false, name: s.name };
  // its exact time comes with the end of the answer
  if (last && `${last}` !== farLast) { farLast = `${last}`; if (!far || !far.live) far = { p: last, live: false, name: s.name }; }
  const pace = far && far.live ? paceOf(far.p) : 0;
  big($("read-big"), pace || readSpeed(l), !(far && far.live));
  show($("read-now"), !!far); show($("read-text"), !far);
  if (far) drawFar($("read-now"), far.p, !far.live);
}
/// Lines with a bar: [name, part, text, class]. Without a number there is no line.
function meters(at, list) {
  keep(at, list.filter(x => x && x[1] != null && !isNaN(x[1])), x => el("div", "", el("dt", "", x[0]), el("dd", "", bar()), el("dd")), (e, x) => { fillBar(e.children[1].firstChild, x[1], x[3]); put(e.children[2], x[2]); });
}

/// What was learnt from the chats, as a fire: the more, the higher it burns. Its outline is real: a place for every layer of the model, from
/// left to right, and how many of the layer's experts did half of the work (white), 80% of it, 95%, and all of it (dark). Without experts on
/// the SSD nothing is learnt, and there is no fire.
const FLAMES = [["#54210f", "#2b1812"], ["#b5420e", "#6e2a10"], ["#ff8b30", "#d9581c"], ["#fff2e2", "#ffc684"]];
const GROWN = 8000;
let learnt = null;
function drawLearnt(s) {
  const l = s.engine === "ready" ? s.learnt : null;
  show($("learnt-panel"), !!l);
  if (!l) { learnt = null; return; }
  if (!learnt || learnt.name !== s.name || learnt.now.length !== l.fire.length) learnt = { name: s.name, now: l.fire.map(() => [0, 0, 0, 0]), clock: 0, wind: 0, rest: 0, embers: [] };
  const high = l.tokens ? .3 + .7 * Math.sqrt(Math.min(1, l.tokens / GROWN)) : 0;
  learnt.to = l.fire.map((_, i) => [3, 2, 1, 0].map(k => {
    const at = j => l.fire[Math.max(0, Math.min(l.fire.length - 1, j))][k];
    return ((at(i - 1) + 2 * at(i) + at(i + 1)) / 4 / l.experts) ** .8 * high;
  }));
  learnt.writing = s.doing === "writing";
  const t = l.there, words = l.tokens * .75, about = words < 1000 ? Math.max(10, Math.round(words / 10) * 10) : Math.round(words / 100) * 100;
  put($("learnt-note"), l.tokens ? `from about ${num(about)} words so far` : "nothing yet");
  put($("learnt-text"), t ? `${Math.round(100 * t[0])}% of what you usually need was ready at this start.` : l.tokens ? "It is learning. The next start will be faster." : "It starts to learn with your first message.");
  meters($("learnt-there"), [["Ready with learning", t ? t[0] : 0, t ? `${Math.round(100 * t[0])}%` : "after the next start"], ["Without it", t ? t[1] : 0, t ? `${Math.round(100 * t[1])}%` : "after the next start", "old"]]);
}
function burn(dt) {
  const m = learnt, c = $("learnt"), W = c.clientWidth, H = c.clientHeight, k = devicePixelRatio || 1;
  if (!m || !W || (m.rest += dt) < .032) return;
  dt = Math.min(.1, m.rest); m.rest = 0;
  if (c.width !== Math.round(W * k) || c.height !== Math.round(H * k)) { c.width = Math.round(W * k); c.height = Math.round(H * k); }
  m.wind += ((m.writing ? 1 : 0) - m.wind) * (1 - Math.exp(-dt / 1.2));
  if (!still.matches) m.clock += dt * (.55 + .9 * m.wind);
  const g = c.getContext("2d"), n = m.now.length, T = m.clock, soft = still.matches ? 1 : 1 - Math.exp(-dt / .9);
  g.setTransform(k, 0, 0, k, 0, 0); g.clearRect(0, 0, W, H);
  m.now.forEach((v, i) => v.forEach((x, j) => v[j] = x + (m.to[i][j] - x) * soft));
  const tops = [];
  FLAMES.forEach(([light, dark], j) => {
    const p = m.now.map((v, i) => {
      const x = (i + .5) / n, side = Math.min(1, Math.min(x, 1 - x) / .07), sway = 1 + (.035 + .035 * m.wind) * (Math.sin(T * 1.7 + i * .8 + j * .7) + Math.sin(T * 2.6 - i * .45 + j * 1.9));
      return [x * W, H - (H - 16) * v[j] * sway * Math.sqrt(side * (2 - side))];
    });
    tops.push(p);
    const line = new Path2D(); line.moveTo(0, H);
    let a = [0, H]; for (const b of p) { line.quadraticCurveTo(a[0], a[1], (a[0] + b[0]) / 2, (a[1] + b[1]) / 2); a = b; }
    line.quadraticCurveTo(a[0], a[1], (a[0] + W) / 2, (a[1] + H) / 2); line.lineTo(W, H);
    g.strokeStyle = light; g.lineJoin = "round";
    g.globalAlpha = .012 + .004 * j;
    for (let wide = 30; wide > 0; wide -= 2) { g.lineWidth = wide; g.stroke(line); }
    g.globalAlpha = 1;
    const f = g.createLinearGradient(0, Math.min(...p.map(q => q[1])), 0, H); f.addColorStop(0, light); f.addColorStop(1, dark);
    line.closePath(); g.fillStyle = f; g.fill(line);
  });
  if (!still.matches && Math.random() < dt * 9 * m.wind && m.embers.length < 40) { const q = tops[1][2 + Math.random() * (n - 4) | 0]; m.embers.push({ x: q[0], y: q[1], up: 16 + Math.random() * 22, side: Math.random() * 6.3, age: 0, life: 1.6 + Math.random() * 1.6 }); }
  m.embers = m.embers.filter(e => (e.age += dt) < e.life);
  for (const e of m.embers) {
    e.y -= e.up * dt; e.x += Math.sin(e.side + e.age * 2.2) * 9 * dt;
    g.globalAlpha = Math.sin(Math.PI * e.age / e.life); g.fillStyle = "#ffb066"; g.beginPath(); g.arc(e.x, e.y, 1.6, 0, 7); g.fill();
  }
  g.globalAlpha = 1;
}

/// The last minute as two curves that move on by themselves, reading and writing, each with a scale of its own. They run a little late, so
/// that the next number is always there before it is needed. How fast a prompt is read is known after a second, or when that is done if it
/// takes less: until then a low mark says that it is being read, then the curve grows out of it.
const PASTS = [
  { id: "read-past", at: 2, step: 500, line: "#4fa3e0", fill: ["rgb(79 163 224 / .24)", "rgb(79 163 224 / 0)"], mark: "#2f6590", what: "reading" },
  { id: "write-past", at: 3, step: 50, line: "#ffa04d", fill: ["rgb(255 160 77 / .26)", "rgb(255 160 77 / 0)"], what: "writing" }];
let pointed = null, offset = null; // where the mouse is, from 0 to 1, in both; the program's clock minus ours
function drawPast(o, now) {
  const c = $(o.id), W = c.clientWidth, H = c.clientHeight, k = devicePixelRatio || 1;
  if (!W || !state || offset == null) return;
  if (c.width !== Math.round(W * k) || c.height !== Math.round(H * k)) { c.width = Math.round(W * k); c.height = Math.round(H * k); }
  const g = c.getContext("2d"), right = W - 50, top = 8, low = H - 5, end = now + offset - 1.6, past = state.past;
  // numbers that came later grow to their height, all others are there at once
  const seen = o.seen || new Map(); o.seen = new Map();
  for (const p of past) { const to = p[o.at] || 0, had = seen.get(p[0]); o.seen.set(p[0], had == null || still.matches ? to : had + (to - had) * .13); }
  const v = p => o.seen.get(p[0]), peak = Math.max(0, ...past.map(p => p[o.at] || 0));
  if (!o.scale || peak > o.scale || peak < o.scale - 1.3 * o.step) o.scale = Math.max(o.step, Math.ceil(peak / o.step) * o.step); // some slack, or it would go up and down
  o.most = o.most ? o.most + (o.scale - o.most) * (still.matches ? 1 : .08) : o.scale;
  const x = t => right - (end - t) / 60 * right, y = n => low - (low - top) * n / o.most;
  g.setTransform(k, 0, 0, k, 0, 0); g.clearRect(0, 0, W, H);
  g.font = "12px " + MONO; g.fillStyle = "#a89488"; g.strokeStyle = "rgb(255 244 236 / 0.08)"; g.lineWidth = 1;
  for (const n of [o.scale, o.scale / 2, 0]) { const h = Math.round(y(n)) + .5; if (h < 0) continue; g.beginPath(); g.moveTo(0, h); g.lineTo(right, h); g.stroke(); g.fillText(num(n), right + 8, h + 4); }
  g.save(); g.beginPath(); g.rect(0, 0, right, H); g.clip();
  if (o.mark) { g.fillStyle = o.mark; past.forEach((p, i) => { if (p[1]) { const a = x(p[0]), b = x(past[i + 1] ? past[i + 1][0] : p[0] + .4); g.fillRect(a, low - 5, b - a + .5, 5); } }); }
  // a smooth curve through every number that never goes above or below them
  const dots = past.map(p => [x(p[0]), y(v(p))]);
  if (dots.length > 1) {
    const line = new Path2D();
    const steep = i => (dots[i + 1][1] - dots[i][1]) / Math.max(.01, dots[i + 1][0] - dots[i][0]);
    const lean = dots.map((d, i) => { if (!i || i === dots.length - 1) return 0; const a = steep(i - 1), b = steep(i); return a * b <= 0 ? 0 : 2 * a * b / (a + b); });
    line.moveTo(...dots[0]);
    for (let i = 1; i < dots.length; i++) {
      const [ax, ay] = dots[i - 1], [bx, by] = dots[i], w = (bx - ax) / 3;
      line.bezierCurveTo(ax + w, ay + lean[i - 1] * w, bx - w, by - lean[i] * w, bx, by);
    }
    const area = new Path2D(line), last = dots[dots.length - 1];
    area.lineTo(last[0], low); area.lineTo(dots[0][0], low);
    const fill = g.createLinearGradient(0, top, 0, low);
    fill.addColorStop(0, o.fill[0]); fill.addColorStop(1, o.fill[1]);
    g.fillStyle = fill; g.fill(area);
    // the line only where there is something
    g.beginPath(); g.rect(0, 0, right, low - 1); g.clip();
    g.strokeStyle = o.line; g.lineWidth = 2; g.stroke(line);
  }
  g.restore();
  const note = $(o.id + "-note");
  if (pointed == null || !past.length) { put(note, ""); return; }
  const t = end - 60 * (1 - Math.min(1, pointed * W / right)), p = past.reduce((a, b) => Math.abs(b[0] - t) < Math.abs(a[0] - t) ? b : a), near = Math.abs(p[0] - t) < 2.5;
  g.strokeStyle = "rgb(255 244 236 / 0.25)"; g.lineWidth = 1; g.beginPath(); g.moveTo(x(t), top); g.lineTo(x(t), low); g.stroke();
  if (near && p[o.at] > 0) {
    g.fillStyle = o.line; g.strokeStyle = "#fff4ec"; g.lineWidth = 1;
    g.beginPath(); g.arc(x(p[0]), y(v(p)), 3, 0, 2 * Math.PI); g.fill(); g.stroke();
  }
  put(note, `${Math.max(0, Math.round(end - t))} s ago: ${near && p[o.at] > 0 ? `${speed(p[o.at])} tokens/s` : near && p[o.at] == null ? o.what : `not ${o.what}`}`);
}
for (const o of PASTS) {
  $(o.id).onmousemove = e => { const r = $(o.id).getBoundingClientRect(); pointed = (e.clientX - r.left) / r.width; };
  $(o.id).onmouseleave = () => { pointed = null; };
}

/// A lane for every agent: what it is doing, how fast it gets its words, how long its chat is.
function drawAgents(s) {
  const most = Math.max(40, ...s.agents.map(a => a.speed)), busy = s.agents.filter(a => a.state !== "idle").length;
  keep($("agents"), s.agents.map(a => [`${a.slot}`, a]), () => el("div", "", el("span"), el("span", "doing"), bar(), el("span", "fast"), el("span", "more dim")), (e, [, a]) => {
    if (!settled(`agent ${a.slot}`, a.state, CALM)) return;
    const part = a.read / Math.max(1, a.prompt), [name, doing, much, fast, more] = e.children;
    const [what, long, right, say] = a.state === "writing" ? ["writing", a.speed / most, `${speed(a.speed)} tok/s`, `${count(a.written)} written, chat of ${count(a.prompt + a.written)}`]
      : a.state === "reading" ? ["reading", part, `${Math.round(100 * part)}%`, `${count(a.read)} of ${count(a.prompt)} tokens`]
      : a.state === "waiting" ? ["paused", 0, "", "waits in RAM for room on the card"] : ["free", 0, "", a.written ? `last answer ${count(a.written)} tokens` : "no agent yet"];
    e.className = "agent " + a.state;
    put(name, `Agent ${a.slot + 1}`); put(doing, what); fillBar(much, long); put(fast, right); put(more, say);
  });
  put($("queue"), `${busy} of ${s.slots} at work${s.speed > 0 ? `, ${speed(s.speed)} tokens/s in all` : ""}${s.queued ? `, ${s.queued} in line` : ""}`);
}
/// Everything below the speeds: agents, graphs, what limits, the PC, the model and the graphics memory.
/// A bar in parts, and below it what they are: [name, words, how much]. What is less than `least` is not shown.
function division(id, parts, least, say) {
  const there = parts.filter(x => x[2] >= least);
  show($(id), there.length > 0); show($(id + "-parts"), there.length > 0);
  keep($(id), parts, x => el("i", "part-" + x[0]), (e, x) => { e.style.flexGrow = x[2]; show(e, x[2] >= least); });
  keep($(id + "-parts"), there, x => el("li", "", el("i", "part-" + x[0]), el("span"), el("span", "dim")), (e, x) => { put(e.children[1], x[1]); put(e.children[2], say(x[2])); });
}
/// What the time of writing goes into, in the order of `parts`: icon and name. PATH: the order in which the model's data passes them.
const COMPONENTS = [["card", "Graphics card"], ["chip", "Processor and RAM"], ["drive", "SSD"], ["words", "Choosing words"]], PATH = [2, 1, 0, 3];
/// How hard each of them works right now, from 0 to 1, in the order of `COMPONENTS`.
function efforts(s) {
  const p = s.pc, at = x => Math.max(.15, Math.min(1, x)), measured = x => x == null ? .5 : at(x / 100);
  const [reads, writes] = p.files || [0, 0], files = reads + writes > .005 ? at((reads + writes) / 4) : 0; // GB/s; the log alone does not count
  if (s.engine === "loading") return [.4, .4, files || .5, 0];
  if (s.engine !== "ready" || s.doing === "idle") return [0, 0, files, 0];
  const writing = s.doing === "writing", t = writing && s.token_time, all = t ? t[1] + t[2] + t[3] + t[4] : 0;
  const cpu = p.own_cpu == null ? 0 : p.own_cpu;
  const ram = writing ? cpu >= 2 && !(all && !t[2]) : cpu >= 2 || s.history.bus[1] > 0;
  return [measured(p.load), ram ? at(cpu / 100) : 0, files, all && t[4] ? .5 : 0];
}
/// A circle with a light that runs around it. Its speed changes without a jump.
function ring() {
  const s = modelSvg("ring");
  s.light = s.lastChild.animate([{ transform: "rotate(0deg)" }, { transform: "rotate(360deg)" }], { duration: 1600, iterations: Infinity });
  s.light.pause();
  return s;
}
function spin(ring, hard) {
  ring.classList.toggle("works", hard > 0);
  if (!hard || matchMedia("(prefers-reduced-motion: reduce)").matches) return ring.light.pause();
  ring.light.updatePlaybackRate(.3 + hard);
  if (ring.light.playState !== "running") ring.light.play();
}
/// What limits the speed: averages over all that was ever done with this model, beside what the hardware can do. What it does right now stands
/// in the panels above.
function drawLimit(s) {
  const h = s.history, most = h.most, dash = "–";
  show($("limit-panel"), s.engine === "ready" || h.write + h.read > 0);
  put($("limit-note"), h.since ? `${count(h.write)} tokens written, ${count(h.read)} read since ${new Date(h.since * 1000).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" })}` : "nothing measured yet");
  const live = s.engine === "ready", now = live && s.token_time, sum = l => l.reduce((a, b) => a + b, 0);
  const [head, why] = $("limit").children, [at, title, text] = s.limit || [-1, "Not known yet", "After the first answer this shows which part of your PC holds up the writing."];
  put(head.firstChild, at < 0 ? "" : now ? "The limit right now:" : "The limit on average:"); put(head.lastChild, title); put(why, text);
  // how much of the time of writing goes into each of them: in the last answer, and on average
  const last = now ? now.slice(1) : h.parts, share = (l, i) => sum(l) > 0 ? l[i] / sum(l) : i ? 0 : 1;
  // the parts of the PC always, choosing words only where it is measured
  const works = efforts(s), parts = PATH.filter(i => i < 3 || sum(last) > 0).map(i => { const [icon, name] = COMPONENTS[i]; return [name, icon, i === at, at < 0 ? 0 : share(last, i), at < 0 ? 0 : share(h.parts, i), works[i]]; });
  // Between two of them the way of the data, with its speed where that is known. It moves while both work. Chats are kept on
  // the SSD, the card and the processor send each other results, and every chosen word goes back to the card.
  const bus = h.bus[s.doing === "reading" ? 1 : 0];
  const [reads, writes] = s.pc.files || [0, 0], speed = x => x >= .095 ? `${x.toFixed(1)} GB/s` : x >= .0005 ? `${Math.round(1000 * x)} MB/s` : "";
  const picture = parts.flatMap((x, i) => {
    if (!i) return [x];
    const both = parts[i - 1][5] > 0 && x[5] > 0;
    // name, not a part of the PC, speed there, speed back, whether it moves there, and back
    if (i === 1) return [["files", null, speed(reads), speed(writes), reads > .005 || s.engine === "loading", writes > .005], x];
    const [there, back] = !live ? ["", ""] : x[1] === "card" ? [speed(bus), speed(h.back[s.doing === "reading" ? 1 : 0])] : [now ? `${num(1000 / now[0])} tokens/s` : "", h.guesses ? `${num(h.guesses)} guesses/s` : ""];
    return [[`to ${x[0]}`, null, there, back, both, both && live], x];
  });
  keep($("components"), picture, x => x[1] ? el("div", "component", el("span", "tag", "Limit"), el("div", "ring", ring(), modelSvg(x[1])), el("span", "name", x[0]), el("strong"), el("span", "dim")) : el("div", "way", el("span"), el("i"), el("i", "back"), el("span")), (e, x) => {
    if (!x[1]) { const [there, one, two, back] = e.children; put(there, x[2]); put(back, x[3]); one.classList.toggle("on", x[4]); two.classList.toggle("on", x[5]); return; }
    const some = x => x < .01 ? "under 1%" : `${Math.round(100 * x)}%`, used = Math.max(x[3], x[4]) >= .005, circle = e.children[1].firstChild;
    e.classList.toggle("limit", x[2]); e.classList.toggle("unused", !used && !x[5]);
    circle.children[1].style.strokeDasharray = `${100 * x[3]} 100`;
    spin(circle, x[5]);
    put(e.children[3], used ? `${some(x[3])} of the time` : x[5] ? live ? writes > reads ? "saving" : "reading" : "loading" : at < 0 ? "not measured yet" : "not needed");
    put(e.children[4], now && used ? `average ${some(x[4])}` : "");
  });
  // name, while writing, while reading, what is possible, and how each of them is written
  const row = (name, wrote, read, can, say, possible) => wrote == null && read == null ? null : [name, ...[wrote, read].map(x => x == null ? null : [can ? x / can : 0, say(x)]), possible || (can ? say(can) : dash)];
  const percent = x => `${Math.round(x)}%`, rate = x => `${x.toFixed(1)} GB/s`;
  const rows = [
    row("Graphics card is busy", h.card[0], h.card[1], 100, percent),
    row("Its memory is busy", h.memory[0], h.memory[1], 100, percent, s.pc.most ? `100% (${num(s.pc.most)} GB/s)` : ""),
    row("Its clock", h.clock[0], h.clock[1], most.clock, x => `${num(x)} MHz`),
    row("From RAM to the processor", h.ram, null, most.ram && Math.max(most.ram, h.ram), rate),
    row("From RAM to the card (PCIe)", h.bus[0], h.bus[1], most.bus, rate),
    row("From the card to RAM", h.back[0], h.back[1], most.bus, x => speed(x) || dash, most.bus ? rate(most.bus) : ""),
    row("Experts found on the card", h.hit == null ? null : 100 * h.hit, null, 100, percent),
    h.step == null ? null : ["Tokens per step", [0, h.step.toFixed(1)], null, dash]].filter(x => x);
  show($("numbers"), rows.length > 0);
  keep($("work").tBodies[0], rows, x => { const name = el("th", "", x[0]); name.scope = "row"; return el("tr", "", name, ...[1, 2].map(() => el("td", "", el("span"), bar())), el("td")); }, (e, x) => {
    [1, 2].forEach(i => { const [text, line] = e.children[i].children, v = x[i]; put(text, v ? v[1] : dash); show(line, !!v && v[0] > 0); if (v) fillBar(line, v[0], v[0] >= .9 ? "full" : ""); });
    put(e.children[3], x[3]);
  });
}
function drawDetails(s) {
  const live = s.engine === "ready", p = s.pc, busy = s.doing !== "idle";
  show($("agents-panel"), live && s.slots > 1);
  if (live && s.slots > 1) drawAgents(s);
  show($("pasts"), live);
  drawLearnt(s);
  show($("alarm"), !!s.alarm);
  if (s.alarm) { const [head, help] = $("alarm").children; put(head.firstChild, s.alarm[0]); put(help, s.alarm[1]); }
  drawLimit(s);
  meters($("pc"), [
    ["Graphics card", p.load == null ? null : p.load / 100, `${p.load}%${p.clock ? `  ${num(p.clock)} MHz` : ""}`],
    ["Its memory", p.memory == null ? null : p.memory / 100, `${p.memory}%`],
    ["Power", p.power == null ? null : p.power / Math.max(400, p.power * 1.1), `${p.power} W`],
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
    ["Remembered", s.kept || 0, s.kept == null ? dash : s.kept ? `${Math.round(100 * s.kept)}% of prompts` : "nothing yet"]]);
  const v = s.vram;
  show($("vram-panel"), !!v);
  if (v) {
    division("vram", [["model", "model", v.model], ["experts", s.experts ? "experts and chat" : v.model ? "chat" : "Pyroclast", v.own - v.model], ["other", v.own > 0 ? "other programs" : "in use", v.other], ["free", "free", v.free]], .05, x => `${x.toFixed(1)} GiB`);
    put($("vram-note"), `${Math.round(v.all)} GiB`);
  }
  const kept = live && s.storage || [];
  show($("storage-panel"), kept.some(x => x > 0));
  division("storage", [["model", "graphics memory", kept[0]], ["ram", "RAM", kept[1]], ["ssd", "SSD", kept[2]]].filter(x => x[2]), 1, size);
  put($("storage-note"), size(kept.reduce((a, b) => a + b, 0)));
  show($("facts-panel"), s.facts.length > 0);
  if ($("facts").dataset.key !== s.facts.join()) { $("facts").dataset.key = s.facts.join(); $("facts").replaceChildren(...s.facts.map(f => el("li", "", f))); }
}
/// The model that runs, or ran last: its icon, name and file, and what it can do.
function drawModel(s) {
  const m = modelOf(s), live = s.engine === "ready", there = s.engine !== "none" || !!s.name;
  $("model-panel").classList.toggle("resting", !running());
  show($("model-head"), there);
  if (there) {
    const look = m || { name: s.name, title: s.name }, icon = $("model-icon");
    if (icon.dataset.key !== look.name) { icon.dataset.key = look.name; icon.replaceChildren(modelIcon(look)); }
    put($("model-name"), look.title);
    put($("model-file"), m ? [m.quant, size(m.bytes), folderOf(m)].filter(x => x).join(", ") : "");
  }
  const about = !live ? [] : [m && m.bits && `${m.bits}-bit`, s.pictures && "Reads pictures", s.slots > 1 && `${s.slots} chats at once`, s.slots < 2 && s.active > 1 && `${s.active - 1} more waiting`].filter(x => x);
  keep($("model-about"), about.map(x => [x]), () => el("li"), (e, x) => put(e, x[0]));
  show($("model-about"), about.length > 0);
  // how long a chat can get, and how much of that the present one takes; with several at once the longest
  const room = live && s.ctx, used = s.chat || 0;
  show($("context"), !!room);
  if (room) meters($("context"), [[s.slots > 1 ? "Context, longest chat" : "Context", used / room, `${num(used)} of ${num(room)} tokens`, used / room > .9 ? "hot" : ""]]);
}
function draw() {
  if (!state) return;
  const s = state, l = s.last, writing = s.doing === "writing", reading = s.doing === "reading";
  if ($("state-word")) $("state-word").className = `state-${s.engine}`;
  put($("version"), `Pyroclast ${s.version}`);
  show($("logout"), !!s.login);
  document.title = s.engine === "ready" ? (writing ? `${speed(s.speed)} tokens/s - Pyroclast` : "Pyroclast") : s.engine === "none" ? "Pyroclast" : `${WORDS[s.engine]} - Pyroclast`;
  put($("strip-name"), s.engine === "none" ? "No model" : nameNow());
  if ($("strip-live")) {
    const liveText = s.engine === "none" ? "" : s.engine === "loading" ? (s.stage || "Loading") : s.engine === "crashed" ? "Stopped with an error" : writing && s.speed > 0 ? `Writing ${speed(s.speed)} t/s` : reading ? "Reading prompt" : "Idle";
    put($("strip-live"), liveText);
  }
  if ($("strip-hw")) {
    const p = s.pc || {};
    const hwParts = [];
    if (s.engine === "ready" || s.engine === "loading") {
      if (p.load != null) hwParts.push(`GPU ${Math.round(p.load)}%`);
      if (p.hot != null) hwParts.push(`${Math.round(p.hot)} °C`);
    }
    put($("strip-hw"), hwParts.join("  "));
  }
  if ($("model-menu-label")) {
    const m = s.engine === "none" || s.engine === "crashed" ? (typeof preferredModel === "function" ? preferredModel() : null) : modelOf(s);
    const label = m ? m.title : s.engine === "none" || s.engine === "crashed" ? "Select model" : nameNow();
    put($("model-menu-label"), label);
  }
  if ($("chat-ctx")) {
    const showCtx = s.engine === "ready" && s.ctx > 0, begun = s.chat > 0 && typeof talk !== "undefined" && talk.length > 0;
    show($("chat-ctx"), showCtx);
    if (showCtx && !begun) put($("chat-ctx"), `${count(s.ctx)} ctx`);
    else if (showCtx) {
      const pct = Math.min(100, Math.round(100 * s.chat / s.ctx));
      put($("chat-ctx"), `${count(s.chat)} / ${count(s.ctx)} ctx (${pct}%)`);
    }
  }
  if (page !== "status") {
    if (page === "chat") drawChatState();
    if (page === "settings") drawSave();
    if (page === "models") drawList();
    if (page === "setup") drawConnect(state);
    return;
  }
  // between two short prompts of an agent it does not say Ready, and not Reading for a blink
  const crashed = s.engine === "crashed";
  show($("state-word").parentElement, !crashed);
  if (!crashed && settled("doing", s.engine === "ready" ? s.doing : s.engine, CALM)) {
    put($("state-word"), s.engine === "ready" && s.doing !== "idle" ? (writing ? "Writing" : "Reading") : WORDS[s.engine]);
    put($("state-time"), s.engine === "loading" && s.since != null ? `${s.stage || "Starting"}, ${time(s.since)}` : s.engine === "ready" && s.doing === "writing" ? `${num(s.tokens)} tokens in ${time(s.busy || 0)}` : s.engine === "ready" && s.doing === "reading" ? `the prompt, for ${time(s.busy || 0)}` : s.engine === "ready" && s.up != null ? `running for ${span(s.up)}${s.answers == null ? "" : `, ${num(s.answers)} answer${s.answers === 1 ? "" : "s"}`}` : "");
  }
  drawModel(s);
  put($("model-note"), foreign() ? "It was started in another way, so it cannot be stopped here." : s.engine !== "none" ? s.note || "" : s.name ? "This model ran last." : "Choose a model to start.");
  show($("model-note"), !!$("model-note").textContent);
  show($("loading"), s.engine === "loading");
  show($("crash-box"), crashed);
  show($("why"), crashed && !!s.why); put($("why"), s.why || "");
  show($("log-wrap"), crashed && s.log.length > 0); put($("log"), s.log.join("\n"));
  const last = modelOf(s), can = !running() && last && last.ok;
  show($("again"), !!can);
  if (can) put($("again"), s.engine === "crashed" ? "Try again" : "Start it");
  show($("again").parentElement, !foreign());
  $("again").onclick = () => act($("again"), () => post("/api/start", { id: last.id }));
  show($("stop"), s.own); show($("choose"), !foreign()); show($("away"), s.engine === "crashed");
  put($("choose"), running() || can ? "Choose another model" : "Choose a model");

  drawReading(s);
  put($("read-text"), l.read ? `Last prompt: ${num(l.read[0])} new tokens` : "");
  const now = writing && s.speed > 0;
  big($("write-big"), now ? s.speed : l.write ? l.write[1] : 0, !now);
  put($("write-text"), writing ? `Now: ${num(s.tokens)} tokens` : l.write ? `Last answer: ${num(l.write[0])} tokens` : "");

  drawDetails(s);
}
/// Where other programs reach the model, and the switch for other devices. With `serve --ui` the page and the API have one address, and the
/// switch is about both, whether a model runs or not.
function drawConnect(s) {
  const m = modelOf(s), can = s.served || m && m.ok && !foreign(), live = s.engine === "ready", loading = s.engine === "loading";
  const ips = network && Array.isArray(network.ips) ? network.ips : [];
  const told = live || s.served; // the server says how it is; else what is saved for the model counts
  const chosen = m ? m.chosen : {}, on = told ? !!s.lan : chosen.lan === "on";
  const bind = told ? s.lan_bind : chosen["lan-bind"] || "0.0.0.0", port = told ? s.lan_port : +chosen["lan-port"] || s.port;
  const canSwitch = !!can && (told ? !!s.lan_control && (!s.served || atHome) : !loading);
  $("lan-panel").classList.toggle("live", on);
  put($("lan-state"), on ? "On" : "Off");
  drawWay(m, ips, bind, port, canSwitch, on);
  show($("api-key-setup"), true);
  show($("api-about"), !!s.served);
  show($("api-key-foot"), !s.served);
  if (s.served) put($("api-about"), s.login ? "OpenAI-compatible API. Programs need the key that you logged in with." : "OpenAI-compatible API. No API key needed.");
  showAddresses(s.served && !s.lan_control ? [`${location.origin}/v1`] : on ? (bind === "0.0.0.0" ? ips : [bind]).map(ip => `http://${ip}:${port}/v1`) : [`http://127.0.0.1:${s.port}/v1`]);
  const off = on && can;
  $("lan-toggle").disabled = !canSwitch;
  $("lan-toggle").className = off ? "small" : "main small";
  put($("lan-toggle"), off ? "Disable LAN access" : "Enable LAN access");
  put($("lan-note"), !can ? (foreign() ? "This model was started in another way." : "Choose a model first.") : told && !s.lan_control ? "Started with --bind, which decides this."
    : s.served ? (!atHome ? "Only the PC that Pyroclast runs on can switch this." : on ? "Until Pyroclast ends. To have it on from the start: --lan on" : "Only this PC can use the model and this page.")
    : loading ? "Wait for the model to finish loading." : on && live && !ips.length ? "This PC has no network address." : on ? "Other devices on your network can use the model." : live ? "Only this PC can use the model." : "Applied the next time the model starts.");
  if (s.served) put($("lan-about"), s.login ? "With LAN access, every device in your network can use the model and this page if it knows the key. Nothing is encrypted. Your firewall may ask once whether to allow it."
    : "With LAN access, every device in your network can use the model and this page, without password or encryption: it can also delete models and read your chats. To ask for a key first, start Pyroclast with --api-key. Your firewall may ask once whether to allow it.");
  else put($("lan-about"), "With LAN access, network devices can use the model. Use an API key to restrict access; traffic is not encrypted. Your firewall may ask once whether to allow it.");
}
/// The address and the port for other devices. What is being chosen stays there until it is applied, or until another model is shown.
let choosing = null;
function drawWay(m, ips, bind, port, can, on) {
  const at = $("lan-bind"), list = ["0.0.0.0", ...ips], mine = choosing === (m ? m.id : "");
  if (at.dataset.key !== list.join("|")) {
    const had = at.value;
    at.dataset.key = list.join("|");
    at.replaceChildren(...list.map(ip => { const o = el("option", "", ip === "0.0.0.0" ? "all of this PC's" : ip); o.value = ip; return o; }));
    if (mine && list.includes(had)) at.value = had;
  }
  if (!mine) { choosing = null; at.value = list.includes(bind) ? bind : "0.0.0.0"; $("lan-port").value = port; }
  at.disabled = $("lan-port").disabled = !can;
  show($("lan-apply"), mine && can && on);
}
$("lan-bind").onchange = $("lan-port").oninput = () => { const m = modelOf(state); choosing = m ? m.id : ""; drawConnect(state); };
function showAddresses(urls) {
  const at = $("lan-address-list"), key = urls.join("|");
  if (at.dataset.key === key) return;
  at.dataset.key = key;
  if (!urls.length) { at.replaceChildren(el("li", "dim", "No LAN address found.")); return; }
  at.replaceChildren(...urls.map(url => {
    const copy = button("Copy", "small ghost", () => {});
    let timer = 0;
    copy.onclick = async () => {
      clearTimeout(timer);
      if (await copyText(url)) {
        put(copy, "Copied"); toast("Address copied");
        timer = setTimeout(() => put(copy, "Copy"), 1500);
      } else {
        put(copy, "Copy"); toast("");
        complain("The browser does not let this page copy. Mark the text and press Ctrl+C.");
      }
    };
    return el("li", "", el("code", "", url), copy);
  }));
}
async function switchLan(on) {
  const m = modelOf(state);
  if (!m && !state.served) return;
  await post("/api/lan", { id: m && m.id, on, bind: $("lan-bind").value, port: Number($("lan-port").value) });
  choosing = null;
  await loadNetwork();
  await loadModels();
  await look();
}
$("lan-toggle").onclick = () => act($("lan-toggle"), async () => {
  const on = !$("lan-panel").classList.contains("live");
  await switchLan(on);
  toast(on ? "LAN access enabled" : "LAN access disabled");
});
$("lan-apply").onclick = () => act($("lan-apply"), async () => { await switchLan(true); toast("Address and port changed"); });
$("logout").onclick = () => act($("logout"), async () => { await post("/api/logout"); location.reload(); });
$("stop").onclick = () => act($("stop"), () => post("/api/stop"));
$("away").onclick = () => act($("away"), () => post("/api/stop"));
let copyLogTimer = 0;
if ($("copy-log")) $("copy-log").onclick = async () => {
  const b = $("copy-log"), txt = $("log") ? $("log").textContent : "";
  if (!txt) return;
  clearTimeout(copyLogTimer);
  if (await copyText(txt)) {
    put(b, "Copied"); toast("Error log copied");
    copyLogTimer = setTimeout(() => put(b, "Copy"), 1500);
  } else {
    put(b, "Copy");
    complain("The browser does not let this page copy. Mark the log and press Ctrl+C.");
  }
};
async function loadNetwork() {
  try { network = await get("/api/network"); draw(); } catch (e) { /* keep what was shown before */ }
}
addEventListener("keydown", e => {
  if (e.defaultPrevented || !(e.ctrlKey || e.metaKey) || e.altKey || e.shiftKey || (e.key || "").toLowerCase() !== "k") return;
  if ($("delete-dialog") && $("delete-dialog").open) return;
  let target = null;
  if (page === "chat") {
    if ($("history") && !$("history").classList.contains("unfolded") && matchMedia("(max-width: 860px)").matches && !$("earlier").hidden) {
      $("history").classList.add("unfolded"); $("earlier").setAttribute("aria-expanded", "true");
    }
    target = $("seek") && !$("seek").hidden ? $("seek") : $("text");
  } else if (page === "models") target = $("models-search");
  else if (page === "get") target = $("words");
  if (target) { e.preventDefault(); target.focus(); }
});

let looking = false, lost = 0;
async function look() {
  if (looking) return;
  looking = true;
  try {
    const news = await get("/api/state");
    // the program was updated while this page was open: its new answers need the new page. Not while somebody is writing here.
    if (state && state.files !== news.files && !$("text").value && !files.length && !document.activeElement.matches("input, textarea")) return location.reload();
    state = news;
    const o = state.clock - performance.now() / 1000;
    offset = offset == null || Math.abs(o - offset) > 1 ? o : offset + (o - offset) * .1;
    if (lost > 1) complain("");
    lost = 0;
    draw();
  } catch (e) { if (e.message !== AUTH_REQUIRED && ++lost === 2) complain(lostIt()); }
  looking = false;
}

// ---------------------------------------------------------------- models
let waiting = 0;
async function loadModels() {
  clearTimeout(waiting);
  try { const m = await get("/api/models"); models = m.models; folders = m.folders; scanning = m.busy; } catch (e) { return; }
  drawFolders();
  draw();
  drawShop(); drawJobs(); drawSteps(); // in get.js: they show which models are there
  if (scanning) waiting = setTimeout(async () => { await loadModels(); if (page === "settings" && !scanning) drawSettings(); }, 700);
}
/// What is about to be deleted, { id, look }: first the program says which files that means, and what the button deletes is that list.
let parting = null, partingReturn = null;
function fillDeleteDialog(m, l) {
  const d = $("delete-dialog"), filesEl = $("delete-files"), staysEl = $("delete-stays"), warnEl = $("delete-warn"), okBtn = $("delete-confirm");
  put($("delete-title"), `Delete ${title(m)} from this PC?`);
  if (!l) {
    filesEl.replaceChildren(el("li", "dim", "Looking at its files ..."));
    show(staysEl, false); put(warnEl, ""); okBtn.disabled = true; put(okBtn, "Delete");
    okBtn.onclick = null;
    return;
  }
  filesEl.replaceChildren(...l.files.map(f => el("li", "", el("span", "", f.name), el("span", "right dim", size(f.bytes)))));
  show(staysEl, l.stays.length > 0);
  put(staysEl, l.stays.length ? `Stays, because another model may use it: ${l.stays.join(", ")}` : "");
  put(warnEl, `${l.runs ? "It is running and will be stopped first. " : ""}This cannot be undone. To have it again you would have to download it again.`);
  put(okBtn, `Delete ${size(l.bytes)}`); okBtn.disabled = false;
  okBtn.onclick = () => act(okBtn, async () => {
    try {
      await post("/api/models/delete", { id: m.id, ticket: l.ticket });
      const msg = `${title(m)} was deleted. ${size(l.bytes)} are free again.`;
      put($("parted"), msg); show($("parted"), true); toast(msg);
    } finally {
      parting = null;
      if (d.open) d.close();
      await loadModels();
    }
  });
}
if ($("delete-dialog")) $("delete-dialog").addEventListener("close", () => {
  parting = null;
  const confirm = $("delete-confirm"), back = partingReturn;
  if (confirm) confirm.onclick = null;
  partingReturn = null;
  drawList();
  if (back && back.isConnected && typeof back.focus === "function" && !back.closest("[hidden]")) back.focus();
});
async function part(m, trigger) {
  const d = $("delete-dialog"), mine = parting = { id: m.id, look: null };
  show($("parted"), false);
  partingReturn = trigger;
  fillDeleteDialog(m, null);
  if (!d.open) d.showModal();
  try {
    mine.look = await post("/api/models/look", { id: m.id });
    if (parting !== mine) return;
    fillDeleteDialog(m, mine.look);
  } catch (e) {
    complain(e instanceof TypeError ? lostIt() : e.message);
    if (parting === mine) parting = null;
    d.close();
  }
}
let drawn = "", modelsFilter = "all";
const MODEL_ICONS = {
  ring: '<circle cx="12" cy="12" r="11" pathLength="100"/><circle cx="12" cy="12" r="11" pathLength="100"/><circle cx="12" cy="12" r="13" pathLength="100"/>',
  card: '<rect x="2" y="6" width="20" height="11" rx="2"/><circle cx="8" cy="11.500" r="2.500"/><circle cx="16" cy="11.500" r="2.500"/><path d="M5 17v3M9 17v3"/>',
  chip: '<rect x="6" y="6" width="12" height="12" rx="1.500"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>',
  drive: '<rect x="3" y="5" width="18" height="14" rx="2"/><path d="M3 14h18"/><path d="M7 16.500h.01M11 16.500h.01"/>',
  words: '<path d="M4 6h16M4 12h10M4 18h7"/><path d="m16 16 2 2 4-4"/>',
  settings: '<path d="M4 6h16"/><path d="M4 12h16"/><path d="M4 18h16"/><circle cx="9" cy="6" r="2" fill="var(--surface-1)"/><circle cx="15" cy="12" r="2" fill="var(--surface-1)"/><circle cx="10" cy="18" r="2" fill="var(--surface-1)"/>',
  trash: '<path d="M3 6h18"/><path d="M8 6V4a1 1 0 0 1 1-1h6a1 1 0 0 1 1 1v2"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6M14 11v6"/>',
  folder: '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
};
function modelSvg(name) {
  const s = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  s.setAttribute("viewBox", "0 0 24 24");
  s.setAttribute("width", "15");
  s.setAttribute("height", "15");
  s.setAttribute("fill", "none");
  s.setAttribute("stroke", "currentColor");
  s.setAttribute("stroke-width", "1.6");
  s.setAttribute("stroke-linecap", "round");
  s.setAttribute("stroke-linejoin", "round");
  s.setAttribute("aria-hidden", "true");
  s.innerHTML = MODEL_ICONS[name]; // constant trusted literals
  return s;
}
function modelIconBtn(name, label, cls, go) {
  const b = button("", "bare icon-action " + (cls || ""), go);
  b.append(modelSvg(name));
  b.setAttribute("aria-label", label);
  b.title = label;
  return b;
}
function shortFolder(p) {
  if (!p) return "";
  const parts = p.split(/[\\/]/).filter(Boolean);
  return parts.length ? parts[parts.length - 1] : p;
}
/// Only when something has changed, so that the keyboard's place in the list stays.
function drawList() {
  const allBtn = $("models-filter-all"), readyBtn = $("models-filter-ready"), searchEl = $("models-search");
  if (allBtn && !allBtn.dataset.bound) {
    allBtn.dataset.bound = "1";
    allBtn.onclick = () => { modelsFilter = "all"; drawList(); };
  }
  if (readyBtn && !readyBtn.dataset.bound) {
    readyBtn.dataset.bound = "1";
    readyBtn.onclick = () => { modelsFilter = "ready"; drawList(); };
  }
  if (searchEl && !searchEl.dataset.bound) {
    searchEl.dataset.bound = "1";
    searchEl.addEventListener("input", () => drawList());
  }
  if (allBtn) { allBtn.classList.toggle("active", modelsFilter === "all"); allBtn.setAttribute("aria-selected", `${modelsFilter === "all"}`); }
  if (readyBtn) { readyBtn.classList.toggle("active", modelsFilter === "ready"); readyBtn.setAttribute("aria-selected", `${modelsFilter === "ready"}`); }

  const q = searchEl ? searchEl.value.trim().toLowerCase() : "";
  const key = JSON.stringify([models, scanning, modelsFilter, q, state && [state.engine, state.own, state.id, state.name]]);
  if (key === drawn) return;
  drawn = key;

  const fine = models.filter(m => m.ok).length;
  const totalBytes = models.reduce((acc, m) => acc + (m.bytes || 0), 0);
  put($("scan-text"), scanning ? "Scanning…" : models.length ? `${fine} of ${models.length} ready, ${size(totalBytes)}` : "");

  const visible = models.filter(m => {
    if (modelsFilter === "ready" && !m.ok) return false;
    if (!q) return true;
    return `${m.title} ${m.quant || ""} ${m.where || ""} ${m.group || ""}`.toLowerCase().includes(q);
  }).slice().sort((a, b) => (isIt(b) ? 1 : 0) - (isIt(a) ? 1 : 0) || (b.ok ? 1 : 0) - (a.ok ? 1 : 0));

  const out = [];
  if (foreign()) out.push(el("p", "models-banner dim", "A model started outside this page is currently running. Stop it there before switching here."));
  if (!visible.length) {
    out.push(el("p", "models-empty dim", scanning ? "Looking for models…" : models.length ? "No local models match this filter." : "No models found yet. Add a folder below, or download one under Get models."));
    $("list").replaceChildren(...out);
    return;
  }

  out.push(el("div", "models-head-row",
    el("span", "", "Model"),
    el("span", "", "Format"),
    el("span", "num-col", "Size"),
    el("span", "num-col", "Speed"),
    el("span", "", "Status"),
    el("span", "act-col", "")
  ));

  for (const m of visible) {
    const active = m.ok && isIt(m);
    const note = !m.ok ? el("p", "model-row-note warn", m.why)
      : m.fit && m.fit !== "good" && m.say ? el("p", "model-row-note warn", m.say)
      : el("p", "model-row-note dim", shortFolder(m.where));
    if (m.where) note.title = m.where;
    const identity = el("div", "model-cell-id",
      modelIcon(m),
      el("div", "model-cell-text",
        el("strong", "", m.title),
        note
      )
    );
    const fmt = el("div", "model-cell-fmt",
      el("span", "fmt-tag", m.quant || "GGUF"),
      m.bits ? el("span", "dim fmt-sub", `${m.bits}-bit${m.ok && m.pictures ? ", vision" : ""}`) : (m.ok && m.pictures ? el("span", "dim fmt-sub", "vision") : null)
    );
    const sz = el("div", "model-cell-num", size(m.bytes));
    const sp = el("div", "model-cell-num dim", m.wrote ? `${speed(m.wrote)} t/s` : "—");
    const statusLabel = active ? (state && state.engine === "ready" ? "Running" : "Loading") : m.ok ? "Ready" : "Unsupported";
    const statusCls = active ? (state && state.engine === "ready" ? "st-running" : "st-loading") : m.ok ? "dim" : "st-warn";
    const st = el("div", "model-cell-status " + statusCls, statusLabel);

    const actions = el("div", "model-cell-actions");
    if (active && state.own) {
      actions.append(button("Stop", "small", e => act(e.target, () => post("/api/stop"))));
    } else if (m.ok && !active && !foreign()) {
      actions.append(button(running() ? "Switch" : "Start", "main small", e => act(e.target, async () => { await post("/api/start", { id: m.id }); location.hash = "#status"; })));
    }
    if (m.ok && m.who !== "-") actions.append(modelIconBtn("settings", `Settings for ${m.title}`, "", () => { which = m.id; location.hash = "#settings"; }));
    actions.append(modelIconBtn("trash", `Delete ${m.title}`, "del-btn", e => part(m, e.currentTarget)));

    const row = el("div", "model-row" + (active ? " is-active" : "") + (!m.ok ? " is-off" : ""), identity, fmt, sz, sp, st, actions);
    row.title = m.where || "";
    out.push(row);
  }
  $("list").replaceChildren(...out);
}
function drawFolders() {
  if (!folders.length) {
    $("folders").replaceChildren(el("li", "folder-empty dim", "No folders configured yet."));
    return;
  }
  $("folders").replaceChildren(...folders.map(f => {
    const info = el("div", "folder-item-info",
      modelSvg("folder"),
      el("span", "folder-path", f.path),
      !f.there ? el("span", "folder-missing", "Not found") : null
    );
    const remove = f.picked ? modelIconBtn("trash", `Remove ${f.path}`, "del-btn", e => act(e.currentTarget, async () => { await post("/api/folder", { path: "" }); await loadModels(); })) : el("span", "folder-tag", "From startup");
    return el("li", "folder-item", info, remove);
  }));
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
    const s = el(o.typed ? "input" : "select"), label = el("label", "", o.label), list = o.values.slice();
    // a value from the terminal or by hand that is not in the list
    if (values[o.name] && !list.some(v => v[0] === values[o.name])) list.push([values[o.name], values[o.name]]);
    s.id = "option-" + o.name; label.htmlFor = s.id;
    if (o.typed) { s.type = "text"; s.placeholder = o.values[0][1]; s.spellcheck = false; s.autocapitalize = "off"; }
    else s.append(...list.map(v => { const x = el("option", "", v[1]); x.value = v[0]; return x; }));
    s.value = values[o.name];
    const mark = () => s.classList.toggle("set", s.value !== "");
    s.onchange = s.oninput = () => { values[o.name] = s.value.trim(); mark(); put($("saved"), ""); drawSave(); };
    mark();
    return el("div", "option", el("div", "option-info", label, el("p", "", o.what)), s);
  }));
  put($("saved"), "");
  drawSave();
}
function drawSave() {
  const m = chosen(), prev = JSON.parse(before || "{}"), changedList = Object.keys(values).filter(k => values[k] !== prev[k]), changed = changedList.length > 0, live = m && state && state.own && isIt(m);
  put($("save"), live ? "Save and start again with them" : "Save");
  $("save").disabled = !changed;
  $("reset").disabled = Object.values(values).every(v => !v);
  if (changed) put($("saved"), `${changedList.length} ${changedList.length === 1 ? "setting" : "settings"} changed`);
}
$("which").onchange = () => { which = $("which").value; drawSettings(); };
$("reset").onclick = () => { for (const s of document.querySelectorAll("#options select, #options input")) if (s.value) { s.value = ""; s.onchange(); } };
$("save").onclick = () => act($("save"), async () => {
  const live = state.own && isIt(chosen());
  await post("/api/settings", { id: which, values, restart: live });
  await loadModels();
  await drawSettings();
  if (live) location.hash = "#status";
  else { const msg = isIt(chosen()) ? "Saved — applies the next time the model starts" : "Saved"; put($("saved"), msg); toast("Settings saved"); }
});

// ---------------------------------------------------------------- API key
async function loadApiKey() {
  try {
    const k = await get("/api/api-key");
    const required = (k.running && k.active) || k.ui_auth;
    $("api-key").value = k.running && k.active ? (k.active_api_key || "") : (k.api_key || "");
    $("api-key").placeholder = required ? "API key (required)" : "API key (optional)";
    put($("api-key-qualifier"), required ? "(required)" : "(optional)");
    put($("api-key-foot"), required ? "OpenAI-compatible API. API key required; send it as a Bearer token." : "OpenAI-compatible API. Optional API key; send it as a Bearer token.");
    let note;
    if (k.override) note = "The current key comes from a command-line or environment override; change it in the launcher.";
    else if (k.running && k.active && k.restart) note = "Active now; the saved key differs and would require a restart.";
    else if (k.restart) note = k.api_key ? "Saved; restart the engine to apply it." : "Clearing; restart the engine to apply it.";
    else if (k.running && k.active) note = "Active now; no model restart needed.";
    else if (k.running) note = "The running engine has no API key.";
    else if (k.api_key) note = "Saved for the next engine start.";
    else if (k.ui_auth) note = "The UI still requires the last engine key; clear it here to disable UI authentication.";
    else note = "No API key required.";
    put($("api-key-note"), note);
  } catch (e) { /* the rest of Setup still works */ }
}
async function saveApiKey() {
  const key = $("api-key").value;
  const k = await post("/api/api-key", { api_key: key });
  if (!k.override) setUiApiKey(key);
  await loadApiKey();
  toast(key ? "API key saved and applied" : "API key cleared");
}
$("api-key-save").onclick = () => act($("api-key-save"), saveApiKey);
$("api-key-clear").onclick = () => act($("api-key-clear"), async () => { $("api-key").value = ""; await saveApiKey(); });
$("api-key-login-form").onsubmit = e => {
  e.preventDefault();
  setUiApiKey($("api-key-login-input").value);
  $("api-key-login").close();
  location.reload();
};
$("api-key-login-cancel").onclick = () => $("api-key-login").close();

// ---------------------------------------------------------------- setup check
async function check() {
  const LABEL = { ok: "OK", look: "Note", problem: "Problem" };
  try {
    const all = await get("/api/checks");
    checked = all; drawSteps();
    $("checks").replaceChildren(...all.map(c => {
      const statusNote = c.state === "ok" ? null : el("span", "check-flag", LABEL[c.state] || c.state);
      return el("li", c.state, el("strong", "", c.name), el("div", "check-detail", el("p", "", c.found, statusNote ? " " : null, statusNote), c.todo ? el("p", "dim", c.todo) : null));
    }));
    return all;
  } catch (e) { complain(lostIt()); }
}
/// The check takes only a moment, and mostly the same comes out again. So it is shown long enough to be seen, and says when it was.
$("recheck").onclick = () => act($("recheck"), async () => {
  put($("recheck"), "Checking ..."); put($("check-text"), ""); $("checks").classList.add("busy");
  const [all] = await Promise.all([check(), drawLink(), new Promise(r => setTimeout(r, 700))]);
  put($("recheck"), "Check again"); $("checks").classList.remove("busy");
  if (!all) return;
  const n = s => all.filter(c => c.state === s).length, some = [[n("problem"), "problem"], [n("look"), "note"]].filter(x => x[0]).map(x => `${x[0]} ${x[1]}${x[0] === 1 ? "" : "s"}`).join(" and ");
  put($("check-text"), `Checked at ${new Date().toLocaleTimeString()}: ${some || "everything is OK"}`);
});

// ---------------------------------------------------------------- opencode
let linkWait = 0;
async function drawLink() {
  clearTimeout(linkWait);
  let l;
  try { l = await get("/api/opencode"); } catch (e) { return; }
  const list = l.models || [], ours = list.filter(m => !m.by).length, theirs = list.length - ours;
  const many = n => `${n} model${n === 1 ? "" : "s"}`;
  put($("link-state"), !l.found ? "Not found on this PC" : l.busy ? "Looking for models ..." : l.on ? `Connected: ${many(ours)} in opencode's list` : "Not connected");
  $("link-top").classList.toggle("on", !!l.on);
  put($("link-text"), !l.found ? "If you install opencode, Pyroclast can put your models into its list."
    : l.on ? `They are under "Pyroclast (local)", new downloads too. Start a model here before you pick it there.`
    : "Puts your models into opencode's list, with the right chat length, and keeps it up to date. Only Pyroclast's own section of opencode's settings changes, and a copy is saved first.");
  put($("link-trouble"), l.trouble || ""); show($("link-trouble"), !!l.trouble);
  // one box for each family, one line for each model
  const boxes = [...new Set(list.map(m => m.family))].map(f => el("div", "family", el("h3", "", f), el("ul", "", ...list.filter(m => m.family === f).map(m =>
    el("li", m.by ? "theirs" : "", el("span", "", m.short), el("span", "dim", m.by ? "added by you" : m.ctx ? `${num(m.ctx)} tokens` : "not started yet"))))));
  $("link-models").replaceChildren(...(!l.found ? [] : boxes.length || l.busy ? boxes : [el("p", "dim", "There is no model yet that can run.")]));
  const s = $("link-switch");
  show(s, l.found && (l.on || !l.trouble)); put(s, l.on ? "Disconnect" : "Connect opencode"); s.className = l.on ? "" : "main";
  s.onclick = () => act(s, async () => { await post("/api/opencode", { on: !l.on }); await drawLink(); });
  const notes = !l.found ? [] : [list.some(m => !m.by && !m.ctx) ? "How long a chat can get is entered when a model runs for the first time." : "", theirs ? `${many(theirs)} you added to opencode yourself: left as they are.` : "", l.on && l.copy ? `Copy of the old settings: ${l.copy}` : ""].filter(x => x);
  put($("link-note"), notes.join(" ")); show($("link-note"), notes.length > 0);
  show($("link-more"), !!l.text && !l.on || !!l.trouble && !!l.text);
  put($("link-json"), l.text || ""); put($("link-file"), l.file ? `Belongs in ${l.file}` : "");
  if (l.busy && page === "setup") linkWait = setTimeout(drawLink, 1000);
}
$("link-copy").onclick = async () => {
  if (await copyText($("link-json").textContent)) { put($("link-copy"), "Copied"); toast("Config copied"); }
  else { getSelection().selectAllChildren($("link-json")); put($("link-copy"), "Press Ctrl+C"); }
  setTimeout(() => put($("link-copy"), "Copy"), 2000);
};

// ---------------------------------------------------------------- the banner: a field of experts
// The harder the graphics card works, the more of them glow. While a prompt is read a wave runs through them, while Pyroclast writes
// sparks fly, the more the faster it writes. At rest it flickers slowly, with a spark now and then.
const field = $("field");
const FIRE = [[.56, 46, 35, 29], [.69, 138, 59, 22], [.84, 217, 88, 28], [1, 255, 160, 77], [1.5, 255, 244, 236]]; // heat and colour
// Whatever moves has a clock of its own that only runs on, now faster, now slower. Time since the start times a speed would jump whenever the
// speed changes, and the more the longer the page is open.
let dots = [], wide = 1, heat = { load: 0, wave: 0, sparks: 0 }, wave = 0, shine = -20, haste = 20, at = 0;
function lay() {
  const w = field.clientWidth, h = field.clientHeight, k = devicePixelRatio || 1;
  field.width = w * k; field.height = h * k;
  const from = document.querySelector(".logo").getBoundingClientRect().right - field.getBoundingClientRect().left + 24;
  let seed = 7;
  const random = () => (seed = seed * 16807 % 2147483647) / 2147483647;
  dots = []; wide = Math.max(1, w - from);
  for (let y = 6; y < h; y += 13) for (let x = from; x < w - 4; x += 13) dots.push({ x, y, u: (x - from) / wide, noise: (random() + random() + random() - 1.5) * .32, pace: .6 + random() * 1.6, phase: random() * 6.3, hot: 0, spark: 0 });
}
function colour(v) {
  if (v <= FIRE[0][0]) return "rgb(46 35 29)";
  for (let i = 1; i < FIRE.length; i++) if (v < FIRE[i][0] || i === FIRE.length - 1) {
    const a = FIRE[i - 1], b = FIRE[i], p = Math.min(1, (v - a[0]) / (b[0] - a[0]));
    return `rgb(${a[1] + (b[1] - a[1]) * p | 0} ${a[2] + (b[2] - a[2]) * p | 0} ${a[3] + (b[3] - a[3]) * p | 0})`;
  }
}
function glow(dt) {
  const s = state, c = field.getContext("2d"), k = devicePixelRatio || 1, soft = 1 - Math.exp(-dt / 1.2);
  const doing = !s ? "" : s.engine === "loading" ? "loading" : s.engine === "ready" ? s.doing : "";
  const to = { load: s && s.pc.load != null ? s.pc.load / 100 : doing === "writing" || doing === "reading" ? .7 : 0, wave: doing === "reading" || doing === "loading" ? 1 : 0, sparks: doing === "writing" ? Math.min(30, 6 + s.speed / 12) : 2.5 };
  if (still.matches) to.wave = to.sparks = 0; // a still picture that only follows the load
  for (const x in heat) heat[x] += (to[x] - heat[x]) * soft;
  // each spark is a dot that flares up and cools down
  for (let n = heat.sparks * dt; n > 0 && dots.length; n--) if (Math.random() < n) dots[Math.random() * dots.length | 0].hot = 1;
  if (!still.matches) wave = (wave + dt * (doing === "loading" ? .3 : .45)) % 1.5;
  c.setTransform(k, 0, 0, k, 0, 0);
  c.clearRect(0, 0, field.width, field.height);
  for (const d of dots) {
    d.hot *= Math.exp(-dt / .5); d.spark += (d.hot - d.spark) * (1 - Math.exp(-dt / .09));
    if (!still.matches) d.phase = (d.phase + dt * d.pace * (1 + heat.load)) % (2 * Math.PI);
    const near = (d.u + d.y / 400 - wave + .25) / .11;
    const v = d.u * .62 + d.y / field.clientHeight * .2 + d.noise - .08 + heat.load * .32 + Math.sin(d.phase) * (.1 + .03 * heat.load) + heat.wave * .6 * Math.exp(-near * near) + d.spark * .8;
    c.fillStyle = colour(v);
    c.beginPath(); c.arc(d.x, d.y, 3.2 + .9 * Math.min(1, d.spark), 0, 7); c.fill();
  }
}
addEventListener("resize", lay);

/// The light that runs over the name: slowly at rest, twice as fast while Pyroclast works. In letters' cells, 10 wide.
const SHINE = [$("shine"), $("shine-thin")];
function shimmer(dt) {
  const live = state && ["reading", "writing"].includes(state.doing), old = shine;
  haste += ((live ? 46 : 20) - haste) * (1 - Math.exp(-dt / .8));
  shine = still.matches ? -20 : shine + dt * haste > 178 ? -12 : shine + dt * haste;
  if (old < 90 || shine < 90) for (const g of SHINE) g.setAttribute("gradientTransform", `translate(${(shine * 10).toFixed(1)})`);
}

/// Everything that moves by itself, up to 60 times a second; the browser stops it while the page is not in sight. Who has switched
/// animations off gets a new picture twice a second.
function frame(ms) {
  requestAnimationFrame(frame);
  if (ms - at < (still.matches ? 500 : 14)) return;
  const dt = Math.min(.1, (ms - at) / 1000);
  at = ms;
  if (page === "status") { glow(still.matches ? 9 : dt); shimmer(dt); }
  flow(performance.now());
  if (page === "chat") glide(dt);
  if (page !== "status") return;
  for (const b of [$("read-big"), $("write-big")]) {
    if (b.now == null) continue;
    b.now = still.matches || Math.abs(b.to - b.now) < .5 ? b.to : b.now + (b.to - b.now) * (1 - Math.exp(-dt / .25));
    drawBig(b);
  }
  if (!$("pasts").hidden) for (const o of PASTS) drawPast(o, performance.now() / 1000);
  if (!$("learnt-panel").hidden) burn(dt);
}

// ---------------------------------------------------------------- the menu, folded to its signs
function foldMenu(on) {
  document.body.classList.toggle("folded", on);
  const b = $("fold");
  b.setAttribute("aria-expanded", `${!on}`);
  b.title = on ? "Expand the menu" : "Collapse the menu";
  b.setAttribute("aria-label", b.title);
  for (const a of document.querySelectorAll("#rail > nav a")) a.title = on ? a.textContent : "";
}
$("fold").onclick = () => {
  const on = !document.body.classList.contains("folded");
  foldMenu(on);
  lay();
  try { localStorage.setItem("menu-folded", on ? "1" : "0"); } catch (e) { /* only for now, then */ }
};

// ---------------------------------------------------------------- start
async function run() {
  await look();
  setTimeout(run, document.hidden ? 3000 : 500);
}
// the next start of a model opens the page again; another tab that is still there says so itself with its next question
addEventListener("pagehide", () => navigator.sendBeacon("/api/closed"));
// chat.js comes after this file, so everything begins when both are there
addEventListener("DOMContentLoaded", () => {
  try { foldMenu(localStorage.getItem("menu-folded") === "1"); } catch (e) { /* no memory: unfolded */ }
  lay();
  turn();
  if (!["models", "get", "settings"].includes(page)) loadModels();
  loadNetwork();
  run();
  requestAnimationFrame(frame);
});
