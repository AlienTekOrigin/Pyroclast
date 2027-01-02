"use strict";
// "Get models": the search, the downloads, and the steps of a first start. Uses the helpers of ui.js.
let shop = null, jobs = [], asking = 0, found = null, openPlan = null; // openPlan: the model whose files are shown, { at, plan }
const LEVEL = { good: ["✓", "fits"], slow: ["!", "tight"], no: ["✕", "off"] };
const fitLine = (level, say) => say ? el("p", "fit " + (LEVEL[level] || ["", ""])[1], `${(LEVEL[level] || [""])[0]} ${say}`.trim()) : null;
// Where models come from: Hugging Face, unless the user has named a mirror.
const site = () => shop && shop.site || "https://huggingface.co";
const siteName = () => shop && shop.mirrored ? shop.site.replace(/^https?:\/\//, "") : "Hugging Face";
const hugging = project => { const a = el("a", "", project); a.href = `${site()}/${project}`; a.target = "_blank"; a.rel = "noopener noreferrer"; return a; };
const working = () => jobs.some(j => ["waiting", "loading", "checking", "pausing"].includes(j.now));

async function loadShop() {
  try { shop = await get("/api/get"); } catch (e) { return; }
  jobs = shop.jobs;
  drawShop(); drawJobs(); drawSteps();
}
/// The downloads move on by themselves while their page is open.
async function watchJobs() {
  clearTimeout(asking);
  const wanted = page === "get" || page === "setup";
  if (wanted && working()) {
    const before = jobs.filter(j => j.now === "done").length;
    try { jobs = await get("/api/get/jobs"); } catch (e) { /* the next one may work */ }
    drawJobs(); drawSteps();
    if (jobs.filter(j => j.now === "done").length !== before) { await loadModels(); await loadShop(); }
  }
  if (wanted) asking = setTimeout(watchJobs, 700);
}
const change = (j, what) => e => act(e.target, async () => { await post("/api/get/change", { job: j.job, do: what }); jobs = await get("/api/get/jobs"); drawJobs(); drawSteps(); });

// ---------------------------------------------------------------- downloads
const left = j => j.speed > 0 ? (j.bytes - j.got) / j.speed : 0;
function jobText(j) {
  const much = `${gib(j.got).toFixed(1)} of ${gib(j.bytes).toFixed(1)} GiB`;
  return { waiting: `${much}, waits for the one before it`, loading: `${much}${j.speed ? `, ${(j.speed / 1e6).toFixed(0)} MB/s, ${left(j) >= 60 ? `${span(Math.ceil(left(j) / 60) * 60).replace(" 0 s", "")} left` : "less than a minute left"}` : ", connecting"}`,
    checking: `${much}, comparing it with its checksum`, pausing: `${much}, pausing`, paused: `${much}, paused`, failed: much, done: `${gib(j.bytes).toFixed(1)} GiB, complete and checked` }[j.now];
}
function drawJobs() {
  for (const at of document.querySelectorAll(".jobs")) keep(at, jobs.map(j => [`${j.job}`, j]), ([, j]) => el("div", "job", el("div", "job-head", el("h4"), el("p", "facts"), el("p", "buttons")), bar(), el("p", "off"), byHand(j.project)), (e, [, j]) => {
    const [head, much, why, hand] = e.children;
    const [name, text, row] = head.children;
    show(hand, j.now === "failed");
    put(name, j.title); fillBar(much, j.got / Math.max(1, j.bytes), j.now === "failed" ? "bad" : ""); show(much, j.now !== "done");
    put(text, jobText(j)); put(why, j.why); show(why, !!j.why);
    const model = models.find(m => m.id === j.model && m.ok), key = `${j.now} ${!!model} ${running()}`;
    if (row.dataset.key === key) return;
    row.dataset.key = key;
    row.replaceChildren(...[
      j.now === "done" && model && !foreign() && !isIt(model) ? button(running() ? "Switch to it" : "Start", "main", e => act(e.target, async () => { await post("/api/start", { id: model.id }); location.hash = "#status"; })) : null,
      ["loading", "checking", "waiting"].includes(j.now) ? button("Pause", "small", change(j, "pause")) : null,
      j.now === "paused" ? button("Continue", "main small", change(j, "go")) : null, j.now === "failed" ? button("Try again", "main small", change(j, "go")) : null,
      ["paused", "failed"].includes(j.now) ? sure("Delete", change(j, "drop")) : null,
      j.now === "done" ? button("Dismiss", "small", change(j, "drop")) : null].filter(x => x));
  });
  show($("jobs-panel"), jobs.length > 0);
}
/// A button that asks once more.
function sure(text, go) { const b = button(text, "", () => { b.textContent = "Really delete?"; b.onclick = go; setTimeout(() => { b.textContent = text; b.onclick = first; }, 4000); }), first = b.onclick; return b; }

// ---------------------------------------------------------------- what belongs to a model
/// For whoever wants to get the files without this page.
function byHand(project) {
  const p = el("p", "dim"), a = hugging(project);
  a.href += "/tree/main"; a.textContent = `See the files on ${siteName()}`;
  p.append(a, `. If you download some yourself, put them into a folder of their own in ${shop ? shop.folder : "the folder of your models"}, and look for models again.`);
  return p;
}
/// The files of a model before anything is downloaded.
function planBox(p) {
  const box = el("div", "plan");
  if (!p) { box.append(el("p", "dim", `Looking at the files on ${siteName()} ...`)); return box; }
  if (p.error) { box.append(...[el("p", "off", p.error), p.project ? byHand(p.project) : null, el("p", "buttons", button("Close", "", closePlan))].filter(x => x)); return box; }
  if (!p.ok) { box.append(...[el("p", "off", p.why), p.detail ? el("p", "where", p.detail) : null, el("p", "dim", "Nothing was downloaded."), byHand(p.project), el("p", "buttons", button("Close", "", closePlan))].filter(x => x)); return box; }
  const list = el("ul", "", ...p.files.map(f => el("li", "", el("span", "", f.name), el("span", "dim", f.what), el("span", "right", f.there ? "is here already" : size(f.bytes)))));
  const tight = p.room != null && p.room < p.missing + 2 * 2 ** 30;
  const from = el("p", "dim", "From "); from.append(hugging(p.project), `, to ${p.folder}. ${p.room == null ? "" : `${size(p.room)} are free there.`}`);
  const go = button(p.missing ? "Start download" : "All of it is here", "main", e => act(e.target, async () => { await post("/api/get/start", { plan: p.plan }); openPlan = null; toast("Download started"); await loadShop(); drawFound(); window.scrollTo(0, 0); window.scrollTo(0, 0); }));
  go.disabled = tight || !p.missing;
  box.append(...[fitLine(p.fit, p.say), list, from, tight ? el("p", "off", `There is not enough room on this drive: ${size(p.missing)} are needed.`) : null, el("p", "buttons", go, button("Close", "", closePlan))].filter(x => x));
  return box;
}
function closePlan() { openPlan = null; drawShop(); drawFound(); drawSteps(); }
async function plan(at, ask) {
  const mine = openPlan = { at, plan: null };
  const draw = () => { drawShop(); drawFound(); drawSteps(); };
  draw();
  try { mine.plan = await post("/api/get/plan", ask); } catch (e) {
    const offer = shop && Array.isArray(shop.offers) ? shop.offers.find(o => o.id === (ask && ask.offer)) : null;
    mine.plan = { error: e instanceof TypeError ? lostIt() : e.message, project: (ask && ask.project) || (offer && offer.project) || "" };
  }
  if (openPlan === mine) draw();
}
const boxAt = at => openPlan && openPlan.at === at ? planBox(openPlan.plan) : null;
const here = o => models.find(m => m.ok && (m.known === o.id || m.name === o.file));
const coming = o => jobs.find(j => j.now !== "done" && j.title === `${o.title}, ${o.quant}`);

/// The model that a first start suggests.
function offer(o, at) {
  const have = here(o), load = coming(o);
  const facts = factLine([o.quant, `${o.bits}-bit`, size(o.bytes)]);
  const right = el("div", "do", have ? el("span", "dim", "On this PC") : load ? el("span", "dim", "Downloading") : button("Get it", "main", () => plan(at, { offer: o.id })));
  return el("div", o.fit === "no" && !have ? "item no" : "item", el("div", "", el("h4", "", o.title), el("p", "facts", facts), el("p", "dim", o.about), have ? null : fitLine(o.fit, o.say)), right, boxAt(at));
}
// The logo of a model's maker, which comes with the program; for what Pyroclast does not know, the first letter.
const MAKERS = { "flash-next": "qwen", qwen4: "qwen", muse: "meta", "gemma-26b": "gemma", "gemma-31b": "gemma", gemma: "gemma", nemochonk: "mistral", mistral: "mistral", deepseek: "deepseek", hy4: "tencent" };
function offerFamily(o) {
  const s = `${o.id || ""} ${o.title || ""} ${o.project || ""}`.toLowerCase().replaceAll("flash next", "flash-next");
  if (s.includes("gemma")) return s.includes("26b") ? "gemma-26b" : s.includes("31b") ? "gemma-31b" : "gemma";
  return ["flash-next", "nemochonk", "deepseek", "muse", "mistral", "hy4"].find(f => s.includes(f)) || (s.includes("qwen") ? "qwen4" : "");
}
function familyIcon(family, name) {
  const wrap = el("span", "offer-icon"), maker = MAKERS[family];
  wrap.setAttribute("aria-hidden", "true");
  if (!maker) { wrap.textContent = (name || "M")[0].toUpperCase(); return wrap; }
  const img = el("img"); img.src = `/makers/${maker}.svg`; img.alt = "";
  wrap.append(img);
  return wrap;
}
/// One version of a model: what it is, its size, and the button. Only what does not simply fit gets a remark.
function version(o, family, best) {
  const have = here(o), at = "offer " + o.id, extra = o.title.replace(family, "").trim();
  const name = el("p", "version-name", el("strong", "", [`${o.bits}-bit`, extra].filter(x => x).join(", ")), el("span", "dim", o.quant), best ? el("span", "best", "Good first choice") : null);
  const right = have ? el("span", "have", "✓ On this PC") : coming(o) ? el("span", "dim", "Downloading") : scanning ? el("span", "dim", "Checking …") : button("Download", best ? "main" : "", () => plan(at, { offer: o.id }));
  return el("div", "version" + (o.fit === "no" && !have ? " no" : ""), el("div", "", name, el("p", "dim", o.about), have || o.fit === "good" ? null : fitLine(o.fit, o.say)), el("span", "right", size(o.bytes)), el("div", "do", right), boxAt(at));
}
let shopDrawn = "";
/// Only when something has changed, so that the keyboard's place in the list stays.
function drawShop() {
  if (!shop) return;
  show($("no-curl"), !shop.curl);
  put($("hub-title"), `Search ${siteName()}`); put($("source-text"), siteName()); show($("mirror-off"), shop.mirrored);
  $("this-pc").replaceChildren(...[shop.card > 0 && `${Math.round(shop.card)} GiB graphics memory`, state && state.ram && `${Math.round(gib(state.ram[1]))} GiB RAM`, shop.room != null && `${size(shop.room)} free on the drive`].filter(x => x).map(x => el("span", "hw-pill", x)));
  const key = JSON.stringify([scanning, shop.offers, shop.offers.map(o => [!!here(o), !!coming(o)]), openPlan]);
  if (key === shopDrawn) return;
  shopDrawn = key;
  const first = !scanning && !models.some(m => m.ok), best = first ? advice() : null;
  if (first) $("tested").open = true; // whoever has no model yet begins with these
  put($("tested-text"), `${shop.offers.length} versions that were tried with Pyroclast`);
  $("offers").replaceChildren(...[...new Set(shop.offers.map(offerFamily))].map(f => {
    const name = familyName(f), list = shop.offers.filter(o => offerFamily(o) === f);
    return el("section", "offer", el("div", "offer-head", familyIcon(f, name), el("h3", "", name)), ...list.map(o => version(o, name, best && o.id === best.id)));
  }));
}

// ---------------------------------------------------------------- the search and its filters
/// Which bits are wanted (none: all), and whether what is too large for this PC is left out.
const sieve = { bits: new Set(), fits: false };
const passes = (bits, fit) => (!sieve.bits.size || sieve.bits.has(bits)) && !(sieve.fits && fit === "no");
const anySieve = () => sieve.bits.size > 0 || sieve.fits;
/// A project passes if one of its models does; of one that was named by its address nothing is known yet.
const inSieve = p => !anySieve() || !p.bits || (p.bits.length ? p.bits.some(b => passes(...b)) : !sieve.bits.size);
const familyName = f => { const o = f && [...$("family").options].find(o => o.value === f); return o ? o.textContent : null; };
const daysAgo = t => { const d = Math.floor((Date.now() - Date.parse(t)) / 864e5); return !(d >= 0) ? "" : d < 1 ? "today" : d < 2 ? "yesterday" : d < 60 ? `${d} days ago` : d < 730 ? `${Math.round(d / 30.4)} months ago` : `${Math.floor(d / 365)} years ago`; };
const inFolder = p => models.some(m => m.where.split(/[\\/]/).includes(p.id.split("/")[1]));
function drawSieve() {
  const list = found && found.projects || [], there = new Set(sieve.bits);
  for (const p of list) for (const [b] of p.bits || []) there.add(b);
  show($("sieve"), there.size > 0);
  keep($("sieve-bits"), [...there].sort((a, b) => a - b).map(b => [`${b}`, b]), ([, b]) => button(`${b}-bit`, "pill", () => { if (!sieve.bits.delete(b)) sieve.bits.add(b); drawFound(); }), (e, [, b]) => e.setAttribute("aria-pressed", `${sieve.bits.has(b)}`));
  $("sieve-fit").setAttribute("aria-pressed", `${sieve.fits}`);
  show($("sieve-off"), anySieve());
  const n = list.filter(inSieve).length;
  put($("sieve-text"), n === list.length ? `${n} project${n === 1 ? "" : "s"}` : `${n} of ${list.length} projects`);
}
$("sieve-fit").onclick = () => { sieve.fits = !sieve.fits; drawFound(); };
$("sieve-off").onclick = () => { sieve.bits.clear(); sieve.fits = false; drawFound(); };
/// One model of a project: its format, whether it fits, its size, and what can be done.
function choice(p, m) {
  const [mark, cls] = LEVEL[m.fit] || ["", ""], fit = el("span", "fit " + cls, { good: `${mark} fits`, slow: `${mark} slower`, no: `${mark} too large` }[m.fit] || "");
  fit.title = m.say || "";
  return el("div", "choice", el("span", "", m.quant || m.name || m.key), el("span", "dim", m.bits ? `${m.bits}-bit` : ""), fit, el("span", "right", size(m.bytes)),
    models.some(x => x.name === m.name) ? el("span", "dim right", "on this PC") : button("Download", "small", () => plan(`${p.id} ${m.key}`, { project: p.id, key: m.key })));
}
function projectFiles(p) {
  if (found.why) return [el("p", "off", found.why)];
  if (!found.models) return [el("p", "dim", "Reading the list of files ...")];
  if (!found.models.length) return [el("p", "dim", "There are no GGUF models in it.")];
  const some = found.models.filter(m => passes(m.bits, m.fit)), off = found.models.length - some.length;
  return [...some.flatMap(m => [choice(p, m), boxAt(`${p.id} ${m.key}`)].filter(x => x)), off ? el("p", "dim", `${off} more ${off === 1 ? "does" : "do"} not match what you chose above.`) : null].filter(x => x);
}
function drawFound() {
  drawSieve();
  if (!found) return;
  if (found.error) { $("found").replaceChildren(el("p", "off", found.error)); return; }
  if (!found.projects) { $("found").replaceChildren(el("p", "dim", "Searching ...")); return; }
  const list = found.projects.filter(inSieve), newest = found.order === "createdAt";
  $("found").replaceChildren(...(list.length ? list.map(p => {
    const mine = found.opened === p.id, title = el("h4"), day = daysAgo(newest ? p.made : p.changed); title.append(hugging(p.id));
    const facts = p.downloads == null ? [] : [familyName(p.family), `${count(p.downloads)} downloads`, p.likes ? `${count(p.likes)} likes` : null, day ? `${newest ? "made" : "changed"} ${day}` : null].filter(x => x);
    const bits = p.bits && p.bits.length ? el("p", "bits", ...p.bits.map(([b, fit]) => el("span", passes(b, fit) ? "" : "out", `${b}-bit`)), inFolder(p) ? el("span", "own", "on this PC") : null) : null;
    return el("div", "item", el("div", "", title, facts.length ? el("p", "facts", facts.join(", ")) : null, bits), el("div", "do", button(mine ? "Close" : "Show versions", "", () => project(mine ? "" : p.id))), mine ? el("div", "plan", ...projectFiles(p)) : null);
  }) : [el("p", "dim", found.projects.length ? "None of these projects matches what you chose above." : "Nothing was found.")]));
}
async function project(id) {
  Object.assign(found, { opened: id, models: null, why: "" });
  drawFound();
  if (!id) return;
  const p = found.projects.find(p => p.id === id);
  try { const r = await post("/api/get/project", { project: id, family: p && p.family }); if (found.opened === id) found.models = r.models; } catch (e) { found.why = e.message; }
  drawFound();
}
const useMirror = (at, by) => act(by, async () => { await post("/api/mirror", { at }); found = openPlan = null; $("found").replaceChildren(); $("mirror-at").value = ""; await loadShop(); drawFound(); toast(`Models now come from ${siteName()}`); });
$("mirror").onsubmit = e => { e.preventDefault(); if ($("mirror-at").value.trim()) useMirror($("mirror-at").value, e.submitter); };
$("mirror-off").onclick = e => useMirror("", e.target);
$("search").onsubmit = async e => {
  e.preventDefault();
  const mine = found = { order: $("order").value };
  drawFound();
  try { mine.projects = (await post("/api/get/search", { family: $("family").value, text: $("words").value, order: mine.order })).projects; if (mine.projects.length === 1) project(mine.projects[0].id); } catch (x) { mine.error = x instanceof TypeError ? lostIt() : x.message; }
  if (found === mine) drawFound();
};
// nothing is asked on the internet before the first search; after it, another family or order is a search of its own
for (const s of ["family", "order"]) $(s).onchange = () => { if (found) $("search").requestSubmit(); };

// ---------------------------------------------------------------- the first start
/// The model to begin with: the first that fits well, by the size of the card, or else the first that runs at all.
function advice() {
  const small = shop.card > 0 && shop.card < 19;
  const order = small ? ["qwen4-3bit", "muse-3bit", "qwen4-4bit"] : ["qwen4-4bit", "muse-int4", "qwen4-3bit", "muse-3bit"];
  const by = level => order.map(id => (shop.offers || []).find(o => o.id === id)).find(o => o && o.fit === level);
  return by("good") || by("slow");
}
let checked = null; // what the setup check found
function drawSteps() {
  if (page !== "setup" || !shop) return;
  const can = models.filter(m => m.ok), step = (n, done, title, ...rest) => el("li", done ? "done" : "", el("span", "step-num", `${n}`), el("div", "", el("strong", "", title), ...rest.filter(x => x)));
  const bad = checked && checked.filter(c => c.state === "problem"), o = advice();
  const one = step(1, bad && !bad.length, "Your PC", el("p", "dim", !checked ? "Checking ..." : bad.length ? `${bad.map(c => c.name).join(", ")}: see below what to do.` : "Everything that Pyroclast needs is there."));
  const two = step(2, can.length > 0, "A model", can.length ? el("p", "dim", can.length === 1 ? "One model is on this PC." : `${can.length} models are on this PC.`)
    : jobs.length ? el("div", "jobs") : o ? el("div", "", el("p", "dim", "This one suits your PC:"), offer(o, "step " + o.id)) : el("p", "off", "None of the models that Pyroclast knows fits this PC."),
    can.length || jobs.length ? null : (() => { const a = el("a", "", "Look for another one"); a.href = "#get"; return el("p", "", a); })());
  const ready = state && state.engine === "ready", m = can.find(m => jobs.some(j => j.model === m.id)) || can[0];
  const three = step(3, ready, "Start it",
    ready ? el("p", "dim", `${nameNow()} is running.`)
    : running() ? el("p", "dim", "It is loading.")
    : m ? el("div", "step-start", el("p", "dim step-model", plain(m)), el("p", "buttons", button("Start model", "main small", e => act(e.target, async () => { await post("/api/start", { id: m.id }); location.hash = "#status"; })), can.length > 1 ? button("Choose another", "small ghost", () => { location.hash = "#models"; }) : null))
    : el("p", "dim", "As soon as a model is there."));
  $("steps").replaceChildren(one, two, three);
  drawJobs();
}
// Without a model there is nothing to see on the first page: begin with the steps.
(async () => {
  if (location.hash) return;
  do { await loadModels(); clearTimeout(waiting); if (scanning || !state) await new Promise(r => setTimeout(r, 200)); } while (scanning || !state);
  if (!models.some(m => m.ok) && !location.hash && state.engine === "none") location.hash = "#setup";
})();
