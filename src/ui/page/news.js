"use strict";
// New versions: the line beside the version number, the window that says what is new, and the panel on the Setup page. The notes come from GitHub
// and only ever become text and elements (`blocks` in chat.js), never HTML.
let releases = null, updating = false, anyway = false;

async function loadNews() { try { releases = await get("/api/news"); } catch (e) { return; } drawNews(); }
/// Called with every new state. The line stands where nothing else does, so nothing moves when it appears.
function drawNotice(s) {
  const b = $("news-open");
  show(b, !!s.news);
  if (s.news) { put(b, `${s.news} is out`); b.title = "What is new, and how to get it"; }
  if (anyway && !busyNow()) { anyway = false; drawNews(); }
}
const busyNow = () => !!state && state.engine === "ready" && (state.active > 0 || state.doing !== "idle");
/// Changes what belongs to this PC; on another device the page may only read it.
const mayChange = () => !state || !state.served || atHome;

function drawNews() {
  const r = releases;
  if (!r) return;
  // the panel on the Setup page
  put($("news-state"), r.latest ? `Pyroclast ${r.latest} is out` : r.asked != null ? `Pyroclast ${r.current} is the newest version` : `Pyroclast ${r.current}`);
  put($("news-when"), [r.latest ? `You have ${r.current}.` : "", r.asked == null ? "" : r.asked < 90 ? "Checked just now." : r.asked < 5400 ? `Checked ${Math.round(r.asked / 60)} minutes ago.` : `Checked ${Math.round(r.asked / 3600)} hours ago.`].filter(x => x).join(" "));
  show($("news-show"), !!r.latest);
  $("news-on").checked = r.on;
  $("news-on").disabled = !mayChange();
  show($("news-back"), !!r.before && !r.work);
  if (r.before) put($("news-back-go"), `Go back to ${r.before}`);
  // the window
  const working = !!r.work;
  put($("news-title"), r.latest ? `Pyroclast ${r.latest} is out` : `Pyroclast ${r.current}`);
  put($("news-have"), `You have ${r.current}.${r.list.length > 1 ? ` These ${r.list.length} versions came after it.` : ""}`);
  const key = r.list.map(x => x.version).join(" ");
  if ($("news-list").dataset.key !== key) {
    $("news-list").dataset.key = key;
    $("news-list").replaceChildren(...r.list.map(x => el("section", "", el("h3", "", x.version, el("span", "", x.date)), ...blocks(x.notes).map(b => b.make()))));
  }
  show($("news-list"), r.list.length > 0);
  show($("news-command"), !!r.command && !!r.latest); put($("news-command").firstElementChild, r.command);
  const runs = state && state.own && (state.engine === "ready" || state.engine === "loading");
  const how = !r.latest ? "" : r.words || (r.command ? "To update, run this in the folder or terminal you start Pyroclast from:" : anyway ? "An answer is being written right now. Updating cuts it off." : `${size(r.list[0].bytes)} to download. ${runs ? "The model stops and then starts again by itself. " : ""}Your models, chats and settings stay.`);
  show($("news-how"), !!how && !working); put($("news-how"), how);
  show($("news-work"), working);
  fillBar($("news-work").firstElementChild, r.part ?? (working ? 1 : 0));
  put($("news-work-text"), !working ? "" : r.part != null ? `${r.work}, ${Math.round(100 * r.part)}%` : updating && r.work === "Starting again" ? "Pyroclast starts again. This page comes back by itself." : `${r.work} …`);
  show($("news-failed"), !!r.failed && !working); put($("news-failed"), r.failed ? `It did not work, and nothing was changed: ${r.failed}` : "");
  show($("news-go"), r.button && !!r.latest); $("news-go").disabled = working; put($("news-go"), anyway ? "Update anyway" : "Update now");
  show($("news-quiet"), !!r.latest && !working && mayChange());
  $("news-close").disabled = working;
}

async function openNews() { anyway = false; await loadNews(); if (releases && !$("news-dialog").open) $("news-dialog").showModal(); }
async function choose(what, said) {
  try { await post("/api/news/choose", what); } catch (e) { complain(e.message); return loadNews(); }
  if (said) { $("news-dialog").close(); toast(said); }
  await loadNews(); await look();
}
/// Starts it and follows it until the page of the new version is there: `look` loads that anew.
async function install(body) {
  if (!anyway && busyNow()) { anyway = true; return drawNews(); }
  anyway = false;
  try { await post("/api/news/install", body); } catch (e) { complain(e.message); return loadNews(); }
  updating = true;
  if (!$("news-dialog").open) $("news-dialog").showModal();
  while (updating) {
    await loadNews();
    if (releases.failed && !releases.work) { updating = false; drawNews(); }
    await new Promise(r => setTimeout(r, 500));
  }
}
$("news-open").onclick = $("news-show").onclick = openNews;
$("news-close").onclick = () => $("news-dialog").close();
$("news-dialog").oncancel = e => { if (updating) e.preventDefault(); };
$("news-later").onclick = () => choose({ later: true }, "You will hear of it in a week");
$("news-skip").onclick = () => choose({ skip: releases.latest }, `${releases.latest} is skipped. You will hear of the one after it`);
$("news-never").onclick = () => choose({ on: false }, "You will hear of no new versions. The Setup page turns it on again");
$("news-on").onchange = () => choose({ on: $("news-on").checked });
$("news-ask").onclick = () => act($("news-ask"), async () => { await post("/api/news/choose", { ask: true }); await loadNews(); });
$("news-copy").onclick = async () => { if (await copyText(releases.command)) toast("Command copied"); };
$("news-go").onclick = () => install({ version: releases.latest });
$("news-back-go").onclick = () => install({ version: releases.before, back: true });
