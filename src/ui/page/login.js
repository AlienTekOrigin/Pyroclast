"use strict";
// Asks for the key of `pyroclast serve --ui`, if it has one. For the right one the server sets a cookie, which no script can read, and shows the page itself.
const $ = id => document.getElementById(id);
$("where").textContent = location.host;

/// The banner of the page itself as it is at rest, without its flicker: the same dots in the same places (`lay` and `glow` in ui.js).
function embers() {
  const f = $("field"), c = f.getContext("2d"), w = f.clientWidth, h = f.clientHeight, k = devicePixelRatio || 1, colours = getComputedStyle(document.documentElement);
  f.width = w * k; f.height = h * k; c.scale(k, k);
  const from = document.querySelector(".logo").getBoundingClientRect().right - f.getBoundingClientRect().left + 24;
  let seed = 7;
  const random = () => (seed = seed * 16807 % 2147483647) / 2147483647;
  for (let y = 6; y < h; y += 13) for (let x = from; x < w - 4; x += 13) {
    const heat = (x - from) / Math.max(1, w - from) * .62 + y / h * .2 + (random() + random() + random() - 1.5) * .32 - .08;
    random(); random(); // the page takes two more for each dot, for the flicker
    c.fillStyle = colours.getPropertyValue(heat < .62 ? "--ash" : heat < .76 ? "--rust" : heat < .92 ? "--ember" : "--flame");
    c.beginPath(); c.arc(x, y, 3.2, 0, 7); c.fill();
  }
}
embers();
addEventListener("resize", embers);

$("login").onsubmit = async e => {
  e.preventDefault();
  $("enter").disabled = true; $("enter").textContent = "Checking"; $("wrong").hidden = true;
  let why;
  try {
    const r = await fetch("/api/login", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ key: $("key").value.trim() }) });
    if (r.ok) { location.reload(); return; } // with the part behind the #, so on the page that was wanted
    why = (await r.json().catch(() => ({}))).error || `It did not work (${r.status}).`;
  } catch (x) { why = "Pyroclast does not answer. Was it stopped, or is there no connection to it?"; }
  $("enter").disabled = false; $("enter").textContent = "Log in";
  $("wrong").textContent = why; $("wrong").hidden = false;
  $("key").select();
};
