{
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));

/* ---- copy buttons ---- */
function fallbackCopy(text) {
  const ta = document.createElement("textarea");
  ta.value = text; ta.style.position = "fixed"; ta.style.opacity = "0";
  document.body.appendChild(ta); ta.select();
  let ok = false;
  try { ok = document.execCommand("copy"); } catch (e) { ok = false; }
  ta.remove();
  return ok;
}
document.addEventListener("click", async (ev) => {
  const btn = ev.target.closest("[data-copy]");
  if (btn) {
    const box = btn.closest(".cb, .ca");
    const text = box ? box.querySelector("textarea.src").value : "";
    let ok = false;
    try { await navigator.clipboard.writeText(text); ok = true; } catch (e) { ok = fallbackCopy(text); }
    const label = btn.querySelector("span");
    const old = label.textContent;
    label.textContent = ok ? "Copied" : "Select and copy";
    btn.classList.toggle("done", ok);
    if (!ok && box) { box.dataset.view = "plain"; syncSeg(box); }
    setTimeout(() => { label.textContent = old; btn.classList.remove("done"); }, 1600);
    return;
  }
  const vb = ev.target.closest("[data-view-btn]");
  if (vb) {
    const box = vb.closest(".ca");
    box.dataset.view = vb.dataset.viewBtn;
    syncSeg(box);
  }
});
function syncSeg(box) {
  $$("[data-view-btn]", box).forEach(b => b.classList.toggle("on", b.dataset.viewBtn === box.dataset.view));
}

/* ---- sidebar drawer ---- */
const side = $("#side"), scrim = $("#scrim"), menuBtn = $("#menuBtn");
function setDrawer(open) {
  side.classList.toggle("open", open); scrim.classList.toggle("open", open);
  menuBtn.setAttribute("aria-expanded", String(open));
}
menuBtn.addEventListener("click", () => setDrawer(!side.classList.contains("open")));
scrim.addEventListener("click", () => setDrawer(false));
side.addEventListener("click", (e) => { if (e.target.closest("a") && window.innerWidth < 1180) setDrawer(false); });

/* ---- search ---- */
const q = $("#q"), results = $("#results");
const norm = (s) => s.toLowerCase().normalize("NFKD").replace(/[̀-ͯ]/g, "");
const IDX = SEARCH.map(e => ({ ...e, n: norm(e.t), x: norm(e.x || "") }));
const KIND = { syn: "Syntax", ex: "Example", gl: "Glossary", sec: "Section" };
let sel = 0, shown = [];
function score(e, terms) {
  let s = 0;
  for (const t of terms) {
    const i = e.n.indexOf(t);
    if (i < 0) { if (e.x.includes(t)) s += 1; else return -1; }
    else s += (i === 0 ? 6 : 3) + (e.n.startsWith("pyo." + t) ? 4 : 0);
  }
  if (e.k === "syn") s += 2;
  return s - e.n.length / 200;
}
function render() {
  const v = norm(q.value.trim());
  if (!v) { results.classList.remove("open"); return; }
  const terms = v.split(/\s+/).filter(Boolean);
  shown = IDX.map(e => [score(e, terms), e]).filter(a => a[0] >= 0).sort((a, b) => b[0] - a[0]).slice(0, 14).map(a => a[1]);
  sel = 0;
  results.innerHTML = "";
  if (!shown.length) {
    const d = document.createElement("div"); d.className = "none"; d.textContent = "No matches. Try a component name such as Var, Suffix or Piecewise.";
    results.appendChild(d);
  }
  shown.forEach((e, i) => {
    const a = document.createElement("a");
    a.href = "#" + e.id; a.setAttribute("role", "option"); a.setAttribute("aria-selected", i === 0 ? "true" : "false");
    const k = document.createElement("span"); k.className = "rk"; k.textContent = KIND[e.k] || e.s.split(" ")[0];
    const t = document.createElement("span"); t.className = "rt"; t.textContent = e.t;
    const s = document.createElement("span"); s.className = "rs"; s.textContent = e.s;
    a.append(k, t, s);
    a.addEventListener("click", () => { results.classList.remove("open"); q.blur(); });
    results.appendChild(a);
  });
  results.classList.add("open");
}
q.addEventListener("input", render);
q.addEventListener("focus", () => { if (q.value.trim()) render(); });
q.addEventListener("keydown", (e) => {
  const items = $$("a", results);
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    e.preventDefault();
    if (!items.length) return;
    sel = (sel + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length;
    items.forEach((a, i) => a.setAttribute("aria-selected", i === sel ? "true" : "false"));
    items[sel].scrollIntoView({ block: "nearest" });
  } else if (e.key === "Enter" && items[sel]) {
    e.preventDefault(); location.hash = items[sel].getAttribute("href"); results.classList.remove("open"); q.blur();
  } else if (e.key === "Escape") { results.classList.remove("open"); q.blur(); }
});
document.addEventListener("click", (e) => { if (!e.target.closest(".search")) results.classList.remove("open"); });
document.addEventListener("keydown", (e) => {
  if (e.key === "/" && document.activeElement !== q && !/input|textarea/i.test(document.activeElement.tagName)) { e.preventDefault(); q.focus(); }
});

/* ---- scrollspy: active nav link + running head ---- */
const navLinks = new Map($$("[data-nav]").map(a => [a.dataset.nav, a]));
const runhead = $("#runhead");
const units = $$(".unit, .cover-wrap");
let current = null;
function setActive(el) {
  if (!el || el === current) return;
  current = el;
  runhead.textContent = el.dataset.title || "";
  navLinks.forEach(a => a.classList.remove("active"));
  const a = navLinks.get(el.id);
  if (a) { a.classList.add("active"); if (side.scrollHeight > side.clientHeight) a.scrollIntoView({ block: "nearest" }); }
  try { if (el.id && !["cover", "back-cover"].includes(el.id)) localStorage.setItem("pyomoBookLast", el.id); } catch (e) {}
}
let ticking = false;
function spyNow() {
  ticking = false;
  const line = 70 + 24;
  let best = units[0];
  for (const u of units) { if (u.getBoundingClientRect().top <= line) best = u; else break; }
  setActive(best);
}
window.addEventListener("scroll", () => { if (!ticking) { ticking = true; requestAnimationFrame(spyNow); } }, { passive: true });
window.addEventListener("hashchange", () => setTimeout(spyNow, 60));
spyNow();

/* ---- back to top ---- */
const totop = $("#totop");
const topObs = new IntersectionObserver(([e]) => totop.classList.toggle("show", !e.isIntersecting), { rootMargin: "300px 0px 0px 0px" });
topObs.observe($("#cover"));
totop.addEventListener("click", () => window.scrollTo({ top: 0 }));

/* ---- continue reading ---- */
try {
  const last = localStorage.getItem("pyomoBookLast");
  const el = last && document.getElementById(last);
  if (el && !location.hash && last !== "contents" && last !== "title-page") {
    const box = $("#resume"), link = $("#resumeLink");
    link.textContent = el.dataset.title || last; link.href = "#" + last;
    box.hidden = false;
    link.addEventListener("click", () => { box.hidden = true; });
    $("#resumeX").addEventListener("click", () => { box.hidden = true; });
    setTimeout(() => { box.hidden = true; }, 12000);
  }
} catch (e) {}
}
