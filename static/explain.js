/* Interactive figures for the SPIRO project page.
   All numbers come from the released Qwen2.5-VL-3B reward probes (the demo-data block in index.html);
   reward() and matched() reproduce grpo_reward.combine_reward_two_head and prefix_matched_rewards. */
{
const D = JSON.parse(document.getElementById("demo-data").textContent);
const DEFAULT = { tau: D.shape.tau, theta: D.shape.theta, lam: D.shape.lambda, taur: D.shape.tau_r };
const P = Object.assign({}, DEFAULT);
const CAPS = { base: D.paper.base, spiro: D.paper.spiro };
const NAME = { base: "base model", spiro: "SPIRO" };
const RGB = { claim: "46,107,154", object: "212,161,47", hal: "165,70,58" };
const $ = (s, el) => (el || document).querySelector(s);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const f2 = x => x.toFixed(2), f3 = x => (x < 0 ? "−" : "") + Math.abs(x).toFixed(3);
const sgn = x => (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(3);
const list = a => a.length < 2 ? a.join("") : a.slice(0, -1).join(", ") + " and " + a[a.length - 1];
const q = s => "“" + esc(s) + "”";

/* ---------------- the reward ---------------- */
function parts(g) {
  const gate = Math.max(0, g.p_c - P.tau);
  const obj = gate * (P.theta - g.p_o);
  const hal = -P.lam * Math.max(0, g.p_h - P.taur);
  return { gate, obj, hal, net: obj + hal };
}
function reward(groups, m) {
  let r = 0;
  const n = Math.min(m === undefined ? groups.length : m, groups.length);
  for (let i = 0; i < n; i++) r += parts(groups[i]).net;
  return r;
}
function matched(caps) {
  const n = caps.map(c => c.groups.length);
  return caps.map((c, j) => {
    const m = Math.min(n[j], Math.max(...n.filter((_, i) => i !== j)));
    const C = n.map((_, i) => i).filter(i => i !== j && n[i] >= m);
    const mine = reward(c.groups, m), rivals = C.map(i => reward(caps[i].groups, m));
    return { m, C, mine, rivals, r: mine - rivals.reduce((a, b) => a + b, 0) / rivals.length };
  });
}
window.SPIRO_DEMO = { D, P, reward, matched };   // used by the page's self-check

/* ---------------- shared pieces ---------------- */
function spans(entry, style) {
  const out = [];
  entry.groups.forEach((g, i) => {
    const toks = entry.pieces.slice(g.tokens[0], g.tokens[1]);
    const lead = toks[0].match(/^\s*/)[0];
    toks[0] = toks[0].slice(lead.length);
    const s = style(g, i);
    out.push(esc(lead) + `<span class="sp ${s.cls || ""}" data-i="${i}" tabindex="0" role="button"${s.css ? ` style="${s.css}"` : ""}>` +
      toks.map(t => `<span class="tok">${esc(t)}</span>`).join("") + "</span>");
  });
  const last = entry.groups.length ? entry.groups[entry.groups.length - 1].tokens[1] : 0;
  const tail = entry.pieces.slice(last).join("");
  if (tail.trim()) out.push(` <span class="tail" title="Fewer than five tokens: not a complete span, not scored">${esc(tail.trim())}</span>`);
  return out.join("");
}
function onSpan(root, fn) {
  root.addEventListener("click", e => { const c = e.target.closest(".sp"); if (c) fn(+c.dataset.i); });
  root.addEventListener("keydown", e => {
    const c = e.target.closest(".sp");
    if (c && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); fn(+c.dataset.i); }
  });
}
function toggle(root, fn) {
  root.addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b) return;
    root.querySelectorAll("button").forEach(x => x.setAttribute("aria-pressed", x === b));
    fn(b.dataset.v);
  });
}
const sq = (css, label) => `<span><i class="sq" style="${css}"></i>${label}</span>`;
const ul = (c, label) => `<span><i class="ul" style="border-color:rgb(${RGB[c]})"></i>${label}</span>`;

/* ---------------- 1. probe training ---------------- */
{
  const S = { cap: "base", head: "spans", show: "label", sel: null };
  const box = $("#probe-text"), ex = $("#probe-explain"), lg = $("#probe-legend"), det = $("#probe-detail");
  const showBox = $("#probe-show");
  const KEY = { claim: "p_c", object: "p_o", hal: "p_h" };
  const NAMES = { claim: "Claim", object: "Object", hal: "Hallucination" };

  function style(g, i) {
    const h = S.head;
    if (h === "spans") return { cls: i % 2 ? "alt2" : "alt" };
    const c = RGB[h];
    if (S.show === "probe") return { css: `background:rgba(${c},${(0.06 + 0.6 * g[KEY[h]]).toFixed(3)})` };
    if (h === "claim") return g.claim ? { css: `background:rgba(${c},.28)` } : g.repeat ? { cls: "under", css: `--c:rgb(${c})` } : {};
    if (h === "object") return g.object === 1 ? { css: `background:rgba(${c},.4)` } : g.object === 0 ? { cls: "under", css: `--c:rgb(${c})` } : { cls: "faint" };
    return g.halluc ? { css: `background:rgba(${c},.28)` } : {};
  }
  function render() {
    const e = CAPS[S.cap], G = e.groups, h = S.head;
    box.className = "caption view-" + h;
    box.innerHTML = spans(e, style);
    if (S.sel !== null) { const s = box.querySelector(`.sp[data-i="${S.sel}"]`); if (s) s.classList.add("sel"); }
    showBox.style.visibility = h === "spans" ? "hidden" : "visible";

    const ntok = e.pieces.length, tail = ntok - G.length * 5;
    const firsts = G.filter(g => g.claim), reps = G.filter(g => g.repeat);
    const named = firsts.flatMap(g => g.novel);
    const absent = named.filter(c => !D.gt_objects.includes(c)), present = named.filter(c => D.gt_objects.includes(c));
    const probeNote = S.show === "probe" ? ` Shading now shows the probe's output instead of the label.` : "";
    if (h === "spans") {
      ex.innerHTML = `<b>${ntok} tokens, ${G.length} spans.</b> Each span becomes one vector: the mean hidden state of its five tokens at layer ${D.probe.layer} of ${D.probe.n_layers}` +
        (tail ? ` (the last ${tail} token${tail > 1 ? "s are" : " is"} not a full span and ${tail > 1 ? "are" : "is"} not scored)` : "") +
        `. Pick a head to see what it is trained to predict; click a span for details.`;
      lg.innerHTML = sq("background:#eceff3", "") + sq("background:#f7f2e7", "consecutive spans; thin lines separate tokens");
    } else if (h === "claim") {
      ex.innerHTML = `<b>Claim probe p<sub>c</sub>.</b> Label 1 when a span names a COCO object for the first time${named.length ? ` (here: ${list(named.map(q))})` : ""}. Naming an object again is labelled 0.` + probeNote;
      lg.innerHTML = S.show === "label" ? sq(`background:rgba(${RGB.claim},.28)`, "label 1: first mention") + ul("claim", "label 0: names an object again") : grad("claim");
    } else if (h === "object") {
      ex.innerHTML = `<b>Object probe p<sub>o</sub>.</b> Trained only on first mentions: label 1 if the object is <b>absent</b> from the COCO annotation, 0 if present. ` +
        (named.length ? `Here ${present.length ? list(present.map(q)) + (present.length > 1 ? " are" : " is") + " present" : ""}${present.length && absent.length ? " and " : ""}${absent.length ? list(absent.map(q)) + (absent.length > 1 ? " are" : " is") + " absent" : ""}.` : "") + probeNote;
      lg.innerHTML = S.show === "label" ? sq(`background:rgba(${RGB.object},.4)`, "label 1: object absent") + ul("object", "label 0: object present") + `<span style="color:rgba(0,0,0,.42)">grey text: not a training example</span>` : grad("object");
    } else {
      const k = G.filter(g => g.halluc).length;
      ex.innerHTML = `<b>Hallucination probe p<sub>h</sub>.</b> Label 1 when a span overlaps text the judge flagged as wrong (object, attribute, count or relation). ` +
        (k ? "" : `Nothing in this caption is flagged. `) +
        `Training uses GPT-5.1's flags; here, the errors marked in the paper's example.` + probeNote;
      lg.innerHTML = S.show === "label" ? sq(`background:rgba(${RGB.hal},.28)`, "label 1: overlaps a flagged error") : grad("hal");
    }
    detail();
  }
  function grad(c) { return `<span><i class="sq" style="width:70px;background:linear-gradient(to right,rgba(${RGB[c]},.06),rgba(${RGB[c]},.66))"></i>probe output from 0 to 1</span>`; }
  function detail() {
    const e = CAPS[S.cap];
    if (S.sel === null || S.sel >= e.groups.length) { det.innerHTML = `<p class="small" style="color:rgba(0,0,0,.6)">Click a span in the caption to see its tokens, its three labels and the three probe outputs.</p>`; return; }
    const g = e.groups[S.sel], toks = e.pieces.slice(g.tokens[0], g.tokens[1]);
    const cat = g.categories.map(c => "“" + c + "”");
    const why = {
      claim: g.claim ? `1: first mention of ${list(g.novel.map(c => "“" + c + "”"))}` : g.repeat ? `0: names ${list(cat)} again` : "0: names no COCO category",
      object: g.object === -1 ? "not trained on (not a first mention)" : g.object === 1 ? `1: ${list(g.novel.filter(c => !D.gt_objects.includes(c)))} not in the annotation` : `0: ${list(g.novel)} in the annotation`,
      hal: g.halluc === null ? "no judge labels" : g.halluc ? "1: overlaps a flagged error" : "0",
    };
    det.innerHTML = `<h4>Span ${S.sel + 1} of ${e.groups.length} (tokens ${g.tokens[0] + 1}–${g.tokens[1]})</h4>
      <div class="toks">${toks.map(t => `<span>${esc(t)}</span>`).join("")}</div>
      <table class="dt"><thead><tr><th>Head</th><th>Training label</th><th style="text-align:right">Probe output</th></tr></thead><tbody>
      ${Object.keys(KEY).map(k => `<tr><td><i class="dot" style="background:rgb(${RGB[k]})"></i>${NAMES[k]}</td><td>${esc(why[k])}</td>
        <td class="num"><span class="bar"><i style="width:${g[KEY[k]] * 100}%;background:rgb(${RGB[k]})"></i></span>${f2(g[KEY[k]])}</td></tr>`).join("")}
      </tbody></table>`;
  }
  toggle($("#probe-cap"), v => { S.cap = v; S.sel = null; render(); });
  toggle($("#probe-head"), v => { S.head = v; render(); });
  toggle(showBox, v => { S.show = v; render(); });
  onSpan(box, i => { S.sel = i; render(); });
  S.sel = CAPS.base.groups.findIndex(g => g.claim && g.object === 1);
  if (S.sel < 0) S.sel = null;
  render();
}

/* ---------------- 2. reward explorer ---------------- */
const listeners = [];
{
  const S = { cap: "base", hover: null, play: null, upto: null };
  const fig = $("#reward-fig"), tip = $("#reward-tip"), box = $("#reward-text");
  const ids = ["tau", "theta", "lam", "taur"];
  const setSlider = k => {
    const inp = $("#s-" + k);
    inp.value = P[k]; $("#o-" + k).textContent = f2(P[k]);
    inp.style.setProperty("--pct", (100 * (P[k] - inp.min) / (inp.max - inp.min)) + "%");
  };
  ids.forEach(k => {
    setSlider(k);
    $("#s-" + k).addEventListener("input", e => { P[k] = +e.target.value; setSlider(k); update(); });
  });
  $("#reward-reset").addEventListener("click", () => { Object.assign(P, DEFAULT); ids.forEach(setSlider); update(); });
  toggle($("#reward-cap"), v => { S.cap = v; S.hover = null; stop(); draw(); text(); });

  function scale() {
    let lo = 0, hi = 0;
    for (const e of Object.values(CAPS)) for (const g of e.groups) {
      const p = parts(g);
      hi = Math.max(hi, p.obj); lo = Math.min(lo, Math.min(p.obj, 0) + p.hal);
    }
    const span = Math.max(hi - lo, 1e-3);
    const step = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1].find(s => span / s <= 5) || 1;
    return { lo: Math.floor(lo / step - 1e-9) * step || 0, hi: Math.max(Math.ceil(hi / step - 1e-9) * step, step), step };
  }
  function draw() {
    const e = CAPS[S.cap], G = e.groups, W = fig.clientWidth, H = fig.clientHeight;
    if (W < 120 || H < 80) return;
    const M = { l: 44, r: 4, t: 8, b: 24 }, sc = scale();
    const y = v => M.t + (sc.hi - v) / (sc.hi - sc.lo) * (H - M.t - M.b);
    const band = (W - M.l - M.r) / G.length, bw = Math.max(1, band - 2);
    let s = "";
    for (let v = sc.lo; v <= sc.hi + 1e-9; v += sc.step) {
      const yy = y(v).toFixed(1), z = Math.abs(v) < 1e-9;
      s += `<line x1="${M.l}" x2="${W - M.r}" y1="${yy}" y2="${yy}" stroke="${z ? "rgba(0,0,0,.45)" : "rgba(0,0,0,.08)"}" stroke-width="1"/>`;
      s += `<text x="${M.l - 6}" y="${yy}" dy="4" text-anchor="end">${z ? "0" : (v < 0 ? "−" : "+") + Math.abs(v).toFixed(sc.step < 0.01 ? 3 : 2)}</text>`;
    }
    const every = band < 11 ? 10 : 5;
    G.forEach((g, i) => {
      const p = parts(g), x = M.l + i * band + 1, dim = S.upto !== null && i > S.upto ? ' opacity=".2"' : "";
      const r = (a, b, c) => Math.abs(y(a) - y(b)) < 0.5 ? "" :
        `<rect x="${x.toFixed(1)}" width="${bw.toFixed(1)}" y="${Math.min(y(a), y(b)).toFixed(1)}" height="${Math.abs(y(a) - y(b)).toFixed(1)}" fill="rgb(${RGB[c]})"${dim}/>`;
      if (p.obj !== 0) s += r(0, p.obj, "object");
      const base = Math.min(p.obj, 0);
      if (p.hal < 0) s += r(base, base + p.hal, "hal");
      if ((i + 1) % every === 0 || i === 0) s += `<text x="${(x + bw / 2).toFixed(1)}" y="${H - 6}" text-anchor="middle">${i + 1}</text>`;
      if (i === S.hover || i === S.upto) s += `<rect x="${x - 1}" width="${bw + 2}" y="${M.t}" height="${H - M.t - M.b}" fill="rgba(0,0,0,.05)" stroke="rgba(0,0,0,.6)" stroke-width="1"/>`;
      s += `<rect class="hit" data-i="${i}" x="${M.l + i * band}" width="${band}" y="0" height="${H}" fill="transparent"/>`;
    });
    fig.querySelector("svg").innerHTML = s;
  }
  function text() {
    const e = CAPS[S.cap], G = e.groups;
    let mx = 1e-9;
    G.forEach(g => { mx = Math.max(mx, Math.abs(parts(g).net)); });
    box.innerHTML = spans(e, (g, i) => {
      const p = parts(g), a = (0.15 + 0.5 * Math.abs(p.net) / mx).toFixed(3);
      const css = Math.abs(p.net) < 5e-4 ? "" : `background:rgba(${p.net > 0 ? RGB.object : RGB.hal},${a})`;
      const cls = (i === S.hover || i === S.upto ? "sel " : "") + (S.upto !== null && i > S.upto ? "faint" : "");
      return { cls, css };
    });
    const upto = S.upto === null ? G.length : S.upto + 1;
    let obj = 0, hal = 0, add = 0, sub = 0, risky = 0;
    G.slice(0, upto).forEach(g => { const p = parts(g); obj += p.obj; hal += p.hal; if (p.gate > 0) (p.obj >= 0 ? add++ : sub++); if (p.hal < 0) risky++; });
    $("#t-obj").textContent = sgn(obj); $("#t-hal").textContent = sgn(hal); $("#t-R").textContent = sgn(obj + hal);
    $("#t-label").textContent = S.upto === null ? `R(y), ${NAME[S.cap]} caption` : `R(y), spans 1–${upto} so far`;
    $("#reward-explain").innerHTML = `${add + sub} span${add + sub === 1 ? "" : "s"} pass τ: ${add} raise R, ${sub} lower it. ${risky} pay${risky === 1 ? "s" : ""} the hallucination cost.`;
    const rb = reward(CAPS.base.groups), rs = reward(CAPS.spiro.groups);
    $("#reward-compare").innerHTML = `Base model caption <b>${f3(rb)}</b> · SPIRO caption <b>${f3(rs)}</b>`;
  }
  function showTip(i, x) {
    if (i === null) { tip.style.display = "none"; return; }
    const g = CAPS[S.cap].groups[i], p = parts(g);
    tip.innerHTML = `Span ${i + 1}: “${esc(g.text)}”<br>p<sub>c</sub> ${f2(g.p_c)} · p<sub>o</sub> ${f2(g.p_o)} · p<sub>h</sub> ${f2(g.p_h)}<br>object term ${sgn(p.obj)} · hallucination term ${sgn(p.hal)}`;
    tip.style.display = "block";
    const w = tip.offsetWidth, W = fig.clientWidth;
    tip.style.left = Math.max(0, Math.min(W - w, x - w / 2)) + "px"; tip.style.top = "-6px"; tip.style.transform = "translateY(-100%)";
  }
  function hover(i, x) { if (S.hover === i) return; S.hover = i; draw(); text(); showTip(i, x); }
  fig.addEventListener("pointermove", e => {
    const h = e.target.closest(".hit"), r = fig.getBoundingClientRect();
    hover(h ? +h.dataset.i : null, e.clientX - r.left);
  });
  fig.addEventListener("pointerleave", () => hover(null));
  onSpan(box, i => { const r = fig.querySelector(`.hit[data-i="${i}"]`); hover(i, r ? +r.getAttribute("x") + +r.getAttribute("width") / 2 : 0); });

  const playBtn = $("#reward-play");
  function stop() { clearInterval(S.play); S.play = null; S.upto = null; playBtn.textContent = "Add up span by span"; }
  playBtn.addEventListener("click", () => {
    if (S.play) { stop(); draw(); text(); return; }
    S.upto = 0; S.hover = null; showTip(null); playBtn.textContent = "Stop";
    draw(); text();
    S.play = setInterval(() => {
      if (S.upto >= CAPS[S.cap].groups.length - 1) { stop(); playBtn.textContent = "Play again"; draw(); text(); return; }
      S.upto++; draw(); text();
    }, 420);
  });
  function update() { draw(); text(); listeners.forEach(f => f()); }
  const ro = new ResizeObserver(draw); ro.observe(fig);
  text();
}

/* ---------------- 3. length-matched GRPO ---------------- */
{
  const caps = D.samples, n = caps.map(c => c.groups.length), maxN = Math.max(...n);
  const rows = $("#grpo-rows"), calc = $("#grpo-calc");
  let sel = n.indexOf(Math.min(...n));
  rows.innerHTML = caps.map((c, i) => `<button type="button" class="grow" data-i="${i}" aria-label="Sampled caption ${i + 1}">
    <span class="id">y<sub>${i + 1}</sub></span><span class="cells" style="grid-template-columns:repeat(${maxN},minmax(0,1fr))">${c.groups.map(() => "<i></i>").join("")}<span class="line"></span></span>
    <span class="v v1"></span><span class="v v2"></span></button>`).join("");
  rows.addEventListener("click", e => { const b = e.target.closest(".grow"); if (b) { sel = +b.dataset.i; render(); } });

  function render() {
    const M = matched(caps), cur = M[sel];
    let mx = 1e-9;
    caps.forEach(c => c.groups.forEach(g => { mx = Math.max(mx, Math.abs(parts(g).net)); }));
    rows.querySelectorAll(".grow").forEach((row, i) => {
      const inC = cur.C.includes(i) || i === sel;
      row.classList.toggle("sel", i === sel); row.classList.toggle("out", !inC);
      row.setAttribute("aria-pressed", i === sel);
      row.querySelectorAll(".cells i").forEach((cell, k) => {
        const v = parts(caps[i].groups[k]).net, a = (0.3 + 0.7 * Math.abs(v) / mx).toFixed(3);
        cell.style.background = Math.abs(v) < 5e-4 ? "" : `rgba(${v > 0 ? RGB.object : RGB.hal},${a})`;
        cell.classList.toggle("cut", k >= cur.m);
        cell.title = `y${i + 1}, span ${k + 1}: ${caps[i].groups[k].text}`;
      });
      row.querySelector(".line").style.left = `calc(${(cur.m / maxN) * 100}% - 1px)`;
      row.querySelector(".v1").textContent = inC ? f3(reward(caps[i].groups, cur.m)) : `n = ${n[i]}`;
      row.querySelector(".v2").textContent = sgn(M[i].r);
    });
    const longest = Math.max(...n.filter((_, i) => i !== sel));
    const left = n.map((_, i) => i).filter(i => i !== sel && !cur.C.includes(i));
    const mean = cur.rivals.reduce((a, b) => a + b, 0) / cur.rivals.length;
    const c = caps[sel];
    const cutTok = c.groups[cur.m - 1].tokens[1];
    const cutAt = cur.m < c.groups.length ? c.text.length - c.pieces.slice(cutTok).join("").length : c.text.length;
    calc.innerHTML = `<b>y<sub>${sel + 1}</sub></b> has n = ${n[sel]} spans and the longest other caption has ${longest}, so m = min(${n[sel]}, ${longest}) = <b>${cur.m}</b>.
      ${left.length ? `${list(left.map(i => `y<sub>${i + 1}</sub>`))} ${left.length > 1 ? "are" : "is"} shorter than ${cur.m} spans and left out; the other ${cur.C.length}` : `All ${cur.C.length} other captions`} are cut to ${cur.m} spans.
      <div class="eq">r<sub>${sel + 1}</sub> = ${f3(cur.mine)} − ${f3(mean)} = <b>${sgn(cur.r)}</b></div>
      <div class="text">${esc(c.text.slice(0, cutAt))}<span class="gone">${esc(c.text.slice(cutAt))}</span>${c.hit_limit ? ' <span class="gone">[200-token limit]</span>' : ""}</div>`;
  }
  listeners.push(render);
  render();
}
}
