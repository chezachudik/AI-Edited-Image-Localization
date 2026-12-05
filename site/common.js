// Small helpers shared by the pages: number formatting, a hover tooltip and two SVG chart types.

const fmt = {
  pct: (v, d = 1) => (v * 100).toFixed(d) + "%",
  num: (v) => Number(v).toLocaleString("en-US"),
  f: (v, d = 3) => Number(v).toFixed(d),
};

const tip = (() => {
  const el = document.createElement("div");
  el.className = "tip";
  document.addEventListener("DOMContentLoaded", () => document.body.append(el));
  return {
    show(html, x, y) {
      el.innerHTML = html;
      el.style.display = "block";
      const r = el.getBoundingClientRect();
      el.style.left = Math.min(x + 14, innerWidth - r.width - 8) + "px";
      el.style.top = Math.max(8, y - r.height - 12) + "px";
    },
    hide() { el.style.display = "none"; },
  };
})();

const NS = "http://www.w3.org/2000/svg";
function svgEl(tag, attrs = {}, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.append(e);
  return e;
}

function niceTicks(lo, hi, n = 5) {
  const step = Math.pow(10, Math.floor(Math.log10((hi - lo) / n)));
  const s = [1, 2, 2.5, 5, 10].map((m) => m * step).find((m) => (hi - lo) / m <= n) || step * 10;
  const out = [];
  for (let v = Math.ceil(lo / s) * s; v <= hi + 1e-9; v += s) out.push(+v.toFixed(10));
  return out;
}

// Line chart. series: [{name, color, points: [[x, y], ...]}]. One y axis only.
function lineChart(host, { series, xLabel, yFmt = (v) => v, xFmt = (v) => v, yMin, yMax, height = 260, xTicks, labels = true }) {
  const W = 640, H = height, m = { l: 46, r: labels && series.length > 1 ? 96 : 16, t: 12, b: 34 };
  const xs = series.flatMap((s) => s.points.map((p) => p[0]));
  const ys = series.flatMap((s) => s.points.map((p) => p[1]));
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  const lo = yMin ?? Math.min(...ys), hi = yMax ?? Math.max(...ys);
  const pad = (hi - lo) * 0.06 || 0.01;
  const y0 = yMin ?? lo - pad, y1 = yMax ?? hi + pad;
  const X = (v) => m.l + ((v - x0) / (x1 - x0 || 1)) * (W - m.l - m.r);
  const Y = (v) => H - m.b - ((v - y0) / (y1 - y0)) * (H - m.t - m.b);
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img" });
  const g = svgEl("g", { class: "grid" }, svg), ax = svgEl("g", { class: "axis" }, svg);
  for (const t of niceTicks(y0, y1)) {
    svgEl("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t) }, g);
    svgEl("text", { x: m.l - 8, y: Y(t) + 4, "text-anchor": "end" }, ax).textContent = yFmt(t);
  }
  for (const t of xTicks || [...new Set(xs)]) svgEl("text", { x: X(t), y: H - m.b + 18, "text-anchor": "middle" }, ax).textContent = xFmt(t);
  if (xLabel) svgEl("text", { x: (m.l + W - m.r) / 2, y: H - 2, "text-anchor": "middle", class: "lbl" }, ax).textContent = xLabel;
  const labelYs = [];
  for (const s of series) {
    const d = s.points.map((p, i) => `${i ? "L" : "M"}${X(p[0])},${Y(p[1])}`).join("");
    svgEl("path", { d, fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
    for (const p of s.points) if (s.dots) svgEl("circle", { cx: X(p[0]), cy: Y(p[1]), r: 4.5, fill: s.color, stroke: "var(--surface)", "stroke-width": 2 }, svg);
    if (labels && series.length > 1 && series.length <= 4) {
      const last = s.points[s.points.length - 1];
      let ly = Y(last[1]) + 4;
      while (labelYs.some((u) => Math.abs(u - ly) < 13)) ly += 13;
      labelYs.push(ly);
      svgEl("text", { x: X(last[0]) + 8, y: ly, class: "lbl" }, svg).textContent = s.name;
    }
  }
  // hover: crosshair at the nearest x, values of every series in the tooltip
  const cross = svgEl("line", { y1: m.t, y2: H - m.b, stroke: "var(--ink-3)", "stroke-dasharray": "3 3", visibility: "hidden" }, svg);
  const hit = svgEl("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" }, svg);
  const uniq = [...new Set(xs)].sort((a, b) => a - b);
  hit.addEventListener("mousemove", (e) => {
    const r = svg.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * W;
    const xv = uniq.reduce((a, b) => (Math.abs(X(b) - px) < Math.abs(X(a) - px) ? b : a));
    cross.setAttribute("x1", X(xv)); cross.setAttribute("x2", X(xv)); cross.setAttribute("visibility", "visible");
    const rows = series.map((s) => [s, s.points.find((p) => p[0] === xv)]).filter(([, p]) => p)
      .map(([s, p]) => `<div><i style="display:inline-block;width:9px;height:9px;border-radius:2px;background:${s.color};margin-right:6px"></i>${s.name}: <b>${yFmt(p[1], true)}</b></div>`);
    tip.show(`<div style="opacity:.75;margin-bottom:3px">${xLabel || ""} ${xFmt(xv)}</div>${rows.join("")}`, e.clientX, e.clientY);
  });
  hit.addEventListener("mouseleave", () => { tip.hide(); cross.setAttribute("visibility", "hidden"); });
  host.replaceChildren(svg);
}

// Vertical bar chart. bars: [{label, value, note}]
function barChart(host, { bars, color = "var(--s1)", yFmt = (v) => v, height = 220, xLabel, width = 640 }) {
  const W = width, H = height, m = { l: 46, r: 10, t: 12, b: xLabel ? 40 : 26 };
  const hi = Math.max(...bars.map((b) => b.value)) * 1.08;
  const bw = (W - m.l - m.r) / bars.length;
  const Y = (v) => H - m.b - (v / hi) * (H - m.t - m.b);
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img" });
  const g = svgEl("g", { class: "grid" }, svg), ax = svgEl("g", { class: "axis" }, svg);
  for (const t of niceTicks(0, hi)) {
    svgEl("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t) }, g);
    svgEl("text", { x: m.l - 8, y: Y(t) + 4, "text-anchor": "end" }, ax).textContent = yFmt(t);
  }
  const every = Math.ceil(bars.length / 12);
  bars.forEach((b, i) => {
    const x = m.l + i * bw + 1, w = Math.max(1, bw - 2), y = Y(b.value), h = H - m.b - y;
    const r = Math.min(4, w / 2, h);
    svgEl("path", { d: `M${x},${H - m.b}V${y + r}q0,-${r} ${r},-${r}h${w - 2 * r}q${r},0 ${r},${r}V${H - m.b}Z`, fill: b.color || color }, svg);
    if (i % every === 0) svgEl("text", { x: x + w / 2, y: H - m.b + 16, "text-anchor": "middle" }, ax).textContent = b.label;
    const hit = svgEl("rect", { x: m.l + i * bw, y: m.t, width: bw, height: H - m.t - m.b, fill: "transparent" }, svg);
    hit.addEventListener("mousemove", (e) => tip.show(`${b.note || b.label}: <b>${yFmt(b.value, true)}</b>`, e.clientX, e.clientY));
    hit.addEventListener("mouseleave", () => tip.hide());
  });
  if (xLabel) svgEl("text", { x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle", class: "lbl" }, ax).textContent = xLabel;
  host.replaceChildren(svg);
}

function stat(label, value) {
  return `<div class="stat"><b>${value}</b><span>${label}</span></div>`;
}
