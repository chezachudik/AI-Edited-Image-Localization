// "Try it" page: pick a photo, ask the local server to run the model, then walk through each step.

const PER_PAGE = 30;
const state = { set: "test", lists: {}, page: 0, filter: "", selected: null, data: null, px: null };
const $ = (id) => document.getElementById(id);
const dark = matchMedia("(prefers-color-scheme: dark)").matches;
// Sequential blue ramp (one hue, light -> dark on a light page, dark -> light on a dark page).
const RAMP = dark
  ? ["#1a1a19", "#184f95", "#2a78d6", "#6da7ec", "#cde2fb"]
  : ["#f3f1ea", "#9ec5f4", "#5598e7", "#256abf", "#0d366b"];
const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
const LUT = (() => {
  const stops = RAMP.map(hex), out = new Uint8Array(256 * 3);
  for (let v = 0; v < 256; v++) {
    const t = (v / 255) * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(t)), f = t - i;
    for (let c = 0; c < 3; c++) out[v * 3 + c] = stops[i][c] + (stops[i + 1][c] - stops[i][c]) * f;
  }
  return out;
})();
const PRED = hex(dark ? "#d95926" : "#eb6834"), TRUTH = hex(dark ? "#199e70" : "#1baf7a");

async function getJSON(url) {
  const r = await fetch(url);
  const body = await r.json();
  if (!r.ok) throw new Error(body.error || r.statusText);
  return body;
}

function loadImg(src) {
  return new Promise((ok, fail) => { const im = new Image(); im.onload = () => ok(im); im.onerror = fail; im.src = src; });
}

async function pixels(src) {
  const im = await loadImg(src), c = document.createElement("canvas");
  c.width = im.naturalWidth; c.height = im.naturalHeight;
  const ctx = c.getContext("2d");
  ctx.drawImage(im, 0, 0);
  return ctx.getImageData(0, 0, c.width, c.height).data;
}

// ---------- gallery ----------
function ids() {
  const all = state.lists[state.set] || [];
  return state.filter ? all.filter((i) => i.includes(state.filter)) : all;
}

function renderGallery() {
  const list = ids(), pages = Math.max(1, Math.ceil(list.length / PER_PAGE));
  state.page = Math.min(state.page, pages - 1);
  $("thumbs").replaceChildren(...list.slice(state.page * PER_PAGE, (state.page + 1) * PER_PAGE).map((id) => {
    const b = document.createElement("button");
    b.className = "thumb" + (state.selected?.id === id && state.selected?.set === state.set ? " sel" : "");
    b.innerHTML = `<img loading="lazy" alt="photo ${id}" src="/api/thumb?set=${state.set}&id=${id}"><span>${id}</span>`;
    b.onclick = () => run(state.set, id);
    return b;
  }));
  $("page").textContent = `page ${state.page + 1} of ${pages}`;
  $("prev").disabled = state.page === 0;
  $("next").disabled = state.page >= pages - 1;
  $("count").textContent = `${fmt.num(list.length)} photos`;
}

document.querySelectorAll("[data-set]").forEach((b) => (b.onclick = () => {
  state.set = b.dataset.set; state.page = 0;
  document.querySelectorAll("[data-set]").forEach((x) => x.classList.toggle("on", x === b));
  renderGallery();
}));
$("prev").onclick = () => { state.page--; renderGallery(); };
$("next").onclick = () => { state.page++; renderGallery(); };
$("q").oninput = (e) => { state.filter = e.target.value.trim(); state.page = 0; renderGallery(); };
$("random").onclick = () => { const l = ids(); if (l.length) run(state.set, l[Math.floor(Math.random() * l.length)]); };

// ---------- one photo ----------
async function run(set, id) {
  state.selected = { set, id };
  renderGallery();
  $("steps").innerHTML = `<div class="card loading">Running the model on photo <b>${id}</b>… a big photo takes a few seconds.</div>`;
  $("steps").scrollIntoView({ behavior: "smooth", block: "start" });
  try {
    const d = await getJSON(`/api/predict?set=${set}&id=${id}`);
    state.data = d;
    state.px = {
      photo: await pixels(d.img.photo),
      prob: await pixels(d.img.prob),
      gt: d.img.gt ? await pixels(d.img.gt) : null,
    };
    renderSteps(d);
  } catch (e) {
    $("steps").innerHTML = `<div class="card loading">Something went wrong: ${e.message}. Is the server still running?</div>`;
  }
}

function card(n, title, why, body) {
  return `<section class="card"><h2><span class="step-n">${n}</span>${title}</h2><p class="why">${why}</p>${body}</section>`;
}

function heat(src, canvas) {
  return loadImg(src).then((im) => {
    canvas.width = im.naturalWidth; canvas.height = im.naturalHeight;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(im, 0, 0);
    const img = ctx.getImageData(0, 0, canvas.width, canvas.height), p = img.data;
    for (let i = 0; i < p.length; i += 4) { const v = p[i]; p[i] = LUT[v * 3]; p[i + 1] = LUT[v * 3 + 1]; p[i + 2] = LUT[v * 3 + 2]; }
    ctx.putImageData(img, 0, 0);
  });
}

function renderSteps(d) {
  const [pw, ph] = d.preview, inf = d.infer;
  const tileRects = d.tiles.map(([t, l, h, w], i) =>
    `<rect x="${l}" y="${t}" width="${w}" height="${h}" fill="hsl(${(i * 67) % 360} 70% 55% / .12)" stroke="#fff" stroke-width="${Math.max(d.width, d.height) / 300}"/>`).join("");
  const val = d.subset === "val";
  const histTotal = d.hist.reduce((a, b) => a + b, 0);
  const rampCss = `linear-gradient(90deg, ${RAMP.join(",")})`;
  const views = Object.entries(d.img.views).map(([name, src], i) =>
    `<div><div class="pic"><canvas data-heat="${src}"></canvas></div><div class="cap">Look ${i + 1}: ${name}</div></div>`).join("");

  $("steps").innerHTML = [
    card(1, "The photo", `Photo <b>${d.id}</b> from the ${val ? "held-out set (we know the answer)" : "test set (no answer available)"}. The model always works on the full-size photo, never a shrunken copy, because the traces it looks for are only a few pixels wide.`,
      `<div class="grid2"><div class="pic"><img src="${d.img.photo}" alt="photo ${d.id}"></div>
       <div class="stats">${[
         stat("width × height", `${d.width} × ${d.height}`),
         stat("pixels to classify", fmt.num(d.pixels)),
         stat("file", d.file),
         stat("file size", (d.bytes / 1024).toFixed(0) + " KB"),
         stat("time to read the file", d.ms.decode + " ms"),
         ...(val ? [stat("true edited pixels", fmt.num(d.gt_pixels)), stat("true edited share", fmt.pct(d.gt_share, 2))] : []),
       ].join("")}</div></div>`),

    card(2, "Cut into tiles", `The network was trained on 512×512 crops, and a whole 5-megapixel photo doesn't fit in a laptop GPU at once. So the photo is cut into ${inf.tile}-pixel tiles that overlap by ${inf.overlap} pixels. Where tiles overlap, their answers are averaged, so there are no seams.`,
      `<div class="grid2"><div class="pic"><img src="${d.img.photo}" alt=""><svg viewBox="0 0 ${d.width} ${d.height}" preserveAspectRatio="none">${tileRects}</svg></div>
       <div class="stats">${[stat("tiles", d.tiles.length), stat("tile size", inf.tile + " px"), stat("overlap", inf.overlap + " px"),
         stat("network passes", d.tiles.length * (inf.tta ? 3 : 1))].join("")}</div></div>`),

    card(3, "What the noise branch sees", "One branch of the network looks at the photo like any image model does. A second branch first removes the picture with fixed high-pass filters (SRM), leaving only the fine grain. A camera and an image generator leave different grain, so painted-in areas often show up here as a patch with a different texture.",
      `<div class="grid2"><div><div class="pic"><img src="${d.img.photo}" alt=""></div><div class="cap">Photo</div></div>
       <div><div class="pic"><img src="${d.img.noise}" alt="noise residual"></div><div class="cap">High-pass residual (brighter = more fine detail)</div></div></div>`),

    card(4, "Three looks at the same photo", "Every tile goes through the network three times: as it is, mirrored left to right, and mirrored top to bottom. Each answer is mirrored back and the three are averaged. Mistakes that depend on orientation tend to cancel out.",
      `<div class="grid3">${views}</div>
       <div class="ramp" style="background:${rampCss}"></div><div class="ramp-l"><span>0 (real)</span><span>0.5</span><span>1 (AI-edited)</span></div>`),

    card(5, "A score for every pixel", `After averaging, every pixel has a number between 0 and 1. The image-level head, which only answers "is there an edit anywhere?", says <b>${d.cls_prob == null ? "n/a" : fmt.f(d.cls_prob)}</b>.`,
      `<div class="grid2"><div><div class="pic"><canvas id="heatMain"></canvas></div>
        <div class="ramp" style="background:${rampCss}"></div><div class="ramp-l"><span>0</span><span>0.5</span><span>1</span></div></div>
       <div><div class="stats">${[stat("highest pixel score", fmt.f(d.prob_max)), stat("average pixel score", fmt.f(d.prob_mean)),
         stat("pixels under 0.05", fmt.pct(d.hist[0] / histTotal)), stat("model time (3 looks × tiles)", d.ms.model_tta + " ms")].join("")}</div>
        <h3>Pixels scoring above 0.05 (${fmt.pct(1 - d.hist[0] / histTotal)} of the photo)</h3><div id="hist"></div></div></div>`),

    card(6, "Choose a threshold", `Pixels at or above the threshold become the mask. We tried many thresholds on the 500 held-out photos and ${inf.threshold} scored best, so that is what the real submission uses. Drag the slider to see what changes.${val ? " Orange is the prediction, the green outline is the true edit." : " Orange is the prediction."}`,
      `<div class="slider"><span>threshold</span><input type="range" id="thr" min="0.01" max="0.99" step="0.01" value="${inf.threshold}" aria-label="threshold"><b id="thrv"></b>
       <button class="btn" id="thrReset">Back to ${inf.threshold}</button></div>
       <div class="grid2"><div class="pic"><canvas id="ov"></canvas></div><div><div class="stats" id="live"></div>
       <p class="cap">Live numbers use the ${pw}×${ph} preview, so they can differ slightly from the exact full-size numbers in step 7.</p></div></div>`),

    card(7, "The final answer", `The exact mask that goes into the submission, at threshold ${inf.threshold}${inf.min_area ? `, with specks under ${inf.min_area} pixels removed` : ""}. ${d.used_fallback ? "No pixel reached the threshold here, so the fallback kept the strongest spot: an empty answer always scores 0." : "If nothing had reached the threshold, a fallback would keep the strongest spot, because an empty answer always scores 0."}`,
      `<div class="grid2"><div><div class="pic"><img src="${d.img.mask}" alt="final mask"></div><div class="cap">White = AI-edited</div></div>
       <div><div class="stats">${[
         stat("edited pixels", fmt.num(d.mask_pixels)), stat("edited share", fmt.pct(d.mask_share, 2)), stat("separate regions", d.components),
         ...(val ? [stat("IoU (overlap)", fmt.f(d.iou)), stat("Recall (found)", fmt.f(d.recall)), stat(`score (${d.w_iou}·IoU + ${d.w_recall}·Recall)`, fmt.f(d.score))] : []),
         stat("clean-up time", d.ms.post + " ms"),
       ].join("")}</div>
       <h3>Written to the CSV as ${fmt.num(d.rle_runs)} runs (${fmt.num(d.rle_chars)} characters)</h3>
       <div class="rle">${d.rle_head}${d.rle_chars > d.rle_head.length ? " …" : ""}</div>
       <p class="cap">Each pair is "start length": pixels are counted down each column, then the next column, starting at 1.</p></div></div>`),
  ].join("");

  document.querySelectorAll("canvas[data-heat]").forEach((c) => heat(c.dataset.heat, c));
  heat(d.img.prob, $("heatMain"));
  barChart($("hist"), {
    bars: d.hist.slice(1).map((v, i) => ({ label: ((i + 1) * 0.05).toFixed(2), value: v / histTotal, note: `scores ${((i + 1) * 0.05).toFixed(2)}–${((i + 2) * 0.05).toFixed(2)}` })),
    yFmt: (v, exact) => fmt.pct(v, exact ? 3 : 0), height: 230, width: 400, xLabel: "pixel score (share of all pixels)",
  });
  setupThreshold(d);
}

function setupThreshold(d) {
  const [w, h] = d.preview, c = $("ov"), ctx = c.getContext("2d"), { photo, prob, gt } = state.px;
  c.width = w; c.height = h;
  const out = ctx.createImageData(w, h);
  // true-edit outline: an edited pixel with a non-edited neighbour
  const edge = gt && new Uint8Array(w * h).map((_, i) => {
    if (gt[i * 4] < 128) return 0;
    const x = i % w, y = (i / w) | 0;
    return [[2, 0], [-2, 0], [0, 2], [0, -2], [1, 1], [-1, -1], [1, -1], [-1, 1]].some(([dx, dy]) => {
      const nx = x + dx, ny = y + dy;
      return nx < 0 || ny < 0 || nx >= w || ny >= h || gt[(ny * w + nx) * 4] < 128;
    }) ? 1 : 0;
  });
  const draw = () => {
    const t = +$("thr").value, cut = t * 255;
    $("thrv").textContent = t.toFixed(2);
    let peak = 0;
    for (let i = 0; i < w * h; i++) peak = Math.max(peak, prob[i * 4]);
    const fallback = peak < cut;  // nothing passes: keep pixels near the peak, like the real pipeline
    const keep = fallback ? peak * d.infer.empty_fallback : cut;
    let pred = 0, tp = 0, gtn = 0;
    const o = out.data;
    for (let i = 0; i < w * h; i++) {
      const j = i * 4, p = prob[j] >= keep, g = gt && gt[j] >= 128;
      pred += p; gtn += g; tp += p && g;
      let r = photo[j] * 0.6, gg = photo[j + 1] * 0.6, b = photo[j + 2] * 0.6;  // dim the photo so the overlay stands out
      if (p) { r = r * 0.35 + PRED[0] * 0.65; gg = gg * 0.35 + PRED[1] * 0.65; b = b * 0.35 + PRED[2] * 0.65; }
      if (edge && edge[i]) { r = TRUTH[0]; gg = TRUTH[1]; b = TRUTH[2]; }
      o[j] = r; o[j + 1] = gg; o[j + 2] = b; o[j + 3] = 255;
    }
    ctx.putImageData(out, 0, 0);
    const union = pred + gtn - tp;
    const iou = gt ? (union ? tp / union : 1) : null, rec = gt ? (gtn ? tp / gtn : pred ? 0 : 1) : null;
    $("live").innerHTML = [
      stat("pixels kept (preview)", fmt.num(pred)), stat("share of photo", fmt.pct(pred / (w * h), 2)),
      ...(gt ? [stat("IoU ≈", fmt.f(iou)), stat("Recall ≈", fmt.f(rec)), stat("score ≈", fmt.f(d.w_iou * iou + d.w_recall * rec))] : []),
      ...(fallback ? [stat("fallback", "nothing passed")] : []),
    ].join("");
  };
  $("thr").oninput = draw;
  $("thrReset").onclick = () => { $("thr").value = d.infer.threshold; draw(); };
  draw();
}

getJSON("/api/list").then((l) => { state.lists = l; renderGallery(); })
  .catch(() => { $("thumbs").innerHTML = `<p class="cap">Can't reach the local server. Start it with <code>python -m scripts.serve_site --data &lt;dataset&gt;</code>.</p>`; });
