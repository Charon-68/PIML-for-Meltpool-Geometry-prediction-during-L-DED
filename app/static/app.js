"use strict";
const $ = (id) => document.getElementById(id);
const UNITS = { P_W: "W", v_mm_s: "mm/s", spot_d_mm: "mm", wire_feed_mm_s: "mm/s", wire_d_mm: "mm", powder_feed_g_min: "g/min" };
const SLIDERS = Object.keys(UNITS);
// sequential heat ramp, light -> dark (one hue family)
const RAMP = [[251, 243, 228], [244, 205, 150], [230, 150, 85], [196, 88, 40], [120, 38, 14], [58, 16, 6]];
let META = null, timer = null, seq = 0, last = null;

function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
function ramp(t) {
  t = Math.min(1, Math.max(0, t)) * (RAMP.length - 1);
  const i = Math.min(RAMP.length - 2, Math.floor(t)), f = t - i, a = RAMP[i], b = RAMP[i + 1];
  return `rgb(${a.map((x, k) => Math.round(x + f * (b[k] - x))).join(",")})`;
}
function fmt(x, d = 2) { return Number.isFinite(x) ? x.toFixed(d) : "–"; }
function showError(msg) { const e = $("error"); e.textContent = msg; e.hidden = !msg; }

function machine() { return META.machines.find((m) => m.id === $("machine").value); }

function syncMachine() {
  const m = machine();
  $("machine-note").textContent = m.feed === "wire"
    ? "Uncalibrated machine: η from the slider below; wire catchment 1.0 (all wire deposited)." : m.note;
  $("wire-fields").hidden = m.feed !== "wire";
  $("powder-field").hidden = m.feed === "wire";
  $("eta-field").hidden = m.feed !== "wire";
  if (m.feed === "wire") $("eta").value = m.default_eta ?? 0.3;
  $("spot-field").hidden = m.default_spot_mm === null;
  if (m.default_spot_mm) $("spot_d_mm").value = m.default_spot_mm;
  if (m.default_wire_d_mm) $("wire_d_mm").value = m.default_wire_d_mm;
  const mat = $("material");
  if (m.feed === "wire" || m.id === "optomec") mat.value = "SS316L";
  mat.disabled = m.id !== "trumpf"; // only the Trumpf data covers several alloys
}

function query() {
  const q = { machine: $("machine").value, material: $("material").value };
  for (const k of SLIDERS) q[k] = parseFloat($(k).value);
  if (machine().feed === "wire") q.eta = parseFloat($("eta").value);
  return q;
}

function updateOutputs() {
  for (const k of SLIDERS) $(k + "-out").textContent = `${$(k).value} ${UNITS[k]}`;
  $("eta-out").textContent = parseFloat($("eta").value).toFixed(2);
}

function schedule() { updateOutputs(); clearTimeout(timer); timer = setTimeout(run, 200); }

async function run() {
  const my = ++seq;
  try {
    const r = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(query()) });
    const j = await r.json();
    if (my !== seq) return;
    if (!r.ok) throw new Error(j.error || r.statusText);
    showError("");
    last = j;
    render(j);
  } catch (e) { showError(String(e.message || e)); }
}

function render(j) {
  const p = j.pinn, g = j.gbm;
  $("w-pinn").textContent = `${fmt(p.width_mm)} mm`; $("w-gbm").textContent = `GBM ${fmt(g.width_mm)} mm`;
  $("h-pinn").textContent = `${fmt(p.height_mm)} mm`; $("h-gbm").textContent = `GBM ${fmt(g.height_mm)} mm`;
  $("d-pinn").textContent = `${fmt(p.depth_mm)} mm`; $("d-gbm").textContent = `GBM ${fmt(g.depth_mm)} mm`;
  const out = Object.entries(j.envelope).filter(([, e]) => !e.inside);
  const env = $("envelope");
  if (out.length) {
    env.className = "envelope warn";
    env.textContent = "Outside the training data range: " + out.map(([k, e]) =>
      `${k.replace(/_/g, " ")} ${fmt(e.value, 1)} (data ${fmt(e.min, 1)}–${fmt(e.max, 1)})`).join("; ") + ". Treat as extrapolation.";
  } else { env.className = "envelope ok"; env.textContent = "Inside the training data range."; }
  const d = j.dimensionless;
  $("dimless").innerHTML = [
    ["Péclet number vσ/α", fmt(d.Pe, 3)], ["Power number Q", fmt(d.Q, 1)], ["Liquid conductivity factor", fmt(d.f_liquid, 2)],
    ["Linear energy P/v", `${fmt(j.linear_energy_J_mm, 1)} J/mm`], ["Mass feed", `${fmt(j.inputs.powder_feed_g_min, 2)} g/min`],
    ["Liquidus", `${fmt(j.T_liquidus_K, 0)} K`], ["Material", j.material],
    ...(j.eta_used !== null ? [["Laser efficiency η (what-if)", fmt(j.eta_used, 2)]] : []),
  ].map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("");
  drawCross(j); drawTop(j);
  $("tmin").textContent = `${fmt(j.field.T_min, 0)} K`; $("tmax").textContent = `≥ ${fmt(j.field.T_max, 0)} K`;
  $("bar").style.background = `linear-gradient(90deg, ${RAMP.map((c) => `rgb(${c})`).join(",")})`;
}

function setupCanvas(cv, cssH) {
  const dpr = window.devicePixelRatio || 1, w = cv.clientWidth;
  cv.style.height = cssH + "px"; cv.width = Math.round(w * dpr); cv.height = Math.round(cssH * dpr);
  const ctx = cv.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, cssH);
  return [ctx, w];
}

// grid T[i][j] over coordinates xs[i] (horizontal) and ys[j] (vertical, world up); map(x, y) -> px
function heat(ctx, T, xs, ys, map, Tmin, Tmax) {
  for (let i = 0; i < xs.length; i++) for (let j = 0; j < ys.length; j++) {
    const x0 = i ? (xs[i - 1] + xs[i]) / 2 : xs[0], x1 = i < xs.length - 1 ? (xs[i] + xs[i + 1]) / 2 : xs[i];
    const y0 = j ? (ys[j - 1] + ys[j]) / 2 : ys[0], y1 = j < ys.length - 1 ? (ys[j] + ys[j + 1]) / 2 : ys[j];
    const [a, b] = map(x0, y0), [c, d] = map(x1, y1);
    ctx.fillStyle = ramp((T[i][j] - Tmin) / (Tmax - Tmin));
    ctx.fillRect(Math.min(a, c), Math.min(b, d), Math.abs(c - a) + 0.6, Math.abs(d - b) + 0.6);
  }
}

// marching squares for the level set T = lvl
function contour(ctx, T, xs, ys, map, lvl) {
  const P = (i, j, i2, j2) => { const t = (lvl - T[i][j]) / (T[i2][j2] - T[i][j]); return map(xs[i] + t * (xs[i2] - xs[i]), ys[j] + t * (ys[j2] - ys[j])); };
  ctx.beginPath();
  for (let i = 0; i < xs.length - 1; i++) for (let j = 0; j < ys.length - 1; j++) {
    const pts = [];
    const e = [[i, j, i + 1, j], [i + 1, j, i + 1, j + 1], [i + 1, j + 1, i, j + 1], [i, j + 1, i, j]];
    for (const [a, b, c, d] of e) if ((T[a][b] >= lvl) !== (T[c][d] >= lvl)) pts.push(P(a, b, c, d));
    for (let k = 0; k + 1 < pts.length; k += 2) { ctx.moveTo(...pts[k]); ctx.lineTo(...pts[k + 1]); }
  }
  ctx.stroke();
}

function scaleBar(ctx, x, y, pxPerMm, color) {
  const mm = pxPerMm > 120 ? 0.5 : pxPerMm > 40 ? 1 : 2;
  ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + mm * pxPerMm, y); ctx.stroke();
  ctx.font = "12px system-ui"; ctx.fillText(`${mm} mm`, x, y - 6);
}

function drawCross(j) {
  const f = j.field, c = f.cross, ys = c.y_mm, zs = c.z_mm;
  const w = j.pinn.width_mm, h = Math.max(0, j.pinn.height_mm);
  const ymin = ys[0], ymax = ys[ys.length - 1], zmin = zs[zs.length - 1], ztop = Math.max(h * 1.25, 0.15 * (ymax - ymin));
  const cv = $("cross"), W = cv.clientWidth;
  let s = W / (ymax - ymin), H = (ztop - zmin) * s;
  if (H > 380) { s *= 380 / H; H = 380; }
  if (H < 160) H = 160;
  const [ctx] = setupCanvas(cv, H);
  const ox = (W - (ymax - ymin) * s) / 2, map = (y, z) => [ox + (y - ymin) * s, (ztop - z) * s];
  heat(ctx, c.T, ys, zs, map, f.T_min, f.T_max);
  // bead cap from mass balance (parabolic profile)
  ctx.beginPath();
  for (let k = 0; k <= 60; k++) { const y = -w / 2 + (w * k) / 60, z = h * (1 - (2 * y / w) ** 2); const [px, py] = map(y, z); k ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }
  ctx.closePath(); ctx.fillStyle = css("--bead"); ctx.fill(); ctx.strokeStyle = css("--ink-2"); ctx.lineWidth = 1.5; ctx.stroke();
  // substrate surface
  ctx.strokeStyle = css("--substrate"); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(...map(ymin, 0)); ctx.lineTo(...map(ymax, 0)); ctx.stroke();
  ctx.strokeStyle = css("--ink"); ctx.lineWidth = 2; contour(ctx, c.T, ys, zs, map, j.T_liquidus_K);
  scaleBar(ctx, ox + 12, H - 12, s, css("--ink"));
}

function drawTop(j) {
  const f = j.field, t = f.top, xs = t.x_mm, ys = t.y_mm;
  const xmin = Math.min(...xs), xmax = Math.max(...xs), ymin = ys[0], ymax = ys[ys.length - 1];
  const cv = $("top"), W = cv.clientWidth;
  let s = W / (xmax - xmin), H = (ymax - ymin) * s;
  if (H > 260) { s *= 260 / H; H = 260; }
  const [ctx] = setupCanvas(cv, Math.max(H, 120));
  const ox = (W - (xmax - xmin) * s) / 2, map = (x, y) => [ox + (x - xmin) * s, (ymax - y) * s];
  heat(ctx, t.T, xs, ys, map, f.T_min, f.T_max);
  ctx.strokeStyle = css("--ink"); ctx.lineWidth = 2; contour(ctx, t.T, xs, ys, map, j.T_liquidus_K);
  const [lx, ly] = map(0, 0); ctx.fillStyle = css("--ink"); ctx.beginPath(); ctx.arc(lx, ly, 3, 0, 7); ctx.fill();
  ctx.font = "12px system-ui"; ctx.fillText("laser →", lx + 6, ly - 6);
  scaleBar(ctx, ox + 12, Math.max(H, 120) - 12, s, css("--ink"));
}

async function batch(ev) {
  ev.preventDefault();
  const f = $("csv").files[0];
  if (!f) { $("batch-msg").textContent = "Choose a CSV file first."; return; }
  const fd = new FormData(); fd.append("file", f); fd.append("machine", $("machine").value);
  if (machine().feed === "wire") fd.append("eta", $("eta").value);
  $("batch-msg").textContent = "Predicting…";
  const r = await fetch("/api/batch", { method: "POST", body: fd });
  if (!r.ok) { $("batch-msg").textContent = (await r.json()).error; return; }
  const blob = await r.blob(), a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = "predictions.csv"; a.click();
  $("batch-msg").textContent = "Downloaded predictions.csv.";
}

async function init() {
  META = await (await fetch("/api/meta")).json();
  $("machine").innerHTML = META.machines.map((m) => `<option value="${m.id}">${m.label}</option>`).join("");
  $("material").innerHTML = META.materials.map((m) => `<option>${m}</option>`).join("");
  $("modelinfo").textContent = `Model: ${META.model.split("/").pop().replace(".json", "")} · ${META.bundle}` + (META.debug_bundle ? " · DEBUG BUNDLE" : "");
  $("machine").addEventListener("change", () => { syncMachine(); schedule(); });
  $("material").addEventListener("change", schedule);
  for (const k of SLIDERS) $(k).addEventListener("input", schedule);
  $("eta").addEventListener("input", schedule);
  $("batch").addEventListener("submit", batch);
  window.addEventListener("resize", () => last && (drawCross(last), drawTop(last)));
  syncMachine(); schedule();
}
init().catch((e) => showError(String(e)));
