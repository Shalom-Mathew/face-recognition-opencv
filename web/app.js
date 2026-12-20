/* UI of the in-browser face recognition demo. Enrolled faces live in IndexedDB on this
   device; photos are read locally and only their 128-number embeddings are kept. */
"use strict";

const $ = id => document.getElementById(id);
const MAX_PHOTOS = 10;
const state = { db: [], threshold: 0.363, detThr: 0.6, running: false, stream: null, live: null };

/* ------------------------------------------------------------------ IndexedDB ---- */
const store = (() => {
  let dbp = null;
  function open() {
    if (!dbp) dbp = new Promise((res, rej) => {
      const r = indexedDB.open("face-demo", 1);
      r.onupgradeneeded = () => r.result.createObjectStore("faces", { keyPath: "id", autoIncrement: true });
      r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error);
    });
    return dbp;
  }
  async function tx(mode, fn) {
    const db = await open();
    return new Promise((res, rej) => {
      const t = db.transaction("faces", mode), s = t.objectStore("faces"), out = fn(s);
      t.oncomplete = () => res(out && out.result); t.onerror = () => rej(t.error);
    });
  }
  return {
    all: () => tx("readonly", s => s.getAll()),
    add: rec => tx("readwrite", s => s.add(rec)),
    removeName: async name => {
      const all = await tx("readonly", s => s.getAll());
      await tx("readwrite", s => { for (const r of all) if (r.name === name) s.delete(r.id); });
    },
    clear: () => tx("readwrite", s => s.clear()),
  };
})();

async function reloadDb() {
  try {
    const all = await store.all();
    // embeddings only compare within one model: hide faces enrolled with the other SFace variant
    state.db = all.filter(r => (r.model || "sface-int8") === FaceLib.REC_ID).map(r => ({ ...r, emb: Float32Array.from(r.emb) }));
    if (all.length && !state.db.length) setMsg("Faces enrolled with a different model version were found: please enroll again.", true);
  }
  catch (e) { state.db = []; setMsg(`Could not open this browser's storage: ${e.message || e}`, true); }
  renderPeople();
}

function renderPeople() {
  const ul = $("people"); ul.innerHTML = "";
  const byName = new Map();
  for (const r of state.db) { if (!byName.has(r.name)) byName.set(r.name, []); byName.get(r.name).push(r); }
  for (const [name, recs] of byName) {
    const li = document.createElement("li");
    const img = document.createElement("img"); img.src = recs[0].crop; img.alt = `Aligned face of ${name}`;
    const who = document.createElement("span"); who.className = "who";
    who.textContent = `${name} · ${recs.length} photo${recs.length > 1 ? "s" : ""}`;
    const del = document.createElement("button"); del.textContent = "Remove"; del.setAttribute("aria-label", `Remove ${name}`);
    del.onclick = async () => { await store.removeName(name); await reloadDb(); setMsg(`Removed ${name}.`); };
    li.append(img, who, del); ul.append(li);
  }
  $("peopleEmpty").hidden = byName.size > 0;
  $("clearBtn").disabled = byName.size === 0;
}

/* ------------------------------------------------------------------ messages ---- */
function setMsg(text, isErr = false, items = []) {
  const box = $("enrollMsg"); box.innerHTML = "";
  const p = document.createElement("p"); p.className = isErr ? "msg-err" : "msg-ok"; p.textContent = text; box.append(p);
  if (items.length) {
    const ul = document.createElement("ul");
    for (const it of items) { const li = document.createElement("li"); li.textContent = it; ul.append(li); }
    box.append(ul);
  }
}

/* ------------------------------------------------------------------ enrolling ---- */
async function loadPhoto(file) {
  // decode at most 1280 px on the long side: big phone photos stay light
  const bmp = await createImageBitmap(file);
  const k = Math.min(1, 1280 / Math.max(bmp.width, bmp.height));
  if (k === 1) return bmp;
  const small = await createImageBitmap(bmp, { resizeWidth: Math.round(bmp.width * k), resizeHeight: Math.round(bmp.height * k), resizeQuality: "high" });
  bmp.close(); return small;
}

async function enrollFaceFrom(source, w, h, name) {
  const faces = await FaceLib.detect(source, w, h, state.detThr);
  if (!faces.length) return { ok: false, faces: 0 };
  const f = faces.reduce((a, b) => (a.w * a.h >= b.w * b.h ? a : b));
  const { emb, crop } = await FaceLib.template(source, f);
  await store.add({ name, emb: Array.from(emb), crop, model: FaceLib.REC_ID, added: Date.now() });
  return { ok: true, faces: faces.length };
}

$("enrollForm").addEventListener("submit", async ev => {
  ev.preventDefault();
  const name = $("name").value.trim(), files = [...$("files").files];
  if (!name) { setMsg("Type a name first.", true); $("name").focus(); return; }
  if (!files.length) { setMsg("Add at least one photo.", true); $("files").focus(); return; }
  const btn = $("enrollBtn"); btn.disabled = true;
  const skipped = []; let ok = 0;
  try {
    for (let i = 0; i < files.length; i++) {
      setMsg(`Enrolling photo ${i + 1} of ${files.length}…`);
      if (i >= MAX_PHOTOS) { skipped.push(`${files[i].name}: skipped, at most ${MAX_PHOTOS} photos at a time`); continue; }
      try {
        const bmp = await loadPhoto(files[i]);
        const r = await enrollFaceFrom(bmp, bmp.width, bmp.height, name);
        bmp.close();
        if (r.ok) ok++; else skipped.push(`${files[i].name}: no face found in photo ${i + 1}. Use a photo where the face is large, front-facing and well lit.`);
      } catch (e) { skipped.push(`${files[i].name}: could not be read as an image (${e.message || e}).`); }
    }
  } finally { btn.disabled = false; }
  await reloadDb();
  $("files").value = "";
  setMsg(ok ? `Enrolled ${ok} of ${files.length} photo(s) for ${name}.` : `No photo could be enrolled for ${name}.`, !ok, skipped);
});

$("snapEnrollBtn").addEventListener("click", async () => {
  const name = $("name").value.trim();
  if (!name) { setMsg("Type a name in the Enroll form first, then press Enroll from camera.", true); $("name").focus(); return; }
  const v = $("video"), btn = $("snapEnrollBtn"); btn.disabled = true;
  let ok = 0;
  try {
    for (let i = 0; i < 5; i++) {
      setMsg(`Hold still: snapshot ${i + 1} of 5…`);
      await new Promise(r => setTimeout(r, 400));
      if ((await enrollFaceFrom(v, v.videoWidth, v.videoHeight, name)).ok) ok++;
    }
  } finally { btn.disabled = !state.running; }
  await reloadDb();
  setMsg(ok ? `Enrolled ${ok} of 5 snapshots for ${name}.` : "No face found in the snapshots. Move closer or add light in front of you.", !ok);
});

$("clearBtn").addEventListener("click", async () => {
  if (!confirm("Remove every enrolled face from this browser?")) return;
  await store.clear(); await reloadDb(); setMsg("Everyone was removed.");
});

/* ------------------------------------------------------------------ camera ---- */
async function startCamera() {
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" }, audio: false });
  } catch (e) {
    $("hint").textContent = e.name === "NotAllowedError" ? "Camera permission was refused. Allow the camera in the address bar and try again."
      : e.name === "NotFoundError" ? "No camera was found on this device." : `Could not start the camera: ${e.message || e.name}`;
    return;
  }
  const v = $("video"); v.srcObject = state.stream; await v.play();
  state.running = true; state.live = new FaceLib.Live();
  $("placeholder").hidden = true; $("camBtn").textContent = "Stop camera"; $("snapEnrollBtn").disabled = false;
  loop();
}

function stopCamera() {
  state.running = false;
  if (state.stream) state.stream.getTracks().forEach(t => t.stop());
  state.stream = null; $("video").srcObject = null;
  const o = $("overlay"); o.getContext("2d").clearRect(0, 0, o.width, o.height);
  $("placeholder").hidden = false; $("camBtn").textContent = "Start camera"; $("snapEnrollBtn").disabled = true;
  $("hint").textContent = "";
}

$("camBtn").addEventListener("click", () => (state.running ? stopCamera() : startCamera()));

const stats = { times: [], frames: 0, withFace: 0, names: {} };
window.faceStats = stats;                          // read by the local browser test

async function loop() {
  const v = $("video"), o = $("overlay"), ctx = o.getContext("2d");
  while (state.running) {
    if (v.readyState < 2) { await new Promise(r => requestAnimationFrame(r)); continue; }
    const t0 = performance.now();
    let faces = await FaceLib.detect(v, v.videoWidth, v.videoHeight, state.detThr);
    if (!faces.length && stats.frames % 3 === 0)                  // low-light / backlight retry
      faces = await FaceLib.detect(v, v.videoWidth, v.videoHeight, Math.min(state.detThr, 0.5), 0.3, true);
    const t1 = performance.now();
    const before = state.live.embedded;
    const shown = await state.live.process(v, faces, state.db, state.threshold);
    const dt = performance.now() - t0;
    stats.detMs = (stats.detMs || 0) + (t1 - t0); stats.recMs = (stats.recMs || 0) + (performance.now() - t1);
    stats.embeds = (stats.embeds || 0) + (state.live.embedded - before);
    draw(ctx, o, v, shown);
    stats.frames++; if (shown.length) stats.withFace++;
    for (const s of shown) stats.names[s.name] = (stats.names[s.name] || 0) + 1;
    const now = performance.now(); stats.times.push(now); while (stats.times.length > 20) stats.times.shift();
    const fps = stats.times.length > 1 ? (stats.times.length - 1) * 1000 / (now - stats.times[0]) : 0;
    $("stFaces").textContent = `faces: ${shown.length}`; $("stFps").textContent = `${fps.toFixed(1)} fps`; $("stMs").textContent = `${dt.toFixed(0)} ms`;
    stats.fps = fps;
    $("hint").textContent = shown.length ? "" : "No face detected - move closer / add light in front of you";
    await new Promise(r => requestAnimationFrame(r));        // let the video paint between analyses
  }
}

function draw(ctx, o, v, shown) {
  if (o.width !== v.videoWidth) { o.width = v.videoWidth; o.height = v.videoHeight; }
  ctx.clearRect(0, 0, o.width, o.height);
  const lw = Math.max(2, o.width / 320);
  ctx.font = `600 ${Math.round(o.width / 36)}px system-ui, sans-serif`; ctx.textBaseline = "bottom";
  for (const s of shown) {
    const b = s.box, x = o.width - b.x - b.w;              // the video is shown mirrored
    const known = s.name !== FaceLib.UNKNOWN, col = known ? "#6D4AFF" : "#E4572E";
    ctx.lineWidth = lw; ctx.strokeStyle = col; ctx.setLineDash(known ? [] : [10, 8]);
    ctx.strokeRect(x, b.y, b.w, b.h); ctx.setLineDash([]);
    const label = `${s.name} ${s.sim.toFixed(2)}`, tw = ctx.measureText(label).width, th = o.width / 28;
    const ly = Math.max(th + 4, b.y), lx = Math.min(Math.max(0, x), o.width - tw - 8);
    ctx.fillStyle = col; ctx.fillRect(lx, ly - th - 4, tw + 8, th + 4);
    ctx.fillStyle = "#fff"; ctx.fillText(label, lx + 4, ly - 2);
  }
}

/* ------------------------------------------------------------------ settings ---- */
$("thr").addEventListener("input", e => { state.threshold = +e.target.value; $("thrOut").textContent = (+e.target.value).toFixed(3); });
$("det").addEventListener("input", e => { state.detThr = +e.target.value; $("detOut").textContent = (+e.target.value).toFixed(2); });

/* ------------------------------------------------------------------ start ---- */
(async () => {
  await reloadDb();
  try {
    if (typeof ort === "undefined") throw new Error("ONNX Runtime Web did not load (offline?)");
    const t0 = performance.now();
    await FaceLib.load();
    $("loadState").textContent = `Models ready in ${((performance.now() - t0) / 1000).toFixed(1)} s. Start the camera or enroll a person.`;
    $("camBtn").disabled = false; $("enrollBtn").disabled = false;
  } catch (e) {
    $("loadState").textContent = `Could not load the face models: ${e.message || e}. Reload the page to try again.`;
    $("loadState").classList.add("error");
  }
})();
