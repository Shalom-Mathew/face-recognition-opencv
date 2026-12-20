/* Face engine that runs in the browser: YuNet (detection + 5 landmarks) and SFace (128-d
   embedding) through ONNX Runtime Web, plus the same tracking / voting rules as the Python
   LiveRecognizer (face_live.py). Nothing here talks to a server: models are static files. */
"use strict";

const FaceLib = (() => {
  const DET_MODEL = "models/face_detection_yunet_2023mar.onnx";
  // SFace fp32 (default): ~3x faster than int8 in WebAssembly; split in 2 parts (<= 25 MiB each,
  // the Cloudflare Pages file limit) by tools/fetch_web_models.py. ?rec=int8: smaller download.
  const REC_ID = new URLSearchParams(location.search).get("rec") === "int8" ? "sface-int8" : "sface-fp32";
  const S = 640;                                   // YuNet 2023mar has a fixed 640x640 input
  // ArcFace / SFace reference landmarks of a 112x112 aligned face (eyes, nose, mouth corners)
  const REF = [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]];
  const UNKNOWN = "Unknown";

  let det = null, rec = null;
  const detCv = document.createElement("canvas"); detCv.width = detCv.height = S;
  const detCtx = detCv.getContext("2d", { willReadFrequently: true });
  const alCv = document.createElement("canvas"); alCv.width = alCv.height = 112;
  const alCtx = alCv.getContext("2d", { willReadFrequently: true });
  const flCv = document.createElement("canvas"); flCv.width = flCv.height = 112;
  const flCtx = flCv.getContext("2d", { willReadFrequently: true });
  const detInput = new Float32Array(3 * S * S);
  const recInput = new Float32Array(3 * 112 * 112);

  async function load() {
    ort.env.wasm.numThreads = 1;                   // multi-threading would need cross-origin isolation
    ort.env.logLevel = "error";                    // the int8 SFace file triggers harmless optimiser warnings
    const opt = { executionProviders: ["wasm"], graphOptimizationLevel: "all", logSeverityLevel: 3 };
    [det, rec] = await Promise.all([ort.InferenceSession.create(DET_MODEL, opt), loadRec().then(b => ort.InferenceSession.create(b, opt))]);
  }

  async function fetchBytes(url) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
    return new Uint8Array(await r.arrayBuffer());
  }

  async function loadRec() {
    if (REC_ID === "sface-int8") return fetchBytes("models/face_recognition_sface_2021dec_int8.onnx");
    const meta = await (await fetch("models/sface_fp32.json")).json();
    const parts = await Promise.all([...Array(meta.parts).keys()].map(i => fetchBytes(`models/sface_fp32.part${i}`)));
    const all = new Uint8Array(meta.bytes);
    let off = 0; for (const p of parts) { all.set(p, off); off += p.length; }
    if (off !== meta.bytes) throw new Error("SFace model download was incomplete");
    return all;
  }

  /* ---------------------------------------------------------------- detection ---- */
  let lastPixels = null, lastK = 1;               // 640x640 RGBA of the last detect() (for thumbs)

  async function detect(source, sw, sh, thr = 0.6, nmsThr = 0.3, enhance = false) {
    // enhance: brighter, higher-contrast copy for a dark or backlit face (a bright window
    // behind you makes the camera darken the face); the app retries with it on empty frames
    const k = S / Math.max(sw, sh);
    detCtx.setTransform(1, 0, 0, 1, 0, 0);
    detCtx.fillStyle = "#000"; detCtx.fillRect(0, 0, S, S);
    detCtx.filter = enhance ? "brightness(1.7) contrast(1.25)" : "none";
    detCtx.drawImage(source, 0, 0, sw * k, sh * k);
    detCtx.filter = "none";
    const px = detCtx.getImageData(0, 0, S, S).data;
    lastPixels = px; lastK = k;
    const n = S * S;
    for (let i = 0, j = 0; i < n; i++, j += 4) {   // BGR planar, raw 0-255 (as OpenCV feeds YuNet)
      detInput[i] = px[j + 2]; detInput[n + i] = px[j + 1]; detInput[2 * n + i] = px[j];
    }
    const out = await det.run({ [det.inputNames[0]]: new ort.Tensor("float32", detInput, [1, 3, S, S]) });
    const faces = [];
    for (const s of [8, 16, 32]) {
      const cls = out["cls_" + s].data, obj = out["obj_" + s].data, bb = out["bbox_" + s].data, kp = out["kps_" + s].data;
      const cols = S / s, cells = cls.length;
      for (let i = 0; i < cells; i++) {
        const score = Math.sqrt(Math.min(Math.max(cls[i], 0), 1) * Math.min(Math.max(obj[i], 0), 1));
        if (score < thr) continue;
        const r = Math.floor(i / cols), c = i % cols;
        const cx = (c + bb[4 * i]) * s, cy = (r + bb[4 * i + 1]) * s;
        const w = Math.exp(bb[4 * i + 2]) * s, h = Math.exp(bb[4 * i + 3]) * s;
        const kps = [];
        for (let m = 0; m < 5; m++) kps.push([(c + kp[10 * i + 2 * m]) * s / k, (r + kp[10 * i + 2 * m + 1]) * s / k]);
        faces.push({ x: (cx - w / 2) / k, y: (cy - h / 2) / k, w: w / k, h: h / k, kps, score });
      }
    }
    return nms(faces, nmsThr);
  }

  function iou(a, b) {
    const ix = Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x));
    const iy = Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
    const inter = ix * iy;
    return inter / Math.max(a.w * a.h + b.w * b.h - inter, 1e-6);
  }

  function nms(faces, thr) {
    faces.sort((a, b) => b.score - a.score);
    const keep = [];
    for (const f of faces) if (keep.every(k => iou(k, f) < thr)) keep.push(f);
    return keep;
  }

  /* ------------------------------------------------------- alignment + embedding ---- */
  function similarity(src) {
    // least-squares similarity transform src -> REF (rotation + uniform scale + shift)
    let msx = 0, msy = 0, mdx = 0, mdy = 0;
    for (let i = 0; i < 5; i++) { msx += src[i][0]; msy += src[i][1]; mdx += REF[i][0]; mdy += REF[i][1]; }
    msx /= 5; msy /= 5; mdx /= 5; mdy /= 5;
    let num1 = 0, num2 = 0, den = 0;
    for (let i = 0; i < 5; i++) {
      const sx = src[i][0] - msx, sy = src[i][1] - msy, dx = REF[i][0] - mdx, dy = REF[i][1] - mdy;
      num1 += sx * dx + sy * dy; num2 += sx * dy - sy * dx; den += sx * sx + sy * sy;
    }
    const a = num1 / den, b = num2 / den;
    return { a, b, tx: mdx - (a * msx - b * msy), ty: mdy - (b * msx + a * msy) };
  }

  function alignTo(ctx, source, kps, mirror = false) {
    const t = similarity(kps);
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = "#000"; ctx.fillRect(0, 0, 112, 112);
    if (mirror) ctx.setTransform(-t.a, t.b, t.b, t.a, 112 - t.tx, t.ty);   // x -> 112 - x after aligning
    else ctx.setTransform(t.a, t.b, -t.b, t.a, t.tx, t.ty);
    ctx.drawImage(source, 0, 0);
    ctx.setTransform(1, 0, 0, 1, 0, 0);
  }

  async function embedCanvas(ctx) {
    const px = ctx.getImageData(0, 0, 112, 112).data, n = 112 * 112;
    for (let i = 0, j = 0; i < n; i++, j += 4) {   // RGB planar, raw 0-255 (OpenCV swapRB=true)
      recInput[i] = px[j]; recInput[n + i] = px[j + 1]; recInput[2 * n + i] = px[j + 2];
    }
    const out = await rec.run({ [rec.inputNames[0]]: new ort.Tensor("float32", recInput, [1, 3, 112, 112]) });
    return l2(Float32Array.from(out[rec.outputNames[0]].data));
  }

  function l2(v) {
    let s = 0; for (const x of v) s += x * x; s = Math.sqrt(s) + 1e-12;
    for (let i = 0; i < v.length; i++) v[i] /= s;
    return v;
  }

  async function embed(source, face) {
    alignTo(alCtx, source, face.kps);
    return embedCanvas(alCtx);
  }

  /* Enrollment template: mean of the face and its mirror image (same as face_engine.template). */
  async function template(source, face) {
    alignTo(alCtx, source, face.kps);
    const e1 = await embedCanvas(alCtx);
    alignTo(flCtx, source, face.kps, true);
    const e2 = await embedCanvas(flCtx);
    const t = new Float32Array(128);
    for (let i = 0; i < 128; i++) t[i] = e1[i] + e2[i];
    return { emb: l2(t), crop: alCv.toDataURL("image/jpeg", 0.8) };
  }

  /* ---------------------------------------------------------------- matching ---- */
  function match(db, emb, threshold) {
    // best template per person, best person first
    const best = new Map();
    for (const p of db) {
      let s = 0; for (let i = 0; i < 128; i++) s += p.emb[i] * emb[i];
      if (!best.has(p.name) || s > best.get(p.name)) best.set(p.name, s);
    }
    const ranked = [...best.entries()].sort((a, b) => b[1] - a[1]);
    if (!ranked.length) return { name: UNKNOWN, sim: 0, ranked };
    const [name, sim] = ranked[0];
    return { name: sim >= threshold ? name : UNKNOWN, sim, ranked };
  }

  /* ------------------------------------------------ live tracking + voting ---- */
  function thumb(face) {
    // 16x16 normalised gray patch from the last detect() canvas: "is this still the same face?"
    const v = new Float32Array(256), px = lastPixels, k = lastK;
    if (!px) return v;
    const x0 = face.x * k, y0 = face.y * k, w = face.w * k, h = face.h * k;
    let mean = 0;
    for (let gy = 0; gy < 16; gy++) for (let gx = 0; gx < 16; gx++) {
      const x = Math.min(S - 1, Math.max(0, Math.round(x0 + (gx + 0.5) * w / 16)));
      const y = Math.min(S - 1, Math.max(0, Math.round(y0 + (gy + 0.5) * h / 16)));
      const j = 4 * (y * S + x);
      const g = 0.299 * px[j] + 0.587 * px[j + 1] + 0.114 * px[j + 2];
      v[gy * 16 + gx] = g; mean += g;
    }
    mean /= 256; for (let i = 0; i < 256; i++) v[i] -= mean;
    return l2(v);
  }

  class Live {
    constructor({ window = 5, recogEvery = 3, iouThr = 0.3, jumpIou = 0.5, maxMissed = 8 } = {}) {
      Object.assign(this, { window, recogEvery, iouThr, jumpIou, maxMissed });
      this.tracks = []; this.next = 1; this.embedded = 0;
    }
    vote(t) {
      const known = t.votes.filter(v => v[0] !== UNKNOWN);
      if (known.length) {
        const counts = new Map();
        for (const [n] of known) counts.set(n, (counts.get(n) || 0) + 1);
        const [name, count] = [...counts.entries()].sort((a, b) => b[1] - a[1])[0];
        if (count * 2 >= t.votes.length) {
          const sims = known.filter(v => v[0] === name).map(v => v[1]);
          return [name, sims.reduce((a, b) => a + b, 0) / sims.length];
        }
      }
      return [UNKNOWN, t.votes.reduce((a, v) => a + v[1], 0) / Math.max(1, t.votes.length)];
    }
    async process(source, faces, db, threshold) {
      const free = [...this.tracks], shown = [];
      const order = faces.map((f, i) => i).sort((a, b) => faces[b].w * faces[b].h - faces[a].w * faces[a].h);
      for (const i of order) {
        const f = faces[i], th = thumb(f);
        let t = null, best = 0;
        for (const c of free) { const o = iou(c.box, f); if (o > best) { best = o; t = c; } }
        let need = true;
        if (t && best >= this.iouThr) {
          free.splice(free.indexOf(t), 1);
          let same = 0; for (let m = 0; m < 256; m++) same += th[m] * t.thumb[m];
          need = !t.last || t.since + 1 >= this.recogEvery || best < this.jumpIou || same < 0.8;
        } else {
          t = { id: this.next++, votes: [], since: 0, last: null, label: UNKNOWN, sim: 0, missed: 0, thumb: th };
          this.tracks.push(t);
        }
        t.box = f; t.missed = 0;
        if (need) {
          const r = match(db, await embed(source, f), threshold);
          this.embedded++;
          t.last = r; t.since = 0; t.thumb = th;
          t.votes.push([r.name, r.sim]); if (t.votes.length > this.window) t.votes.shift();
          [t.label, t.sim] = this.vote(t);
        } else t.since++;
        shown.push({ box: f, name: t.label, sim: t.sim, track: t.id });
      }
      for (const t of free) t.missed++;
      this.tracks = this.tracks.filter(t => t.missed <= this.maxMissed);
      return shown;
    }
  }

  return { load, detect, embed, template, match, Live, iou, similarity, UNKNOWN, REC_ID, ready: () => !!(det && rec) };
})();
