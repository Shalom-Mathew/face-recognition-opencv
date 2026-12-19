// Replay of a recorded run (data.js). Everything here is client-side.
(() => {
  const D = window.DEMO;
  const $ = (id) => document.getElementById(id);
  const ACCENT = "var(--text)", UNKNOWN = "var(--muted)";  // SVG fills follow the theme; the photo canvas uses white boxes on a black halo
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const pretty = (n) => n === "Unknown" ? "Unknown" : n.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());

  $("meta").textContent = `Recorded ${D.recorded_at.replace("T", " ")} · ${D.machine}`;

  // ---- KPIs ---------------------------------------------------------------
  const faces = D.photos.flatMap((p) => p.faces);
  const known = faces.filter((f) => f.name !== "Unknown").length;
  const med = (a) => { const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; };
  const kpis = [
    [`${faces.length}`, `faces in ${D.photos.length} test photos`],
    [`${known} / ${known}`, `enrolled people named correctly, ${faces.length - known} stranger flagged Unknown`],
    [`${Math.round(med(D.photos.map((p) => p.total_ms)))} ms`, "median time per photo (detect + embed + match)"],
    [`${(D.video.length_s / D.video.processing_s).toFixed(1)}×`, "faster than real time on the video"],
  ];
  $("kpis").innerHTML = kpis.map(([v, l]) => `<div class="kpi"><div class="v">${v}</div><div class="l">${l}</div></div>`).join("");

  // ---- photo explorer ---------------------------------------------------
  const thr = $("thr"), thrOut = $("thrOut"), canvas = $("photo"), ctx = canvas.getContext("2d");
  thr.value = D.threshold;
  let current = 0;
  const imgs = D.photos.map((p) => { const i = new Image(); i.src = p.src; return i; });

  $("thumbs").innerHTML = D.photos.map((p, i) =>
    `<button role="tab" aria-selected="${i === 0}" data-i="${i}" title="${esc(p.file)}"><img src="${p.src}" alt="${esc(p.file)}"></button>`).join("");
  $("thumbs").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    current = +b.dataset.i;
    document.querySelectorAll("#thumbs button").forEach((x) => x.setAttribute("aria-selected", x === b));
    render();
  });
  thr.addEventListener("input", render);

  function decide(face, t) {
    const [best, sim] = face.candidates[0] || [null, 0];
    return sim >= t ? best : "Unknown";
  }

  function drawPhoto(p, t) {
    const img = imgs[current];
    if (!img.complete) { img.onload = () => render(); return; }
    canvas.width = img.naturalWidth; canvas.height = img.naturalHeight;
    ctx.drawImage(img, 0, 0);
    const lw = Math.max(2, Math.round(canvas.width / 300));
    p.faces.forEach((f) => {
      const name = decide(f, t), isKnown = name !== "Unknown";
      const [x, y, w, h] = f.box;
      ctx.lineWidth = lw + 3; ctx.strokeStyle = "#000"; ctx.setLineDash(isKnown ? [] : [10, 7]);
      ctx.strokeRect(x, y, w, h);
      ctx.lineWidth = lw; ctx.strokeStyle = "#fff"; ctx.strokeRect(x, y, w, h); ctx.setLineDash([]);
      const label = `${isKnown ? "" : "? "}${pretty(name)} ${f.candidates[0][1].toFixed(2)}`;
      ctx.font = `600 ${Math.max(12, Math.round(canvas.width / 55))}px system-ui, sans-serif`;
      const tw = ctx.measureText(label).width + 10, th = Math.max(18, Math.round(canvas.width / 40));
      const lx = Math.min(Math.max(0, x), canvas.width - tw), ly = Math.max(th, y);
      ctx.fillStyle = isKnown ? "#fff" : "#000"; ctx.fillRect(lx, ly - th, tw, th);
      ctx.lineWidth = 1; ctx.strokeStyle = isKnown ? "#000" : "#fff"; ctx.strokeRect(lx, ly - th, tw, th);
      ctx.fillStyle = isKnown ? "#000" : "#fff"; ctx.fillText(label, lx + 5, ly - th * 0.28);
    });
  }

  function render() {
    const p = D.photos[current], t = +thr.value;
    thrOut.textContent = t.toFixed(3);
    drawPhoto(p, t);
    const names = p.faces.map((f) => decide(f, t));
    const nk = names.filter((n) => n !== "Unknown").length;
    $("photoStats").innerHTML = `<span><b>${p.faces.length}</b> face${p.faces.length === 1 ? "" : "s"}</span><span><b>${nk}</b> recognized</span>` +
      `<span><b>${p.faces.length - nk}</b> unknown</span><span><b>${p.total_ms}</b> ms total</span><span class="mono">${p.w}×${p.h}</span>`;
    const changed = p.faces.filter((f, i) => names[i] !== f.name).length;
    $("photoStats").innerHTML += changed
      ? `<span class="warn">${changed} decision${changed > 1 ? "s differ" : " differs"} from the recorded run at ${D.threshold}: ` +
        `${t < D.threshold ? "too loose, a stranger gets someone's name" : "too strict, a known person becomes Unknown"}</span>` : "";
    const st = [["detect (YuNet)", p.timings.detect_ms], ["embed (SFace)", p.timings.embed_ms], ["match (cosine)", p.timings.match_ms]];
    const mx = Math.max(...st.map((s) => s[1]), 1);
    $("stageBars").innerHTML = st.map(([l, v]) =>
      `<div class="bar"><span>${l}</span><span class="track"><span class="fill" style="width:${(100 * v / mx).toFixed(1)}%"></span></span><span class="num">${v.toFixed(1)} ms</span></div>`).join("");
    $("faceCards").innerHTML = p.faces.map((f, i) => {
      const name = names[i], unk = name === "Unknown", sim = f.candidates[0][1];
      const pct = (v) => Math.max(0, Math.min(100, v * 100));
      const runners = f.candidates.slice(1, 3).map(([n, s]) => `${pretty(n)} ${s.toFixed(2)}`).join(" · ");
      return `<div class="face ${unk ? "unknown" : ""}"><img src="${f.crop}" alt="face ${i + 1}">
        <div><div class="name">${pretty(name)}</div>
        <div class="simrow" title="similarity ${sim.toFixed(3)} vs threshold ${t.toFixed(3)}"><span class="fill" style="width:${pct(sim)}%"></span><span class="thr" style="left:${pct(t)}%"></span></div>
        <div class="small">best match ${pretty(f.candidates[0][0])} ${sim.toFixed(3)} · detector ${f.det.toFixed(2)}<br>runner-ups: ${runners}</div></div></div>`;
    }).join("");
  }
  render();

  // ---- gallery + heatmap -------------------------------------------------
  $("gallery").innerHTML = D.gallery.map((g) =>
    `<figure><img src="${g.crop}" alt="${esc(pretty(g.name))}"><figcaption>${esc(pretty(g.name))}</figcaption></figure>`).join("");
  const P = D.people;
  let hm = `<table class="hm"><tr><th></th>${P.map((n) => `<th>${esc(pretty(n).split(" ")[0])}</th>`).join("")}</tr>`;
  D.sim_matrix.forEach((row, i) => {
    hm += `<tr><th class="row">${esc(pretty(P[i]).split(" ")[0])}</th>` + row.map((v) => {
      if (v === null) return `<td title="only one photo enrolled" style="background:var(--surface-2)">n/a</td>`;
      const a = Math.max(0.05, v);
      return `<td style="background:rgba(var(--hm),${a.toFixed(2)});color:${a > 0.5 ? "var(--on-hm)" : "var(--text)"}">${v.toFixed(2)}</td>`;
    }).join("") + "</tr>";
  });
  $("heatmap").innerHTML = hm + "</table>";

  // ---- video replay ------------------------------------------------------
  const V = D.video, vf = $("vframe"), seek = $("vseek"), playBtn = $("play");
  $("videoMeta").textContent = `A ${V.length_s.toFixed(0)} s slideshow of the test photos at ${V.fps} fps, every ${V.every}th frame analysed: ` +
    `processed in ${V.processing_s} s (${V.median_ms} ms median per analysed frame).`;
  seek.max = V.frames.length - 1; seek.value = 0;
  let vi = 0, timer = null;
  const showFrame = (i) => { vi = i; const f = V.frames[i]; vf.src = f.src; seek.value = i;
    $("vtime").textContent = `t=${f.t.toFixed(1)}s · ${f.names.length ? f.names.map(pretty).join(", ") : "no faces"}`; drawWho(f.t); };
  seek.addEventListener("input", () => { stop(); showFrame(+seek.value); });
  const stop = () => { clearInterval(timer); timer = null; playBtn.textContent = "▶ Play"; };
  playBtn.addEventListener("click", () => {
    if (timer) return stop();
    playBtn.textContent = "❚❚ Pause";
    timer = setInterval(() => showFrame((vi + 1) % V.frames.length), 600);
  });

  const whoNames = [...new Set(V.timeline.map((r) => r.name))].sort((a, b) => (a === "Unknown") - (b === "Unknown") || a.localeCompare(b));
  function drawWho(cursor) {
    const W = 420, rowH = 26, left = 110, H = whoNames.length * rowH + 30;
    const x = (t) => left + (W - left - 10) * t / V.length_s;
    let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Who appears when">`;
    whoNames.forEach((n, i) => {
      const y = 10 + i * rowH;
      s += `<text x="${left - 8}" y="${y + 14}" text-anchor="end">${esc(pretty(n))}</text>`;
      s += `<rect x="${left}" y="${y + 3}" width="${W - left - 10}" height="16" rx="4" fill="var(--surface-2)"/>`;
      V.timeline.filter((r) => r.name === n).forEach((r) => {
        s += `<rect x="${x(r.t) - 3}" y="${y + 3}" width="7" height="16" rx="2" fill="${n === "Unknown" ? UNKNOWN : ACCENT}"><title>${esc(pretty(n))} at ${r.t}s, similarity ${r.sim}</title></rect>`;
      });
    });
    for (let t = 0; t <= V.length_s; t += 5) s += `<text x="${x(t)}" y="${H - 4}" text-anchor="middle">${t}s</text>`;
    if (cursor !== undefined) s += `<line x1="${x(cursor)}" x2="${x(cursor)}" y1="6" y2="${H - 16}" stroke="var(--text)" stroke-width="1.5"/>`;
    $("whoWhen").innerHTML = s + "</svg>";
  }
  showFrame(0);

  // ---- benchmark ---------------------------------------------------------
  const B = D.benchmark;
  $("benchMeta").textContent = `Same ${B.w}×${B.h} photo, 10 runs per setting, median, on a laptop that was also running other work (expect some noise). Detection is capped at the given longest side; all settings still find the same ${B.rows[0].faces} faces.`;
  (() => {
    const W = 460, H = 220, l = 44, b = 34, mx = Math.max(...B.rows.map((r) => r.median_ms)) * 1.15;
    const bw = (W - l - 10) / B.rows.length;
    let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Latency by input size">`;
    for (let g = 0; g <= mx; g += 50) { const y = H - b - (H - b - 10) * g / mx;
      s += `<line x1="${l}" x2="${W - 10}" y1="${y}" y2="${y}" stroke="var(--grid)"/><text x="${l - 6}" y="${y + 4}" text-anchor="end">${g}</text>`; }
    B.rows.forEach((r, i) => {
      const h = (H - b - 10) * r.median_ms / mx, x0 = l + i * bw + bw * 0.2, y = H - b - h;
      const isDefault = r.max_side === 1280;
      s += `<rect x="${x0}" y="${y}" width="${bw * 0.6}" height="${h}" rx="4" fill="${isDefault ? "var(--accent-strong)" : "var(--bar)"}"><title>${r.max_side}px: ${r.median_ms} ms</title></rect>`;
      s += `<text x="${x0 + bw * 0.3}" y="${y - 5}" text-anchor="middle" style="fill:var(--text);font-weight:600">${Math.round(r.median_ms)} ms</text>`;
      s += `<text x="${x0 + bw * 0.3}" y="${H - b + 15}" text-anchor="middle">${r.max_side}px${isDefault ? " ★" : ""}</text>`;
      s += `<text x="${x0 + bw * 0.3}" y="${H - b + 28}" text-anchor="middle">${(1000 / r.median_ms).toFixed(1)}/s</text>`;
    });
    $("bench").innerHTML = s + `</svg><p class="hint">★ = default cap used by the app. Bottom row = photos per second.</p>`;
  })();
})();
