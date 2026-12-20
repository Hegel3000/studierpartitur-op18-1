/* Aligns another recording to the reference features of a movement (tools/ref_features.py), audio to audio:
   chroma + onsets, dynamic time warping, every repeat scheme of the score is tried. Runs as a Web Worker
   (message {pcm: Float32Array mono 22050 Hz, ref}); also usable from node (module.exports) for tests.
   The feature definition and the warping follow tools/align.py. */
(function () {
  "use strict";
  const SR = 22050, NFFT = 8192, HOP = 2205, PEN = 0.03;
  const LO = Math.ceil(100 * NFFT / SR), HI = Math.floor(2200 * NFFT / SR), NB = HI - LO + 1;

  /* ---------- features of the recording ---------- */
  function spectra(pcm, progress) {
    const n = 1 + Math.floor((pcm.length - NFFT) / HOP), mags = new Float32Array(n * NB);
    const win = new Float64Array(NFFT), rev = new Uint16Array(NFFT), cos = new Float64Array(NFFT / 2), sin = new Float64Array(NFFT / 2);
    for (let i = 0; i < NFFT; i++) {
      win[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (NFFT - 1));
      let r = 0; for (let b = 0; b < 13; b++) r |= ((i >> b) & 1) << (12 - b); rev[i] = r;
    }
    for (let i = 0; i < NFFT / 2; i++) { cos[i] = Math.cos(-2 * Math.PI * i / NFFT); sin[i] = Math.sin(-2 * Math.PI * i / NFFT); }
    const re = new Float64Array(NFFT), im = new Float64Array(NFFT);
    for (let f = 0; f < n; f++) {
      for (let i = 0; i < NFFT; i++) { re[rev[i]] = pcm[f * HOP + i] * win[i]; im[i] = 0; }
      for (let len = 2; len <= NFFT; len <<= 1) {
        const half = len >> 1, step = NFFT / len;
        for (let s = 0; s < NFFT; s += len) for (let k = 0; k < half; k++) {
          const a = s + k, b = a + half, c = cos[k * step], d = sin[k * step];
          const xr = re[b] * c - im[b] * d, xi = re[b] * d + im[b] * c;
          re[b] = re[a] - xr; im[b] = im[a] - xi; re[a] += xr; im[a] += xi;
        }
      }
      for (let b = 0; b < NB; b++) mags[f * NB + b] = Math.hypot(re[LO + b], im[LO + b]);
      if (progress && f % 500 === 0) progress(f / n);
    }
    return { n, mags };
  }

  function chromaOf(sp) {
    let best = null;
    for (let t = -5; t <= 5; t++) {                              // pitch standard: up to half a semitone off 440 Hz
      const tune = t / 10, pc = new Int8Array(NB), w = new Float64Array(NB);
      for (let b = 0; b < NB; b++) {
        const midi = 69 + 12 * Math.log2((LO + b) * SR / NFFT / 440) - tune, dev = midi - Math.round(midi);
        pc[b] = ((Math.round(midi) % 12) + 12) % 12; w[b] = Math.exp(-0.5 * (dev / 0.25) ** 2);
      }
      const c = new Float32Array(sp.n * 12);
      let peaky = 0, max = 0;
      for (let f = 0; f < sp.n; f++) {
        const o = f * 12;
        for (let b = 0; b < NB; b++) c[o + pc[b]] += sp.mags[f * NB + b] * w[b];
        let top = 0, sum = 0; for (let k = 0; k < 12; k++) { const v = c[o + k]; sum += v; if (v > top) top = v; }
        peaky += top / (sum + 1e-9); if (top > max) max = top;
      }
      if (!best || peaky > best.peaky) best = { peaky, c, max, tune };
    }
    for (let i = 0; i < best.c.length; i++) best.c[i] = Math.log1p(50 * best.c[i] / (best.max + 1e-9));
    return best;
  }

  const percentile = (v, p) => { const s = Float32Array.from(v).sort(), x = (s.length - 1) * p / 100, i = Math.floor(x); return s[i] + (s[Math.min(s.length - 1, i + 1)] - s[i]) * (x - i); };
  function unit12(c, o) {
    let s = 0; for (let k = 0; k < 12; k++) s += c[o + k] * c[o + k];
    s = 1 / (Math.sqrt(s) + 1e-9); for (let k = 0; k < 12; k++) c[o + k] *= s;
  }

  /* -> {n, c: unit chroma (n×12), on: onset strength 0..1, quiet, a0: first frame used} */
  function features(pcm, progress) {
    const sp = spectra(pcm, progress), n = sp.n, ch = chromaOf(sp);
    let max = 0; for (let i = 0; i < sp.mags.length; i++) if (sp.mags[i] > max) max = sp.mags[i];
    const flux = new Float32Array(n), prev = new Float32Array(NB), rms = new Float32Array(n), flat = new Float32Array(n);
    for (let f = 0; f < n; f++) {
      let s = 0;
      for (let b = 0; b < NB; b++) {
        const v = Math.log1p(100 * sp.mags[f * NB + b] / (max + 1e-9));
        if (f && v > prev[b]) s += v - prev[b];
        prev[b] = v;
      }
      flux[f] = s;
      let lg = 0, sum = 0;                                        // spectral flatness: hiss is flat, strings are not
      for (let b = 0; b < NB; b++) { const v = sp.mags[f * NB + b] + 1e-9; lg += Math.log(v); sum += v; }
      flat[f] = Math.exp(lg / NB) / (sum / NB);
      let e = 0; const a = f * HOP + NFFT / 2 - (HOP >> 1), z = f * HOP + NFFT / 2 + (HOP >> 1);
      for (let i = a; i < z; i++) e += pcm[i] * pcm[i];
      rms[f] = Math.sqrt(e / (z - a));
    }
    const sm = new Float32Array(n); for (let i = 0; i < n; i++) sm[i] = ((flux[i - 1] || 0) + flux[i] + (flux[i + 1] || 0)) / 3;
    const top = percentile(sm, 98) + 1e-9, thr = percentile(rms, 95) * 0.02;
    const sounds = f => rms[f] > thr && flat[f] < 0.6;             // silence and hiss before or after the music do not count
    let first = 0; while (first < n && !sounds(first)) first++;
    let last = n - 1; while (last > 0 && !sounds(last)) last--;
    const a0 = Math.max(0, first - 2), a1 = Math.min(n, last + 12), m = a1 - a0;
    const c = ch.c.slice(a0 * 12, a1 * 12), on = new Float32Array(m), quiet = new Uint8Array(m);
    for (let i = 0; i < m; i++) { unit12(c, i * 12); on[i] = Math.min(1, sm[a0 + i] / top); quiet[i] = rms[a0 + i] < thr * 2 ? 1 : 0; }
    return { n: m, c, on, quiet, a0, tune: ch.tune };
  }

  /* ---------- reference: put the sections together in one repeat scheme ---------- */
  const bytes = s => typeof atob === "function" ? Uint8Array.from(atob(s), ch => ch.charCodeAt(0)) : new Uint8Array(Buffer.from(s, "base64"));
  function reference(ref, order, sections) {
    let n = 0; order.forEach(l => n += sections[l].f.length / 14);
    const c = new Float32Array(n * 12), on = new Float32Array(n), quiet = new Uint8Array(n), marks = [];
    let off = 0;
    order.forEach(l => {
      const s = sections[l], m = s.f.length / 14;
      for (let i = 0; i < m; i++) {
        for (let k = 0; k < 12; k++) c[(off + i) * 12 + k] = s.f[i * 14 + k];
        unit12(c, (off + i) * 12);
        on[off + i] = s.f[i * 14 + 12] / 255; quiet[off + i] = s.f[i * 14 + 13];
      }
      s.marks.forEach(([f, bar]) => marks.push([off + Math.min(m - 1, Math.max(0, f)), bar]));
      off += m;
    });
    return { n, c, on, quiet, marks };
  }

  function coarse(x, k) {                                         // average k frames into one
    const n = Math.floor(x.n / k), c = new Float32Array(n * 12), on = new Float32Array(n), quiet = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      let q = 0;
      for (let j = i * k; j < i * k + k; j++) { for (let p = 0; p < 12; p++) c[i * 12 + p] += x.c[j * 12 + p]; on[i] = Math.max(on[i], x.on[j]); q += x.quiet[j]; }
      unit12(c, i * 12); quiet[i] = q * 2 > k ? 1 : 0;
    }
    return { n, c, on, quiet, marks: x.marks && x.marks.map(([f, bar]) => [Math.min(n - 1, Math.floor(f / k)), bar]) };
  }

  /* ---------- dynamic time warping: recording a (rows) against reference b (columns) ---------- */
  function dtw(a, b) {
    const n = a.n, m = b.n, bp = new Uint8Array(n * m), ac = a.c, bc = b.c;
    let prev = new Float64Array(m + 1).fill(Infinity), row = new Float64Array(m + 1).fill(Infinity);
    prev[0] = 0;
    for (let i = 0; i < n; i++) {
      const o = i * 12, aon = a.on[i], rest = a.quiet[i] ? 0.15 : 0.7;
      row[0] = Infinity;
      for (let j = 0; j < m; j++) {
        const p = j * 12;
        let cost = b.quiet[j] ? rest : 1 - (ac[o] * bc[p] + ac[o + 1] * bc[p + 1] + ac[o + 2] * bc[p + 2] + ac[o + 3] * bc[p + 3] + ac[o + 4] * bc[p + 4] + ac[o + 5] * bc[p + 5]
          + ac[o + 6] * bc[p + 6] + ac[o + 7] * bc[p + 7] + ac[o + 8] * bc[p + 8] + ac[o + 9] * bc[p + 9] + ac[o + 10] * bc[p + 10] + ac[o + 11] * bc[p + 11]);
        cost += 0.25 * Math.abs(aon - b.on[j]);
        let best = prev[j], k = 0;
        const up = prev[j + 1] + PEN, left = row[j] + PEN;
        if (up < best) { best = up; k = 1; }
        if (left < best) { best = left; k = 2; }
        row[j + 1] = cost + best; bp[i * m + j] = k;
      }
      const t = prev; prev = row; row = t;
    }
    const first = new Int32Array(m).fill(-1);                     // first recording frame of every reference frame
    let i = n - 1, j = m - 1, len = 0;
    while (i >= 0 && j >= 0) {
      first[j] = i; len++;
      const k = bp[i * m + j];
      if (k !== 2) i--;
      if (k !== 1) j--;
    }
    for (let q = m - 1, last = 0; q >= 0; q--) { if (first[q] < 0) first[q] = last; else last = first[q]; }
    return { cost: prev[m] / len, first };
  }

  const median = v => { const s = v.slice().sort((x, y) => x - y), h = s.length >> 1; return s.length % 2 ? s[h] : (s[h - 1] + s[h]) / 2; };
  function tempo(times, marks) {                                  // bar length relative to the reference, and its local median
    const r = [];
    for (let k = 0; k + 1 < marks.length; k++) r.push(Math.log(Math.max(times[k + 1] - times[k], 0.2) / Math.max(1, marks[k + 1][0] - marks[k][0])));
    return { r, med: r.map((_, k) => median(r.slice(Math.max(0, k - 4), k + 5))) };
  }
  function match(rec, ref) {
    const d = dtw(rec, ref), times = ref.marks.map(([f]) => d.first[f]), t = tempo(times, ref.marks);
    // a wrong repeat scheme shows up as a few absurdly long or short bars
    let u = 0; t.r.forEach((v, k) => u += Math.max(0, Math.abs(v - t.med[k]) - Math.log(1.5)));
    u /= Math.max(1, t.r.length);
    return { cost: d.cost, score: d.cost + 2 * u, times };
  }

  function smooth(times, marks) {                                 // bars squeezed to almost nothing take their neighbours' time
    const t = times.slice(), { med } = tempo(t, marks), len = k => Math.max(1, marks[k + 1][0] - marks[k][0]);
    const bad = med.map((v, k) => t[k + 1] - t[k] < 0.35 * Math.exp(v) * len(k));
    for (let k = 0; k < bad.length; k++) {
      if (!bad[k]) continue;
      let e = k; while (bad[e + 1]) e++;
      const k0 = Math.max(0, k - 2), k1 = Math.min(t.length - 1, e + 3);
      let plain = true; for (let i = k0; i < k1; i++) plain = plain && marks[i + 1][1] === marks[i][1] + 1;
      if (plain) {
        const total = marks[k1][0] - marks[k0][0], a = t[k0], b = t[k1];
        for (let i = k0 + 1; i < k1; i++) t[i] = a + (b - a) * (marks[i][0] - marks[k0][0]) / total;
      }
      k = e;
    }
    return t;
  }

  /* -> {order, cost, tune, anchors: [[seconds, bar], …]} */
  function align(pcm, ref, progress) {
    const say = progress || (() => { });
    const rec = features(pcm, p => say(0.6 * p));
    const sections = {}; Object.keys(ref.sections).forEach(k => sections[k] = { f: bytes(ref.sections[k].f), marks: ref.sections[k].marks });
    let orders = ref.orders;
    if (orders.length > 8) {                                      // many repeat schemes: shortlist them at half the frame rate
      const half = coarse(rec, 2);
      const ranked = orders.map((o, i) => { const s = match(half, coarse(reference(ref, o, sections), 2)).score; say(0.6 + 0.2 * (i + 1) / orders.length); return { o, s }; })
        .sort((x, y) => x.s - y.s);
      orders = ranked.filter((x, i) => i < 8 && x.s <= ranked[0].s * 1.3).map(x => x.o);
    }
    let best = null;
    orders.forEach((o, i) => {
      say(0.8 + 0.2 * i / orders.length);
      const r = reference(ref, o, sections), res = match(rec, r);
      if (!best || res.score < best.score) best = Object.assign(res, { order: o, marks: r.marks });
    });
    const t = smooth(best.times, best.marks);
    return {
      order: best.order.join(""), cost: Math.round(best.cost * 1e4) / 1e4, tune: rec.tune,
      anchors: t.map((i, k) => [Math.round((ref.t0 + (rec.a0 + i) * ref.step) * 100) / 100, best.marks[k][1]])
    };
  }

  const core = { align, spectra, reference, bytes, unit12, SR, NFFT, HOP, LO, NB };   // the parts live.js builds on
  if (typeof module !== "undefined" && module.exports) module.exports = core;
  else if (self.ALIGNER_PARTS) self.ALIGNER = core;
  else self.onmessage = e => {
    try {
      let sent = 0;
      const res = align(e.data.pcm, e.data.ref, p => { if (p - sent > 0.02) { sent = p; self.postMessage({ progress: p }); } });
      self.postMessage({ result: res });
    } catch (err) { self.postMessage({ error: String(err && err.message || err) }); }
  };
})();
