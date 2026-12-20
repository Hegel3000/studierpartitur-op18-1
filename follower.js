/* Follows a recording while it plays (online time warping against the reference features of tools/ref_features.py).
   Web Worker: {start: {ref, duration}} once per track, then {audio: Float32Array mono 22050 Hz, pos: seconds in the track}.
   It answers with {bars: [[track time, bar], …]}: the current bar and the next ones. Also usable from node for tests. */
(function () {
  "use strict";
  let A;
  if (typeof module !== "undefined" && module.exports) A = require("./aligner.js");
  else { self.ALIGNER_PARTS = true; importScripts("aligner.js"); A = self.ALIGNER; }
  const { SR, NFFT, HOP, LO, NB } = A, STEP = HOP / SR;
  const FORGET = 0.99;                          // how much the past weighs: about the last ten seconds

  const chromaBins = tune => {
    const pc = new Int8Array(NB), w = new Float64Array(NB);
    for (let b = 0; b < NB; b++) {
      const midi = 69 + 12 * Math.log2((LO + b) * SR / NFFT / 440) - tune, dev = midi - Math.round(midi);
      pc[b] = ((Math.round(midi) % 12) + 12) % 12; w[b] = Math.exp(-0.5 * (dev / 0.25) ** 2);
    }
    return { pc, w, tune };
  };

  function follower(ref, duration) {
    const sections = {}; Object.keys(ref.sections).forEach(k => sections[k] = { f: A.bytes(ref.sections[k].f), marks: ref.sections[k].marks });
    const all = ref.orders.map(o => ({ o, r: A.reference(ref, o, sections) }));
    const buf = new Float32Array(SR * 4);
    let start = 0, len = 0, next = 0;           // buf holds the track from second `start`, `len` samples; next frame
    let k0 = null, paths = null, loud = 0, peak = 0, midway = false;
    let bins = chromaBins(0), tunes = [], frames = 0;

    /* repeat schemes whose length fits the track: the recording is at most this much faster or slower than the reference */
    function begin(k) {
      if (midway) k = Math.round(1 / STEP);       // switched on during the movement: the music began about a second in
      const left = Math.max(10, duration / STEP - k - 20);
      let fit = all.map(x => ({ x, rho: x.r.n / left })).filter(v => v.rho > 0.72 && v.rho < 1.38);
      if (!fit.length) fit = all.map(x => ({ x, rho: x.r.n / left })).sort((a, b) => Math.abs(Math.log(a.rho)) - Math.abs(Math.log(b.rho))).slice(0, 2);
      k0 = k;
      paths = fit.map(({ x, rho }) => ({ r: x.r, rho: Math.min(1.38, Math.max(0.72, rho)), order: x.o.join(""), D: null, D2: null, L: null, L2: null, C: null, est: null, away: 0, value: 0 }));
    }

    const costs = (r, chroma, quiet, lo, hi, out) => {
      const c = r.c;
      for (let j = lo; j <= hi; j++) {
        let dot = 0; const p = j * 12;
        for (let q = 0; q < 12; q++) dot += chroma[q] * c[p + q];
        out[j] = quiet ? (r.quiet[j] ? 0.15 : 0.7) : r.quiet[j] ? 0.7 : 1 - dot;
      }
    };

    /* one frame of the recording advances every scheme's warping column */
    function advance(p, k, chroma, quiet) {
      const n = p.r.n, centre = Math.round((k - k0) * p.rho), band = Math.max(250, Math.round(0.1 * n));
      const lo = Math.max(0, Math.min(n - 1, centre - band));
      // from the top of the movement the position is roughly known: in the first half minute do not look far ahead
      const early = !midway && k - k0 < 300 ? Math.round((k - k0) * p.rho * 1.15) + 4 : Infinity;
      const hi = Math.max(lo, Math.min(n - 1, centre + band, early));
      const C = new Float32Array(n); costs(p.r, chroma, quiet, lo, hi, C);
      const D = new Float64Array(n).fill(Infinity), L = new Float64Array(n);
      if (!p.D) {                               // start, or after a jump: anywhere near where the time says
        for (let j = lo; j <= hi; j++) { D[j] = C[j] + 0.6 * Math.abs(j - centre) / band; L[j] = 1; }
      } else {
        const from = (src, len, j, extra, w) => {   // candidate path ending at j
          const v = src[j]; if (v === Infinity) return;
          const d = FORGET * v + extra, l = FORGET * len[j] + w;
          if (d / l < bestV) { bestV = d / l; bd = d; bl = l; }
        };
        let bestV, bd, bl;
        for (let j = lo; j <= hi; j++) {
          bestV = Infinity;
          if (j >= 1) from(p.D, p.L, j - 1, C[j], 1);                                        // same speed
          if (j >= 2) from(p.D, p.L, j - 2, C[j] + C[j - 1 >= lo ? j - 1 : j], 2);   // reference twice as fast
          if (j >= 1 && p.D2) from(p.D2, p.L2, j - 1, C[j] + (p.C ? p.C[j] || C[j] : C[j]), 2);      // twice as slow
          from(p.D, p.L, j, C[j] + 0.04, 1);                                                  // waiting
          if (bestV < Infinity) { D[j] = bd; L[j] = bl; }
        }
      }
      let best = lo, value = Infinity;
      for (let j = lo; j <= hi; j++) {
        if (D[j] === Infinity) continue;
        const v = D[j] / L[j] + 0.05 * Math.abs(j - centre) / band;
        if (v < value) { value = v; best = j; }
      }
      p.D2 = p.D; p.L2 = p.L; p.D = D; p.L = L; p.C = C; p.value = value;
      if (p.est == null) p.est = best;
      else {
        const guess = p.est + p.rho, off = best - guess;
        if (Math.abs(off) < 25) { p.est = guess + 0.15 * off; p.away = 0; }          // gentle correction
        else if (++p.away > 15) { p.est = best; p.away = 0; }                        // a clear jump for 1.5 s: follow it
        else p.est = guess;
      }
      p.est = Math.max(0, Math.min(n - 1, p.est));
    }

    function frame(k, x) {
      const sp = A.spectra(x), mags = sp.mags;
      let lg = 0, sum = 0; for (let b = 0; b < NB; b++) { const v = mags[b] + 1e-9; lg += Math.log(v); sum += v; if (v > peak) peak = v; }
      let e = 0; for (let i = NFFT / 2 - (HOP >> 1); i < NFFT / 2 + (HOP >> 1); i++) e += x[i] * x[i];
      const rms = Math.sqrt(e / HOP), flat = Math.exp(lg / NB) / (sum / NB);
      loud = Math.max(rms, loud * 0.999);
      const sounds = rms > Math.max(0.0003, 0.03 * loud) && flat < 0.6;
      if (k0 == null && !sounds) return null;   // silence or hiss before the music
      if (k0 == null) begin(k);

      if (frames < 300 && sounds && frames++ % 10 === 0) {         // pitch standard, from the first half minute
        let top = null;
        for (let t = -5; t <= 5; t++) {
          const c = chromaBins(t / 10), v = new Float64Array(12);
          for (let b = 0; b < NB; b++) v[c.pc[b]] += mags[b] * c.w[b];
          tunes[t + 5] = (tunes[t + 5] || 0) + Math.max(...v) / (v.reduce((a, b) => a + b, 0) + 1e-9);
          if (!top || tunes[t + 5] > top.s) top = { s: tunes[t + 5], c };
        }
        bins = top.c;
      }
      const chroma = new Float32Array(12);
      for (let b = 0; b < NB; b++) chroma[bins.pc[b]] += mags[b] * bins.w[b];
      for (let q = 0; q < 12; q++) chroma[q] = Math.log1p(50 * chroma[q] / (peak + 1e-9));
      A.unit12(chroma, 0);
      paths.forEach(p => advance(p, k, chroma, !sounds));
      const p = paths.reduce((a, b) => b.value < a.value ? b : a);

      const marks = p.r.marks, t = k * STEP + ref.t0;
      let i = 0; while (i + 1 < marks.length && marks[i + 1][0] <= p.est) i++;
      return { bars: marks.slice(i, i + 6).map(([f, n]) => [t + (f - p.est) * STEP / p.rho, n]), order: p.order };
    }

    return {
      /* samples of the track from second `pos` on -> the latest answer or null */
      push(samples, pos) {
        const at = start + len / SR;
        if (!len || Math.abs(pos - at) > 0.3) {                 // first block, pause or jump
          start = pos; len = 0; next = Math.ceil(pos / STEP - 1e-6);
          if (paths) paths.forEach(p => { p.D = p.D2 = null; p.est = null; });
          if (pos < 1) { k0 = null; paths = null; }
          if (k0 == null) midway = pos > 8;
        }
        if (len + samples.length > buf.length) {
          const drop = len + samples.length - buf.length + SR;
          buf.copyWithin(0, drop, len); len -= drop; start += drop / SR;
        }
        buf.set(samples, len); len += samples.length;
        let out = null;
        for (;;) {
          const i = Math.round((next * STEP - start) * SR);
          if (i + NFFT > len) return out;
          if (i >= 0) out = frame(next, buf.subarray(i, i + NFFT)) || out;
          next++;
        }
      }
    };
  }

  if (typeof module !== "undefined" && module.exports) module.exports = { follower };
  else {
    let f = null;
    self.onmessage = e => {
      try {
        if (e.data.start) f = follower(e.data.start.ref, e.data.start.duration);
        else if (f) { const r = f.push(e.data.audio, e.data.pos); if (r) self.postMessage(r); }
      } catch (err) { self.postMessage({ error: String(err && err.message || err) }); }
    };
  }
})();
