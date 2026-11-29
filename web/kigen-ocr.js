// kigen-ocr — tiny OCR for Japanese expiry dates (賞味期限 / 消費期限). MIT License.
// No dependencies. Works in browsers and Node (ES module).

// ------------------------------------------------------------------ model
// opts.wasm = false forces the plain-JS path (WebAssembly SIMD is used when available);
// opts.int8 = false keeps the wasm float GEMM instead of int8 weights x int16 activations
export async function loadModel(src, opts = {}) {
  const buf = src instanceof ArrayBuffer ? src : await (await fetch(src)).arrayBuffer();
  const hl = new DataView(buf).getUint32(0, true);
  const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hl)));
  const base = 4 + hl;
  for (const l of meta.layers) {
    if (!l.q) continue;
    const q = new Int8Array(buf, base + l.q[0], l.q[1]);
    const s = new Float32Array(buf.slice(base + l.s[0], base + l.s[0] + l.s[1] * 4));
    l.b = new Float32Array(buf.slice(base + l.b[0], base + l.b[0] + l.b[1] * 4));
    const per = q.length / s.length;
    l.q = q; l.s = s; // int8 weights, one scale per output channel
    l.w = new Float32Array(q.length);
    for (let i = 0; i < q.length; i++) l.w[i] = q[i] * s[(i / per) | 0];
  }
  if (opts.wasm !== false) meta.wa = wasmInit(meta, opts.int8 !== false);
  return meta;
}

// ------------------------------------------------------------------ WebAssembly SIMD GEMM
// web/gemm.wat, compiled and embedded by tools/build-wasm.mjs. ~4-5x faster than the JS GEMM.
const GEMM_WASM = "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";

function wasmInit(model, int8) {
  try {
    if (typeof WebAssembly !== "object" || !GEMM_WASM) return null;
    const bytes = Uint8Array.from(atob(GEMM_WASM), (c) => c.charCodeAt(0));
    if (!WebAssembly.validate(bytes)) return null; // no SIMD (very old browser)
    const inst = new WebAssembly.Instance(new WebAssembly.Module(bytes), {});
    const wa = { mem: inst.exports.mem, gemm: inst.exports.gemm, gemm8: inst.exports.gemm8,
      absmax: inst.exports.absmax, im2colq: inst.exports.im2colq, maxpool2: inst.exports.maxpool2,
      quantpad: inst.exports.quantpad, int8, top: 0 };
    // weights (rows padded to a multiple of 4) and biases live in wasm memory for good
    let need = 0;
    for (const l of model.layers) if (l.w) {
      const O4 = Math.ceil(l.shape[0] / 4) * 4;
      const K = l.w.length / l.shape[0];
      need += K * O4 * 4 + O4 * 4 + (int8 ? Math.ceil(K / 2) * O4 * 4 + O4 * 4 : 0);
    }
    wasmReserve(wa, need);
    let at = 0;
    const f = new Float32Array(wa.mem.buffer);
    for (const l of model.layers) if (l.w) {
      const O = l.shape[0], O4 = Math.ceil(O / 4) * 4, K = l.w.length / O;
      l.wofs = at; f.set(l.w, at / 4); at += O4 * K * 4;
      l.bofs = at; f.set(l.b, at / 4); at += O4 * 4;
      if (int8) { // rows of (even k, odd k) int16 pairs packed in one int32 word
        const KH = Math.ceil(K / 2), u = new Int32Array(wa.mem.buffer, at, O4 * KH);
        for (let o = 0; o < O; o++)
          for (let j = 0; j < KH; j++) {
            const lo = l.q[o * K + 2 * j], hi = 2 * j + 1 < K ? l.q[o * K + 2 * j + 1] : 0;
            u[o * KH + j] = (lo & 0xffff) | (hi << 16);
          }
        l.qofs = at; at += O4 * KH * 4;
        l.sofs = at; f.set(l.s, at / 4); at += O4 * 4;
      }
    }
    wa.top = at;
    return wa;
  } catch {
    return null;
  }
}

function wasmReserve(wa, bytes) {
  const have = wa.mem.buffer.byteLength;
  if (bytes > have) wa.mem.grow(Math.ceil((bytes - have) / 65536));
}

let WA = null; // wasm context of the model being run (set by recognize)

// float im2col buffer (K rows of P4): zeroed, in wasm memory when the wasm float GEMM will
// consume it (the int8 path builds its own, see wasmConv8)
function colBuffer(K, P4, O) {
  if (!WA) return new Float32Array(K * P4);
  wasmReserve(WA, WA.top + K * P4 * 4 + Math.ceil(O / 4) * 4 * P4 * 4 + 64);
  const col = new Float32Array(WA.mem.buffer, WA.top, K * P4);
  col.fill(0);
  return col;
}

const QMAX = 4095; // int16 activation range: keeps the int32 sums exact (see gemm.wat)

// Whole int8 convolution in wasm: input copied in and quantized once to int16 (with a zero
// border = the padding), im2col of the int16 values, int8 GEMM. kh x kw taps, column dilation
// dil, padding ph/pw. Returns out[O][Ho*Wo].
const al16 = (n) => Math.ceil(n / 16) * 16;
// pool (1 or 2): a 2 x pool max pool right after, in wasm; returns out[O][(Ho/2) * (Wo/pool)].
function wasmConv8(L, inp, C, H, W, kh, kw, ph, pw, dil, Ho, Wo, relu, pool = 0) {
  const O = L.shape[0], O4 = Math.ceil(O / 4) * 4, K = C * kh * kw, K2 = K + (K & 1);
  const P = Ho * Wo, P4 = Math.ceil(P / 4) * 4, n4 = Math.ceil(inp.length / 4) * 4;
  const Hp = H + 2 * ph, Wp = W + 2 * pw;
  const inAt = WA.top, qinAt = inAt + n4 * 4, zeroAt = qinAt + al16(C * Hp * Wp * 2) + 64;
  const qAt = zeroAt + 64, outAt = qAt + al16((K2 / 2) * P4 * 4) + 64;
  const poolAt = outAt + O4 * P4 * 4 + 64, pooled = pool ? O * (Ho >> 1) * ((Wo / pool) | 0) : 0;
  wasmReserve(WA, poolAt + pooled * 4 + 64);
  const f = new Float32Array(WA.mem.buffer, inAt, n4);
  f.set(inp);
  if (n4 > inp.length) f.fill(0, inp.length);
  new Uint8Array(WA.mem.buffer, zeroAt - 64, 128).fill(0);
  const mx = WA.absmax(inAt, n4), sa = mx > 0 ? mx / QMAX : 1;
  WA.quantpad(inAt, C, H, W, ph, pw, qinAt, 1 / sa);
  WA.im2colq(qinAt, C, Hp, Wp, kh, kw, dil, Ho, Wo, P4, qAt, zeroAt);
  WA.gemm8(L.qofs, L.sofs, sa, L.bofs, O4, K2 / 2, qAt, P4, outAt, relu ? 1 : 0);
  if (pool) {
    WA.maxpool2(outAt, O, Ho, Wo, P4, pool, poolAt);
    return new Float32Array(WA.mem.buffer, poolAt, pooled).slice();
  }
  const res = new Float32Array(WA.mem.buffer, outAt, O4 * P4);
  if (P === P4) return res.slice(0, O * P);
  const out = new Float32Array(O * P);
  for (let o = 0; o < O; o++) out.set(res.subarray(o * P4, o * P4 + P), o * P);
  return out;
}

// float GEMM of an im2col buffer: wasm SIMD when available, else plain JS
function runGemm(L, O, K, col, P, P4, relu) {
  if (!WA) {
    const out = gemm(padW(L, K), L.b, O, K, col, P, P4);
    if (relu) for (let i = 0; i < out.length; i++) if (out[i] < 0) out[i] = 0;
    return out;
  }
  const O4 = Math.ceil(O / 4) * 4, outAt = WA.top + Math.ceil(K * P4 / 4) * 16;
  WA.gemm(L.wofs, L.bofs, O4, K, WA.top, P4, outAt, relu ? 1 : 0);
  const res = new Float32Array(WA.mem.buffer, outAt, O4 * P4);
  if (P === P4) return res.slice(0, O * P);
  const out = new Float32Array(O * P);
  for (let o = 0; o < O; o++) out.set(res.subarray(o * P4, o * P4 + P), o * P);
  return out;
}

// out[O][P] = W[O4][K] * col[K][P4] + b, register-tiled 4x4. W rows padded to O4, col to P4.
function gemm(wp, b, O, K, col, P, P4) {
  const O4 = wp.length / K, out = new Float32Array(O * P);
  for (let o = 0; o < O4; o += 4) {
    const r0 = o * K, r1 = r0 + K, r2 = r1 + K, r3 = r2 + K;
    for (let p = 0; p < P4; p += 4) {
      let a00 = 0, a01 = 0, a02 = 0, a03 = 0, a10 = 0, a11 = 0, a12 = 0, a13 = 0;
      let a20 = 0, a21 = 0, a22 = 0, a23 = 0, a30 = 0, a31 = 0, a32 = 0, a33 = 0;
      for (let k = 0, ci = p; k < K; k++, ci += P4) {
        const c0 = col[ci], c1 = col[ci + 1], c2 = col[ci + 2], c3 = col[ci + 3];
        const w0 = wp[r0 + k], w1 = wp[r1 + k], w2 = wp[r2 + k], w3 = wp[r3 + k];
        a00 += w0 * c0; a01 += w0 * c1; a02 += w0 * c2; a03 += w0 * c3;
        a10 += w1 * c0; a11 += w1 * c1; a12 += w1 * c2; a13 += w1 * c3;
        a20 += w2 * c0; a21 += w2 * c1; a22 += w2 * c2; a23 += w2 * c3;
        a30 += w3 * c0; a31 += w3 * c1; a32 += w3 * c2; a33 += w3 * c3;
      }
      if (o + 3 < O && p + 3 < P) {
        let ob = o * P + p, bo = b[o];
        out[ob] = a00 + bo; out[ob + 1] = a01 + bo; out[ob + 2] = a02 + bo; out[ob + 3] = a03 + bo;
        ob += P; bo = b[o + 1];
        out[ob] = a10 + bo; out[ob + 1] = a11 + bo; out[ob + 2] = a12 + bo; out[ob + 3] = a13 + bo;
        ob += P; bo = b[o + 2];
        out[ob] = a20 + bo; out[ob + 1] = a21 + bo; out[ob + 2] = a22 + bo; out[ob + 3] = a23 + bo;
        ob += P; bo = b[o + 3];
        out[ob] = a30 + bo; out[ob + 1] = a31 + bo; out[ob + 2] = a32 + bo; out[ob + 3] = a33 + bo;
      } else { // edge tile
        const acc = [a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33];
        for (let i = 0; i < 4 && o + i < O; i++) {
          const bo = b[o + i], ob = (o + i) * P;
          for (let j = 0; j < 4 && p + j < P; j++) out[ob + p + j] = acc[i * 4 + j] + bo;
        }
      }
    }
  }
  return out;
}

function padW(L, K) { // weights padded to a multiple of 4 output rows (cached)
  if (!L.wp) {
    const O = L.shape[0], O4 = Math.ceil(O / 4) * 4;
    L.wp = new Float32Array(O4 * K);
    L.wp.set(L.w);
  }
  return L.wp;
}

function conv2d(inp, C, H, W, L) {
  const [O, , kh, kw] = L.shape, [ph, pw] = L.pad;
  const Ho = H + 2 * ph - kh + 1, Wo = W + 2 * pw - kw + 1, P = Ho * Wo, P4 = Math.ceil(P / 4) * 4;
  if (WA?.int8) return [wasmConv8(L, inp, C, H, W, kh, kw, ph, pw, 1, Ho, Wo, true), O, Ho, Wo];
  const K = C * kh * kw, col = colBuffer(K, P4, O);
  for (let c = 0; c < C; c++)
    for (let i = 0; i < kh; i++)
      for (let j = 0; j < kw; j++) {
        const row = ((c * kh + i) * kw + j) * P4;
        const x0 = Math.max(0, pw - j), x1 = Math.min(Wo, W + pw - j);
        for (let y = 0; y < Ho; y++) {
          const sy = y + i - ph;
          if (sy < 0 || sy >= H) continue;
          const so = (c * H + sy) * W - pw + j, ro = row + y * Wo;
          for (let x = x0; x < x1; x++) col[ro + x] = inp[so + x];
        }
      }
  return [runGemm(L, O, K, col, P, P4, true), O, Ho, Wo];
}

function maxpool(a, C, H, W, kh, kw) {
  const Ho = (H / kh) | 0, Wo = (W / kw) | 0, out = new Float32Array(C * Ho * Wo);
  // the model's pools (2x2, 2x1) without the generic inner loops: ~20% of recognize() before
  if (kh === 2 && (kw === 2 || kw === 1)) {
    let o = 0;
    for (let c = 0; c < C; c++)
      for (let y = 0; y < Ho; y++) {
        let r0 = (c * H + 2 * y) * W, r1 = r0 + W;
        if (kw === 2)
          for (let x = 0; x < Wo; x++, r0 += 2, r1 += 2) {
            const m0 = a[r0] > a[r0 + 1] ? a[r0] : a[r0 + 1], m1 = a[r1] > a[r1 + 1] ? a[r1] : a[r1 + 1];
            out[o++] = m0 > m1 ? m0 : m1;
          }
        else
          for (let x = 0; x < Wo; x++, r0++, r1++) out[o++] = a[r0] > a[r1] ? a[r0] : a[r1];
      }
    return [out, C, Ho, Wo];
  }
  for (let c = 0; c < C; c++)
    for (let y = 0; y < Ho; y++)
      for (let x = 0; x < Wo; x++) {
        let m = -Infinity;
        for (let i = 0; i < kh; i++)
          for (let j = 0; j < kw; j++) {
            const v = a[(c * H + y * kh + i) * W + x * kw + j];
            if (v > m) m = v;
          }
        out[(c * Ho + y) * Wo + x] = m;
      }
  return [out, C, Ho, Wo];
}

function conv1d(a, C, T, L, dil, residual) { // kernel 3 (res) or 1 (fc)
  const [O, , k] = L.shape;
  if (WA?.int8) {
    const out = wasmConv8(L, a, C, 1, T, 1, k, 0, ((k - 1) / 2) * dil, dil, 1, T, false);
    if (residual) for (let i = 0; i < out.length; i++) { const v = out[i] + a[i]; out[i] = v > 0 ? v : 0; }
    return out;
  }
  const T4 = Math.ceil(T / 4) * 4, K = C * k, col = colBuffer(K, T4, O);
  for (let c = 0; c < C; c++)
    for (let t = 0; t < k; t++) {
      const off = (t - (k - 1) / 2) * dil, row = (c * k + t) * T4;
      const lo = Math.max(0, -off), hi = Math.min(T, T - off);
      for (let x = lo; x < hi; x++) col[row + x] = a[c * T + x + off];
    }
  const out = runGemm(L, O, K, col, T, T4, false);
  if (residual) for (let i = 0; i < out.length; i++) { const v = out[i] + a[i]; out[i] = v > 0 ? v : 0; }
  return out;
}

// x: Float32Array(32*w) in [0,1] -> {text, conf, probs}
export function recognize(model, x, w) {
  WA = model.wa ?? null;
  let a = x, C = 1, H = model.h, W = w;
  const Ls = model.layers;
  for (let li = 0; li < Ls.length; li++) {
    const l = Ls[li], nx = Ls[li + 1];
    // conv + 2x2 / 2x1 pool in one wasm call (no full-size conv output copied out)
    if (l.op === "conv2d" && WA?.int8 && nx?.op === "maxpool" && nx.k[0] === 2 && (nx.k[1] === 1 || nx.k[1] === 2)) {
      const [O, , kh, kw] = l.shape, [ph, pw] = l.pad, Ho = H + 2 * ph - kh + 1, Wo = W + 2 * pw - kw + 1;
      a = wasmConv8(l, a, C, H, W, kh, kw, ph, pw, 1, Ho, Wo, true, nx.k[1]);
      C = O; H = Ho >> 1; W = (Wo / nx.k[1]) | 0; li++;
      continue;
    }
    if (l.op === "conv2d") [a, C, H, W] = conv2d(a, C, H, W, l);
    else if (l.op === "maxpool") [a, C, H, W] = maxpool(a, C, H, W, l.k[0], l.k[1]);
    else if (l.op === "res1d") a = conv1d(a, C, W, l, l.dil, true);
    else { a = conv1d(a, C, W, l, 1, false); C = l.shape[0]; }
  }
  // a: (V,T) logits -> greedy CTC
  const V = C, T = W, vocab = model.vocab;
  const ch = [], pr = [], ps = [];
  let prev = 0, confSum = 0, n = 0, minConf = 1;
  // argmax per time step, scanning the (V, T) logits row by row (contiguous reads)
  const bestV = new Int32Array(T), bestL = a.slice(0, T);
  for (let v = 1; v < V; v++) {
    const r = v * T;
    for (let t = 0; t < T; t++) if (a[r + t] > bestL[t]) { bestL[t] = a[r + t]; bestV[t] = v; }
  }
  // 初 vs 末 (dekad start vs month end, 20 days apart), and the Korean 초 vs 말 and 상(순) vs
  // 하(순): highest probability of each over the steps where either one wins; the closest pair
  let shomatsu = null;
  for (const [c1, c2] of [["初", "末"], ["초", "말"], ["상", "하"]]) {
    const iSho = vocab.indexOf(c1), iMatsu = vocab.indexOf(c2);
    if (iSho < 0 || iMatsu < 0) continue;
    let pair = null;
    for (let t = 0; t < T; t++) {
      if (bestV[t] !== iSho && bestV[t] !== iMatsu) continue;
      let sum = 0;
      for (let v = 0; v < V; v++) sum += Math.exp(a[v * T + t] - bestL[t]);
      const p1 = Math.exp(a[iSho * T + t] - bestL[t]) / sum, p2 = Math.exp(a[iMatsu * T + t] - bestL[t]) / sum;
      pair ??= { sho: 0, matsu: 0 };
      pair.sho = Math.max(pair.sho, p1); pair.matsu = Math.max(pair.matsu, p2);
    }
    if (pair && (!shomatsu || Math.abs(pair.sho - pair.matsu) < Math.abs(shomatsu.sho - shomatsu.matsu))) shomatsu = pair;
  }
  for (let t = 0; t < T; t++) {
    const best = bestV[t], bv = bestL[t];
    if (best !== 0 && best !== prev) { // softmax only where a character is emitted
      let sum = 0;
      for (let v = 0; v < V; v++) sum += Math.exp(a[v * T + t] - bv);
      const p = 1 / sum;
      ch.push(vocab[best]); pr.push(p); ps.push((t + 0.5) / T); confSum += p; n++; if (p < minConf) minConf = p;
    }
    prev = best;
  }
  // collapse whitespace; probs[i] / pos[i] stay aligned with [...text][i]
  // (pos = where the character was emitted, as a fraction of the input width)
  let text = "";
  const probs = [], pos = [];
  for (let i = 0; i < ch.length; i++) {
    if (/\s/.test(ch[i])) { if (!text || /\s/.test(ch[i + 1] ?? " ")) continue; }
    for (const c of ch[i]) { text += /\s/.test(c) ? " " : c; probs.push(pr[i]); pos.push(ps[i]); }
  }
  return { text, conf: n ? confSum / n : 0, minConf: n ? minConf : 0, probs, pos, shomatsu };
}

// ------------------------------------------------------------------ preprocessing
// RGBA (ImageData-like) -> gray Float32Array (0..255)
export function toGray(img) {
  const { data, width, height } = img, g = new Float32Array(width * height);
  for (let i = 0; i < g.length; i++) g[i] = 0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2];
  return g;
}

function resizeArea(g, w, h, nw, nh) { // box-filter resize (≈ cv2.INTER_AREA)
  const tmp = new Float32Array(nw * h), out = new Float32Array(nw * nh);
  const sx = w / nw, sy = h / nh;
  // (rows outer: reads along memory; same sums in the same order as columns outer)
  for (let y = 0; y < h; y++) {
    const gy = y * w, ty = y * nw;
    for (let x = 0; x < nw; x++) {
      const x0 = x * sx, x1 = x0 + sx;
      let acc = 0;
      for (let u = Math.floor(x0); u < Math.ceil(x1) && u < w; u++)
        acc += g[gy + u] * (Math.min(x1, u + 1) - Math.max(x0, u));
      tmp[ty + x] = acc / sx;
    }
  }
  for (let y = 0; y < nh; y++) {
    const y0 = y * sy, y1 = y0 + sy;
    for (let x = 0; x < nw; x++) {
      let acc = 0;
      for (let v = Math.floor(y0); v < Math.ceil(y1) && v < h; v++)
        acc += tmp[v * nw + x] * (Math.min(y1, v + 1) - Math.max(y0, v));
      out[y * nw + x] = acc / sy;
    }
  }
  return out;
}

// gray crop (w x h) -> {x, w} model input; matches gen.to_input
export function toInput(g, w, h, model) {
  const H = model.h, nw = Math.min(model.maxw, Math.max(8, Math.round(w * H / h)));
  const r = resizeArea(g, w, h, nw, H);
  // 2% / 98% points of the sorted values, by quickselect (no full sort)
  const s = Float32Array.from(r);
  const lo = kth(s, Math.floor(0.02 * (s.length - 1))), hi = kth(s, Math.floor(0.98 * (s.length - 1)));
  const d = Math.max(hi - lo, 1);
  const W4 = Math.ceil(nw / 4) * 4, x = new Float32Array(H * W4);
  for (let y = 0; y < H; y++)
    for (let i = 0; i < W4; i++) {
      const v = (r[y * nw + Math.min(i, nw - 1)] - lo) / d;
      x[y * W4 + i] = v < 0 ? 0 : v > 1 ? 1 : v;
    }
  return { x, w: W4 };
}

// ------------------------------------------------------------------ date-line detector
// Optional second model (web/kigen-det.bin, detect.py): a gray frame -> the box of the expiry-date
// line, so only that line goes to the recognizer. Load it with loadModel and pass it to
// readRegion as opts.det. Without it everything works as before.
// box padding in box heights: top/bottom, left, right (a character is emitted before its right
// edge, and a cut last digit parses as another date)
const DET_PAD = [0.25, 0.5, 0.8];
const DET_PAD2 = 0.08; // top/bottom of the confirming second read
// a read of the detected box at least this confident skips the rule-based line search
const DET_FAST_CONF = 0.9;
const DET_THR = 0.5;

function detConv(a, C, H, W, L) {
  const [O, , kh, kw] = L.shape, [ph, pw] = L.pad, dil = L.dil ?? 1;
  const Ho = H + 2 * ph - kh + 1, Wo = W + 2 * pw - dil * (kw - 1), P = Ho * Wo, P4 = Math.ceil(P / 4) * 4;
  if (WA?.int8) return [wasmConv8(L, a, C, H, W, kh, kw, ph, pw, dil, Ho, Wo, L.relu), O, Ho, Wo];
  const K = C * kh * kw, col = colBuffer(K, P4, O);
  for (let c = 0; c < C; c++)
    for (let i = 0; i < kh; i++)
      for (let j = 0; j < kw; j++) {
        const row = ((c * kh + i) * kw + j) * P4, off = j * dil - pw;
        const x0 = Math.max(0, -off), x1 = Math.min(Wo, W - off);
        for (let y = 0; y < Ho; y++) {
          const sy = y + i - ph;
          if (sy < 0 || sy >= H) continue;
          const so = (c * H + sy) * W + off, ro = row + y * Wo;
          for (let x = x0; x < x1; x++) col[ro + x] = a[so + x];
        }
      }
  return [runGemm(L, O, K, col, P, P4, L.relu), O, Ho, Wo];
}

// det model, input x (det.h rows x w) -> cell logits (det.h/4 x w/4)
export function detectLogits(det, x, w) {
  const prev = WA;
  WA = det.wa ?? null;
  try {
    let a = x, C = 1, H = det.h, W = w;
    for (const l of det.layers) {
      if (l.op === "maxpool") [a, C, H, W] = maxpool(a, C, H, W, 2, 2);
      else [a, C, H, W] = detConv(a, C, H, W, l);
    }
    return { z: a, Hc: H, Wc: W };
  } finally {
    WA = prev;
  }
}

// cell probabilities p (Hc x Wc) -> {box: [x0, y0, x1, y1] in input pixels | null, score};
// mirrors box_from_map in detect.py
function boxFromMap(p, Hc, Wc, thr = DET_THR) {
  let m = 0;
  for (let k = 1; k < p.length; k++) if (p[k] > p[m]) m = k;
  const score = p[m];
  if (!(score >= thr)) return { box: null, score };
  const seen = new Uint8Array(p.length), st = [m];
  seen[m] = 1;
  let r0 = Hc, r1 = -1, c0 = Wc, c1 = -1;
  while (st.length) {
    const k = st.pop(), a = (k / Wc) | 0, b = k % Wc;
    r0 = Math.min(r0, a); r1 = Math.max(r1, a); c0 = Math.min(c0, b); c1 = Math.max(c1, b);
    for (const [da, db] of [[1, 0], [-1, 0], [0, 1], [0, -1], [0, 2], [0, -2]]) {
      const u = a + da, v = b + db, q = u * Wc + v;
      if (u >= 0 && u < Hc && v >= 0 && v < Wc && !seen[q] && p[q] > thr / 2) { seen[q] = 1; st.push(q); }
    }
  }
  let hs = 0, ws = 0, cy = 0, cx = 0;
  for (let a = r0; a <= r1; a++) {
    let v = 0;
    for (let b = c0; b <= c1; b++) v = Math.max(v, p[a * Wc + b]);
    hs += v; cy += (a + 0.5) * v;
  }
  for (let b = c0; b <= c1; b++) {
    let v = 0;
    for (let a = r0; a <= r1; a++) v = Math.max(v, p[a * Wc + b]);
    ws += v; cx += (b + 0.5) * v;
  }
  cy = 4 * cy / hs; cx = 4 * cx / ws;
  const bh = 4 * hs, bw = 4 * ws;
  return { box: [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], score };
}

// gray frame (w x h, 0..255) -> {box: [x0, y0, x1, y1] in frame pixels | null, score}
export function detectDate(det, g, w, h) {
  const inp = toInput(g, w, h, det), nw = Math.min(det.maxw, Math.max(8, Math.round(w * det.h / h)));
  const { z, Hc, Wc } = detectLogits(det, inp.x, inp.w);
  const wv = Math.floor(nw / 4), p = new Float32Array(Hc * wv); // only cells over the real frame
  for (let a = 0; a < Hc; a++) for (let b = 0; b < wv; b++) p[a * wv + b] = 1 / (1 + Math.exp(-z[a * Wc + b]));
  const r = boxFromMap(p, Hc, wv);
  if (r.box) {
    const sx = w / nw, sy = h / det.h;
    r.box = [r.box[0] * sx, r.box[1] * sy, r.box[2] * sx, r.box[3] * sy];
  }
  return r;
}

// Find the text band inside a user-framed box (rows with many vertical edges).
function textBand(g, w, h) {
  const e = new Float32Array(h);
  for (let y = 0; y < h; y++) {
    let s = 0;
    for (let x = 1; x < w; x++) s += Math.abs(g[y * w + x] - g[y * w + x - 1]);
    e[y] = s;
  }
  const k = Math.max(1, Math.round(h / 30)), sm = new Float32Array(h);
  for (let y = 0; y < h; y++) {
    let s = 0, n = 0;
    for (let d = -k; d <= k; d++) if (y + d >= 0 && y + d < h) { s += e[y + d]; n++; }
    sm[y] = s / n;
  }
  let my = 0;
  for (let y = 1; y < h; y++) if (sm[y] > sm[my]) my = y;
  const sorted = Float32Array.from(sm).sort(), floor = sorted[Math.floor(h * 0.2)];
  const th = floor + (sm[my] - floor) * 0.3;
  let y0 = my, y1 = my;
  while (y0 > 0 && sm[y0 - 1] > th) y0--;
  while (y1 < h - 1 && sm[y1 + 1] > th) y1++;
  const m = Math.round((y1 - y0 + 1) * 0.25);
  return [Math.max(0, y0 - m), Math.min(h, y1 + 1 + m)];
}

// Split a framed box into text lines (e.g. a 賞味期限 line sitting right above the date).
// Rows with many vertical edges form runs; a run is split again at a deep valley so
// lines with almost no gap between them are still separated. Returns [y0, y1] bands, top first.
function textLines(g, w, h) {
  const e = new Float32Array(h);
  for (let y = 0; y < h; y++) {
    let s = 0;
    for (let x = 1; x < w; x++) s += Math.abs(g[y * w + x] - g[y * w + x - 1]);
    e[y] = s;
  }
  const smooth = (k) => {
    const o = new Float32Array(h);
    for (let y = 0; y < h; y++) {
      let s = 0, n = 0;
      for (let d = -k; d <= k; d++) if (y + d >= 0 && y + d < h) { s += e[y + d]; n++; }
      o[y] = s / n;
    }
    return o;
  };
  const sm = smooth(Math.max(1, Math.round(h / 60)));
  const sorted = Float32Array.from(sm).sort(), floor = sorted[Math.floor(h * 0.2)];
  let peak = 0;
  for (let y = 0; y < h; y++) if (sm[y] > peak) peak = sm[y];
  const th = floor + (peak - floor) * 0.25;
  let runs = [];
  for (let y = 0; y < h; y++) {
    if (sm[y] <= th) continue;
    let y1 = y;
    while (y1 + 1 < h && sm[y1 + 1] > th) y1++;
    runs.push([y, y1 + 1]);
    y = y1;
  }
  // re-join pieces of one line (dot-matrix rows, thin strokes)
  for (let i = 1; i < runs.length; i++) {
    const [a0, a1] = runs[i - 1], [b0, b1] = runs[i];
    if (b0 - a1 < 0.35 * Math.min(a1 - a0, b1 - b0) || b0 - a1 <= 1) { runs[i - 1] = [a0, b1]; runs.splice(i--, 1); }
  }
  // split a run at a deep valley (two lines with ~no gap)
  const fine = smooth(1), out = [];
  for (const [y0, y1] of runs) {
    const H = y1 - y0;
    let my = -1;
    if (H >= 12)
      for (let y = y0 + Math.round(H * 0.35); y < y1 - Math.round(H * 0.35); y++) if (my < 0 || fine[y] < fine[my]) my = y;
    if (my > 0) {
      let la = 0, lb = 0;
      for (let y = y0; y < my; y++) la = Math.max(la, fine[y]);
      for (let y = my; y < y1; y++) lb = Math.max(lb, fine[y]);
      if (fine[my] < 0.6 * Math.min(la, lb)) { out.push([y0, my], [my, y1]); continue; }
    }
    out.push([y0, y1]);
  }
  // drop specks: too thin or too little edge mass compared to the strongest line
  const mass = out.map(([a, b]) => { let s = 0; for (let y = a; y < b; y++) s += e[y]; return s; });
  const maxH = Math.max(0, ...out.map(([a, b]) => b - a)), maxM = Math.max(0, ...mass);
  runs = out.filter(([a, b], i) => b - a >= Math.max(4, 0.3 * maxH) && mass[i] >= 0.15 * maxM);
  // keep `all` (unpadded, every line) for bigLines; the first 4 are padded as before
  const all = runs;
  runs = runs.slice(0, 4);
  const lines = padLines(runs, h);
  lines.raw = all;
  return lines;
}

// pad each line, but never into its neighbour
// Big print among dense small print, the default way (opts.bigMode: "big" = bigLines, "off"):
// shrink the frame to 1/2 and 1/3 and blow it back up, twice, so small print melts into grey and
// only big print keeps its edges, then split that into lines. On ExpDate camera frames (13 sets,
// rule path) it gave +16 / +13 right and -4.7 / -1.9 points of wrong dates summed over bigLines,
// ~5 ms more; frames where the date is small lost nothing.
function downUpLines(g, w, h) {
  const out = [];
  for (const f of [2, 3]) {
    let t = g;
    for (let k = 0; k < 2; k++) {
      const sw = Math.max(8, Math.round(w / f)), sh = Math.max(4, Math.round(h / f));
      const sm = resizeArea(t, w, h, sw, sh), up = new Float32Array(w * h);
      for (let y = 0; y < h; y++) {
        const fy = Math.min(sh - 1, (y + 0.5) * sh / h - 0.5), y0 = Math.max(0, Math.floor(fy)), y1 = Math.min(sh - 1, y0 + 1), ay = Math.max(0, fy - y0);
        for (let x = 0; x < w; x++) {
          const fx = Math.min(sw - 1, (x + 0.5) * sw / w - 0.5), x0 = Math.max(0, Math.floor(fx)), x1 = Math.min(sw - 1, x0 + 1), ax = Math.max(0, fx - x0);
          up[y * w + x] = (sm[y0 * sw + x0] * (1 - ax) + sm[y0 * sw + x1] * ax) * (1 - ay) + (sm[y1 * sw + x0] * (1 - ax) + sm[y1 * sw + x1] * ax) * ay;
        }
      }
      t = up;
    }
    for (const l of textLines(t, w, h))
      if (!out.some(([a, b]) => Math.abs(a - l[0]) + Math.abs(b - l[1]) < 0.15 * (l[1] - l[0]))) out.push(l);
  }
  return out.slice(0, 3);
}

function padLines(runs, h) {
  return runs.map(([a, b], i) => {
    const m = Math.round((b - a) * 0.25);
    const lo = i ? Math.ceil((runs[i - 1][1] + a) / 2) : 0, hi = i + 1 < runs.length ? Math.floor((b + runs[i + 1][0]) / 2) : h;
    return [Math.max(lo, a - m), Math.min(hi, b + m)];
  });
}

// Big print textLines missed (up to 2 padded bands). Row edge energy falls with glyph size (a big
// bold digit has few, far-apart edges per row), so dense small print sets the peak and a big date
// line stays under textLines' threshold. Mask the lines it found (runs, unpadded) and look again
// in what is left with a threshold from its own peak; only a band clearly taller than the smallest
// line found counts (big print), not leftovers of small lines. A short date across a wide box is
// barely above sensor noise in the plain edge sum, so this profile only counts strong edges
// (above ~3x the median step) and is smoothed at line scale.
function bigLines(g, w, h, runs) {
  if (!runs?.length) return [];
  const hist = new Uint32Array(256);
  for (let y = 0; y < h; y += 2) for (let x = 1; x < w; x += 2) hist[Math.min(255, Math.abs(g[y * w + x] - g[y * w + x - 1]) | 0)]++;
  let half = 0, cnt = 0, med = 0;
  for (const v of hist) half += v;
  half /= 2;
  while (med < 255 && (cnt += hist[med]) < half) med++;
  const t = Math.max(8, 3 * med), es = new Float32Array(h);
  for (let y = 0; y < h; y++) {
    let s = 0;
    for (let x = 1; x < w; x++) { const d = Math.abs(g[y * w + x] - g[y * w + x - 1]); if (d > t) s += d; }
    es[y] = s;
  }
  const tall = Math.min(...runs.map(([a, b]) => b - a)), big = [];
  let all = runs;
  for (let pass = 0; pass < 2 && big.length < 2; pass++) {
    const free = new Uint8Array(h).fill(1);
    for (const [a, b] of all) for (let y = Math.max(0, a - 1); y < Math.min(h, b + 1); y++) free[y] = 0;
    const k = Math.max(1, Math.round(tall * 0.2)), ps = new Float32Array(h);
    for (let y = 0; y < h; y++) {
      if (!free[y]) continue;
      let s = 0, n = 0;
      for (let d = -k; d <= k; d++) if (y + d >= 0 && y + d < h && free[y + d]) { s += es[y + d]; n++; }
      ps[y] = s / n;
    }
    let p2 = 0;
    for (let y = 0; y < h; y++) if (ps[y] > p2) p2 = ps[y];
    if (p2 <= 0) break;
    const th2 = p2 * 0.3, add = [];
    for (let y = 0; y < h; y++) {
      if (ps[y] <= th2) continue;
      let y1 = y;
      while (y1 + 1 < h && ps[y1 + 1] > th2) y1++;
      if (y1 + 1 - y >= 1.4 * tall) add.push([y, y1 + 1]);
      y = y1;
    }
    if (!add.length) break;
    big.push(...add);
    all = [...all, ...add].sort((p, q) => p[0] - q[0]);
  }
  // padded against every neighbour (small lines too); the tallest two
  const padded = padLines(all, h), keep = new Set(big.sort((p, q) => (q[1] - q[0]) - (p[1] - p[0])).slice(0, 2));
  return padded.filter((_, i) => keep.has(all[i]));
}

// Lines found in vertical strips of a wide box. Over the full width, text blocks at other heights
// beside the date (lot code, label, graphics) fill the gaps above and below it, and a small tilt
// left uncorrected (< 3°) smears a line over w * tan(angle) rows; textLines then sees one tall
// line. In a strip ~2 box heights wide the date line stands on its own. Strips with little ink
// are skipped (their normalised profile is noise); the strongest few new bands are returned.
function stripLines(g, w, h, max = 3) {
  const sw = 2 * h, step = h;
  if (w < 3 * h) return [];
  const strips = [];
  for (let x0 = 0; x0 < w; x0 += step) {
    const x1 = Math.min(w, x0 + sw);
    if (x1 - x0 < h) break;
    const sub = crop(g, w, 0, h, x0, x1), n = x1 - x0;
    let e = 0;
    for (let y = 0; y < h; y++) for (let x = 1; x < n; x++) e += Math.abs(sub[y * n + x] - sub[y * n + x - 1]);
    strips.push({ sub, n, e: e / n, x0, x1 });
    if (x1 === w) break;
  }
  const emax = Math.max(0, ...strips.map((s) => s.e)), found = [], singles = [];
  for (const s of strips) {
    // (a strip holding just a big bold date has far less edge energy than one of dense small
    // print: kept down to 0.1 x, but only as a single-line strip)
    if (s.e < 0.1 * emax) continue;
    const ls = textLines(s.sub, s.n, h);
    // one line: usually the full-width split already has it. Beside a block of small print (a
    // big date with ingredients next to it) it does not: kept apart with the strip's columns.
    if (ls.length === 1 && !singles.some((f) => Math.abs(f.a - ls[0][0]) + Math.abs(f.b - ls[0][1]) < 0.15 * (ls[0][1] - ls[0][0])))
      singles.push({ a: ls[0][0], b: ls[0][1], x0: s.x0, x1: s.x1, e: s.e });
    if (ls.length < 2 || s.e < 0.35 * emax) continue;
    for (const [a, b] of ls) {
      let m = 0;
      for (let y = a; y < b; y++) for (let x = 1; x < s.n; x++) m += Math.abs(s.sub[y * s.n + x] - s.sub[y * s.n + x - 1]);
      const dup = found.find((f) => Math.abs(f.a - a) + Math.abs(f.b - b) < 0.15 * (b - a));
      if (dup) dup.m = Math.max(dup.m, m); else found.push({ a, b, m });
    }
  }
  const out = found.sort((p, q) => q.m - p.m).slice(0, max).map(({ a, b }) => [a, b]);
  out.singles = singles.sort((p, q) => q.e - p.e).slice(0, 2);
  return out;
}

// Columns to read a band found in strip [sx0, sx1) with: the ink clusters along the band that
// reach into the strip, padded — not the band's full-width ink, which takes in the text beside it.
function stripCols(g, w, y0, y1, sx0, sx1) {
  const cl = inkClusters(g, w, y0, y1, 0, w).filter(([a, b]) => b > sx0 && a < sx1);
  if (!cl.length) return [sx0, sx1];
  const pad = Math.round((y1 - y0) * 0.3);
  return [Math.max(0, cl[0][0] - pad), Math.min(w, cl[cl.length - 1][1] + pad)];
}

// Stretch [a, b) of text (as characters) the date is read from, or null: the most precise
// parse (day > dekad > month), then the most digits ("2021.10.06" over "21.10.06" / "21.10"),
// then the shortest (no junk at the ends).
const PREC = { day: 3, dekad: 2, month: 1 };
function dateSpan(text, strict) {
  const c = [...text], n = c.length;
  let best = null, key = null;
  for (let a = 0; a < n; a++) {
    if (!/[\dA-Za-z令平]/.test(c[a])) continue;
    for (let b = a + 4; b <= n; b++) {
      if (!/[\dA-Za-z日]/.test(c[b - 1])) continue;
      const s = c.slice(a, b).join(""), d = parseDate(s, { strict });
      if (!d) continue;
      const k = [PREC[d.precision] ?? 0, (s.match(/\d/g) || []).length, -(b - a)];
      if (!key || k[0] > key[0] || (k[0] === key[0] && (k[1] > key[1] || (k[1] === key[1] && k[2] > key[2])))) { best = [a, b]; key = k; }
    }
  }
  return best;
}

// Horizontal ink extent of rows y0..y1, padded by 0.5 x band height. The model was trained
// with side margins up to ~1.5 x text height; wide blank areas make it hallucinate ("賞味期限" -> "2").
function inkCols(g, w, y0, y1) {
  const col = new Float32Array(w);
  for (let y = y0; y < y1; y++) for (let x = 1; x < w; x++) col[x] += Math.abs(g[y * w + x] - g[y * w + x - 1]);
  const k = Math.max(1, Math.round((y1 - y0) / 8)), sm = new Float32Array(w);
  let mx = 0;
  for (let x = 0; x < w; x++) {
    let s = 0;
    for (let d = -k; d <= k; d++) if (x + d >= 0 && x + d < w) s += col[x + d];
    sm[x] = s;
    if (s > mx) mx = s;
  }
  let x0 = 0, x1 = w - 1;
  while (x0 < w - 1 && sm[x0] < mx * 0.15) x0++;
  while (x1 > x0 && sm[x1] < mx * 0.15) x1--;
  const pad = Math.round((y1 - y0) * 0.5);
  return [Math.max(0, x0 - pad), Math.min(w, x1 + 1 + pad)];
}

// Ink clusters along a band (columns with edges), split at gaps wider than 0.25 x band height.
function inkClusters(g, w, y0, y1, x0, x1) {
  const H = y1 - y0, col = new Float32Array(x1 - x0);
  let mx = 0;
  for (let x = x0 + 1; x < x1; x++) {
    let s = 0;
    for (let y = y0; y < y1; y++) s += Math.abs(g[y * w + x] - g[y * w + x - 1]);
    col[x - x0] = s;
    if (s > mx) mx = s;
  }
  const on = (i) => col[i] > mx * 0.12, out = [];
  for (let i = 0; i < col.length; i++) {
    if (!on(i)) continue;
    let j = i;
    while (j + 1 < col.length && on(j + 1)) j++;
    const a = x0 + i, b = x0 + j + 1;
    if (out.length && a - out[out.length - 1][1] < 0.25 * H) out[out.length - 1][1] = b; else out.push([a, b]);
    i = j;
  }
  return out;
}

function crop(g, w, y0, y1, x0 = 0, x1 = w) {
  if (x0 === 0 && x1 === w) return g.subarray(y0 * w, y1 * w);
  const cw = x1 - x0, out = new Float32Array(cw * (y1 - y0));
  for (let y = y0; y < y1; y++) out.set(g.subarray(y * w + x0, y * w + x1), (y - y0) * cw);
  return out;
}

// Skew of the text in degrees (-90..90): the angle at which strong-edge points, projected
// onto the vertical axis, pile up into the sharpest row histogram (text lines horizontal).
// k-th smallest value (quickselect; reorders a)
function kth(a, k) {
  let lo = 0, hi = a.length - 1;
  while (lo < hi) {
    const piv = a[(lo + hi) >> 1];
    let i = lo, j = hi;
    while (i <= j) {
      while (a[i] < piv) i++;
      while (a[j] > piv) j--;
      if (i <= j) { const t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; }
    }
    if (k <= j) hi = j; else if (k >= i) lo = i; else return a[k];
  }
  return a[k];
}

// A flat frame (7:1 guide) packs any points into few rows at 0°, so a real 15-45° tilt there
// scores below 0° and is never straightened. When the plain estimate reads weak, readTurns tries
// the estimate scored against points spread evenly over the frame (to the power SKEW_NORM_P; at 1
// glyph columns win near ±90°, at 0.5 30-45° still lose). Synthetic 7:1 frames: 15/30/45° right.
const SKEW_NORM_P = 0.7;
let SKEW_RETRY = true;
// also when the plain estimate reads well (the other estimate differing by 5°+): a confident read
// may be a line cut by the frame. "prec": the other wins with a more precise date too. 7:1 synthetic
// 15°: 33% -> 75% right, wrong 12 -> 2; tilted Products-Real 15°: 39% -> 77%
const SKEW_BOTH = "prec";
export const setSkewNorm = (v) => { SKEW_RETRY = v; }; // (evaluation: off = the plain estimate only)
const SKEW_MAX = 90; // line direction is defined modulo 180°; up/down is settled by readRegion
export function estimateSkew(g, w, h, norm = 0) {
  const mag = new Float32Array(Math.max(0, (w - 2) * (h - 2)));
  let n = 0;
  for (let y = 1; y < h - 1; y++)
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x, m = Math.abs(g[i + 1] - g[i - 1]) + Math.abs(g[i + w] - g[i - w]);
      if (m > 0) mag[n++] = m;
    }
  if (n < 50) return 0;
  const th = kth(mag.subarray(0, n), Math.floor(n * 0.85)); // = sorted[k], without sorting
  const step = Math.max(1, Math.round(Math.sqrt(n * 0.15 / 4000)));
  const px = [], py = [], cx = w / 2, cy = h / 2;
  for (let y = 1; y < h - 1; y += step)
    for (let x = 1; x < w - 1; x += step) {
      const i = y * w + x, m = Math.abs(g[i + 1] - g[i - 1]) + Math.abs(g[i + w] - g[i - w]);
      if (m >= th) { px.push(x - cx); py.push(y - cy); }
    }
  const R = Math.ceil(Math.hypot(w, h) / 2) + 1, hist = new Float32Array(2 * R + 1);
  const gx = [], gy = [], gs = Math.max(1, Math.round(Math.sqrt(w * h / 4000)));
  if (norm) for (let y = 1; y < h - 1; y += gs) for (let x = 1; x < w - 1; x += gs) { gx.push(x - cx); gy.push(y - cy); }
  const sharp = (deg) => {
    const a = deg * Math.PI / 180, s = Math.sin(a), c = Math.cos(a);
    hist.fill(0);
    for (let k = 0; k < px.length; k++) hist[Math.round(-px[k] * s + py[k] * c) + R]++;
    let q = 0;
    for (let k = 0; k < hist.length; k++) q += hist[k] * hist[k];
    if (!norm) return q;
    // against the same number of points spread evenly over the frame: a flat frame (7:1 guide)
    // packs any points into few rows at 0°, which outscored a real 30° tilt
    hist.fill(0);
    for (let k = 0; k < gx.length; k++) hist[Math.round(-gx[k] * s + gy[k] * c) + R]++;
    let u = 0;
    for (let k = 0; k < hist.length; k++) u += hist[k] * hist[k];
    return q / (u * (px.length / gx.length) ** 2) ** norm;
  };
  let best = 0, bq = sharp(0);
  for (let d = -SKEW_MAX; d <= SKEW_MAX; d += 3) { const q = sharp(d); if (q > bq * 1.02) { bq = q; best = d; } }
  const coarse = best;
  for (let d = coarse - 2.5; d <= coarse + 2.5; d += 0.5) { const q = sharp(d); if (q > bq) { bq = q; best = d; } }
  return best;
}

// Rotate a gray image so that a line at `deg` becomes horizontal (canvas grows, edges replicated;
// a flat median fill was tried and read slightly worse on tilted product photos).
function rotateGray(g, w, h, deg, bg) {
  const a = deg * Math.PI / 180, s = Math.sin(a), c = Math.cos(a);
  const nw = Math.ceil(w * Math.abs(c) + h * Math.abs(s)), nh = Math.ceil(w * Math.abs(s) + h * Math.abs(c));
  const out = new Float32Array(nw * nh), cx = w / 2, cy = h / 2, ncx = nw / 2, ncy = nh / 2;
  for (let y = 0; y < nh; y++)
    for (let x = 0; x < nw; x++) {
      const u = x - ncx, v = y - ncy;
      let sx = u * c - v * s + cx - 0.5, sy = u * s + v * c + cy - 0.5;
      if (bg !== undefined && (sx < -0.5 || sx > w - 0.5 || sy < -0.5 || sy > h - 0.5)) { out[y * nw + x] = bg; continue; }
      sx = Math.min(w - 1, Math.max(0, sx)); sy = Math.min(h - 1, Math.max(0, sy));
      const x0 = Math.floor(sx), y0 = Math.floor(sy), x1 = Math.min(w - 1, x0 + 1), y1 = Math.min(h - 1, y0 + 1);
      const fx = sx - x0, fy = sy - y0;
      out[y * nw + x] = (g[y0 * w + x0] * (1 - fx) + g[y0 * w + x1] * fx) * (1 - fy)
        + (g[y1 * w + x0] * (1 - fx) + g[y1 * w + x1] * fx) * fy;
    }
  return { g: out, w: nw, h: nh };
}

// Region [x0,x1) x [y0,y1) of a gray image with ink strokes thinner than 2r+1 px removed: a gray
// closing (dark ink) or opening (light ink, by the region's own polarity) with a (2r+1) square,
// read from r px around the region. -> {g, w, x0}
function thinOff(G, W, H, x0, x1, y0, y1, r) {
  const X0 = Math.max(0, x0 - 2 * r), X1 = Math.min(W, x1 + 2 * r), Y0 = Math.max(0, y0 - 2 * r), Y1 = Math.min(H, y1 + 2 * r);
  const w = X1 - X0, h = Y1 - Y0, a = new Float32Array(w * h);
  for (let y = 0; y < h; y++) a.set(G.subarray((Y0 + y) * W + X0, (Y0 + y) * W + X1), y * w);
  const srt = Float32Array.from(a).sort(), md = srt[srt.length >> 1];
  const dark = md - srt[Math.floor(srt.length * 0.05)] >= srt[Math.floor(srt.length * 0.95)] - md;
  const pass = (src, takeMax) => { // separable (2r+1) square max / min
    const t = new Float32Array(w * h), out = new Float32Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let m = src[y * w + x];
      for (let d = Math.max(0, x - r); d <= Math.min(w - 1, x + r); d++) { const v = src[y * w + d]; m = takeMax ? Math.max(m, v) : Math.min(m, v); }
      t[y * w + x] = m;
    }
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let m = t[y * w + x];
      for (let d = Math.max(0, y - r); d <= Math.min(h - 1, y + r); d++) { const v = t[d * w + x]; m = takeMax ? Math.max(m, v) : Math.min(m, v); }
      out[y * w + x] = m;
    }
    return out;
  };
  const c = pass(pass(a, dark), !dark);
  const g = new Float32Array((x1 - x0) * (y1 - y0));
  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) g[(y - y0) * (x1 - x0) + x - x0] = c[(y - Y0) * w + x - X0];
  return { g, w: x1 - x0, x0 };
}

// Paper level of a gray frame: the median (most of a frame is background).
function paperLevel(g) {
  const k = Math.max(1, Math.floor(g.length / 4000)), a = new Float32Array(Math.ceil(g.length / k));
  for (let i = 0, j = 0; i < g.length; i += k) a[j++] = g[i];
  return kth(a, a.length >> 1);
}

// The read line runs into the frame's border: sample the band again, past the frame, from the
// camera picture around it (o.around = {img: RGBA, x, y, w, h}: where the frame sits in img, in img
// pixels; the frame may have been scaled — or a function returning that). Only the ends that touch the border are extended,
// over ink that continues the line (gaps under EXT_JOIN band heights), at most EXT_LEN band heights.
// -> {r: read, strip: {g, w, h, valid}} or null (no end at the border)
function extendBand(model, o, best, g, w, h, toFrame, inside, w0, h0) {
  // (o.around may be a function: the picture is then only cut when a line does run out)
  if (typeof o.around === "function") o.around = o.around();
  const A = o.around;
  if (!A?.img) return null;
  const img = A.img, IW = img.width, IH = img.height, D = img.data;
  const [vy0, vy1] = best.band, [vx0, vx1] = best.cols, bh = vy1 - vy0, n = best.pos.length;
  if (bh < 4 || !n) return null;
  const kx = best.input.w * bh / model.h, yc = (vy0 + vy1) / 2, dy = 0.3 * bh, step = Math.max(0.5, bh / 12);
  const gap = (x0, dir) => {
    let x = x0;
    while (Math.abs(x - x0) < o.extGap * bh && inside(x + dir * step, yc - dy) && inside(x + dir * step, yc) && inside(x + dir * step, yc + dy)) x += dir * step;
    return Math.abs(x - x0) / bh;
  };
  // (a character is emitted near its right edge: its left edge is ~a glyph further left)
  const cutL = gap(Math.max(vx0, vx0 + best.pos[0] * kx - 0.7 * bh), -1) < o.extGap;
  const cutR = gap(vx0 + best.pos[n - 1] * kx, 1) < o.extGap;
  if (!cutL && !cutR) return null;
  const sx0 = Math.floor(vx0 - (cutL ? EXT_LEN * bh : 0)), sx1 = Math.ceil(vx1 + (cutR ? EXT_LEN * bh : 0));
  const e2 = Math.round(0.15 * bh) + 1, sy0 = vy0 - e2, SW = sx1 - sx0, SH = bh + 2 * e2;
  const out = new Float32Array(SW * SH), ok = new Uint8Array(SW).fill(1);
  const kxA = A.w / w0, kyA = A.h / h0, ss = Math.max(1, Math.min(3, Math.round(Math.max(kxA, kyA))));
  const gray = (i) => 0.299 * D[i] + 0.587 * D[i + 1] + 0.114 * D[i + 2];
  const vals = [];
  for (let y = 0; y < SH; y++)
    for (let x = 0; x < SW; x++) {
      let acc = 0, inb = true;
      for (let b = 0; b < ss && inb; b++)
        for (let a = 0; a < ss; a++) {
          const [fx, fy] = toFrame(sx0 + x + (a + 0.5) / ss - 0.5, sy0 + y + (b + 0.5) / ss - 0.5);
          const ax = A.x + (fx + 0.5) * kxA - 0.5, ay = A.y + (fy + 0.5) * kyA - 0.5;
          if (ax < 0 || ay < 0 || ax > IW - 1 || ay > IH - 1) { inb = false; break; }
          const x0 = Math.floor(ax), y0 = Math.floor(ay), x1 = Math.min(IW - 1, x0 + 1), y1 = Math.min(IH - 1, y0 + 1);
          const tx = ax - x0, ty = ay - y0;
          acc += (gray((y0 * IW + x0) * 4) * (1 - tx) + gray((y0 * IW + x1) * 4) * tx) * (1 - ty)
            + (gray((y1 * IW + x0) * 4) * (1 - tx) + gray((y1 * IW + x1) * 4) * tx) * ty;
        }
      if (!inb) { out[y * SW + x] = NaN; ok[x] = 0; continue; }
      const v = acc / (ss * ss);
      out[y * SW + x] = v;
      if (((x + y) & 7) === 0) vals.push(v);
    }
  const bg = vals.length ? kth(Float32Array.from(vals), vals.length >> 1) : 128;
  for (let i = 0; i < out.length; i++) if (out[i] !== out[i]) out[i] = bg; // NaN: beyond the picture
  // the line's ink in the strip: what the read covered, then neighbouring clusters along it
  const c0 = vx0 - sx0, c1 = vx1 - sx0, cl = inkClusters(out, SW, e2, e2 + bh, 0, SW);
  let ia = Infinity, ib = -Infinity;
  for (const [a, b] of cl) if (b > c0 && a < c1) { ia = Math.min(ia, a); ib = Math.max(ib, b); }
  if (!(ib > ia)) return null;
  for (const [a, b] of cl) if (cutR && a >= ib && a - ib < o.extJoin * bh) ib = b;
  for (let k = cl.length - 1; k >= 0; k--) if (cutL && cl[k][1] <= ia && ia - cl[k][1] < o.extJoin * bh) ia = cl[k][0];
  const L = Math.max(0, Math.floor(ia - 0.5 * bh)), R = Math.min(SW, Math.ceil(ib + 0.5 * bh));
  if (R - L < bh) return null;
  const inp = toInput(crop(out, SW, e2, e2 + bh, L, R), R - L, bh, model);
  const r = recognize(model, inp.x, inp.w);
  r.date = parseDate(r.text, { strict: o.strict });
  r.band = [e2, e2 + bh];
  r.cols = [L, R];
  r.input = inp;
  const valid = (X, Y) => X >= 0 && Y >= 0 && X <= SW - 1 && Y <= SH - 1 && ok[Math.round(X)] === 1;
  return { r, strip: { g: out, w: SW, h: SH, valid } };
}

// Read a framed region (RGBA ImageData-like). Straightens tilted text first (any angle),
// then tries the whole box, the detected text band and, when the box holds several lines,
// each line on its own. If the date line has no 賞味/消費 label, the label is taken from a
// neighbouring line. If nothing parses as a date, the box may be upside down or sideways:
// retry at 180° (and ±90° when the box is taller than wide) — extra time only on failed reads.
// Result: {text, conf, date, band, cols, input, lines, skew, turn, candidates}
// A read is "weak" when it may come from text seen sideways/upside down: no date, a yearless
// month-day ("2/8" is easy to hallucinate), or low confidence. Weak reads trigger the turn retry;
// a turned read replaces the original only if it is not weak itself and scores higher.
const weak = (r) => !r.date || r.date.order === "MD" || r.conf < 0.6;

// opts.strict (default true): drop readings OCR noise produces easily — broken years
// ("22027/03/31"), yearless "2/8", 2-digit-year "03/31" — and results below opts.minConf.
// A dropped date is kept in `rejected` ({date, reason}) so the UI can ask for a retake.
export function readRegion(model, img, opts = {}) {
  const o = { strict: opts.strict ?? true, minConf: opts.minConf ?? MIN_CONF, focus: opts.focus, strips: opts.strips,
    det: opts.det, detConf: opts.detConf, detCentre: opts.detCentre, detWiden: opts.detWiden, bigMode: opts.bigMode,
    skewBoth: opts.skewBoth, edgeThin: opts.edgeThin, around: opts.around, fill: opts.fill ?? FILL, extGap: opts.extGap ?? EXT_GAP, extJoin: opts.extJoin ?? EXT_JOIN };
  const best = readTurns(model, img, o);
  best.dateConf = best.date ? dateConf(best.text, best.probs, best.date.iso, o.strict) : null;
  // only a manufacturing date was found: never hand it out as the expiry
  if (o.strict && best.date?.type === "production") {
    best.rejected = { date: best.date, reason: "production" };
    best.date = null;
  }
  if (o.strict && best.date && best.dateConf < o.minConf) {
    best.rejected = { date: best.date, reason: "lowconf" };
    best.date = null;
  }
  // 初 or 末 (the 1st-10th or the month's end) not clearly told apart: blurred small print fills
  // the space inside 刀 that tells them apart, and taking 初 for 末 moves the expiry 20 days later
  const sm = best.shomatsu;
  if (o.strict && best.date?.precision === "dekad" && sm && /[初末초말상하]/.test(best.text)
      && Math.abs(sm.sho - sm.matsu) < (opts.dekadMargin ?? DEKAD_MARGIN)) {
    best.rejected = { date: best.date, reason: "dekad" };
    best.date = null;
  }
  // a year-month (month last: a dekad mark never follows "02.2023") whose line runs into the
  // frame's border with ink there: a cut-off 初 / 上旬 would make it run to the month's end
  // (any date on a tilted frame was tried as well: of the dates it stopped there, ~80% were right —
  // where the line meets the border says little about whether its last glyph was read right)
  const cut = best.edgeInk >= (opts.edgeInk ?? EDGE_INK)
    && best.date?.precision === "month" && best.date.order !== "MY" && best.edgeGap < (opts.edgeGap ?? EDGE_GAP);
  if (o.strict && best.date && cut) {
    best.rejected = { date: best.date, reason: "edge" };
    best.date = null;
  }
  // a year-month followed closely by more glyph-sized ink in its band: the day may have been
  // dropped ("2022.11.14" -> "2022.11" = the 30th, 16 days late)
  const af = best.after, pg = opts.partialGap ?? PARTIAL_GAP;
  if (o.strict && best.date && pg > 0 && af && best.date.precision === "month" && best.date.order !== "MY"
      && af.gap < pg && af.h >= (opts.partialH ?? PARTIAL_H) && af.w >= (opts.partialW ?? PARTIAL_W)) {
    best.rejected = { date: best.date, reason: "partial", after: af };
    best.date = null;
  }
  // the line ran out of the frame and, seen in full from the picture around it, does not give
  // this date (a glyph cut at the border: "10.01.21" -> "10.01.27")
  if (o.strict && best.date && best.extConflict !== undefined) {
    best.rejected = { date: best.date, reason: "cut", full: best.extConflict };
    best.date = null;
  }
  // a digit misread with high confidence ("10.08" -> "10.03") rarely survives a second look
  if (o.strict && best.date && (opts.recheck ?? RECHECK) && !((opts.agree ?? AGREE) && best.agree)) {
    // (a 2-of-3 tie-break with wider framing was tried: +2-9% right dates but up to 2x wrong ones,
    // the third read tends to repeat the first one's misread)
    // the second look confirms when the same date is anywhere in it: its framing often glues junk
    // to the ends ("2021.03.18時", "22021.04.02", "XP2022.01.08"), which used to throw away right
    // reads (7:1 guide: 18 of 21 unstable rejections were right dates)
    const again = best.recheck();
    if (!findDate([...again], best.date.iso, o.strict, best.date)) {
      best.rejected = { date: best.date, reason: "unstable", again: parseDate(again, { strict: o.strict })?.iso ?? null };
      best.date = null;
    }
  }
  delete best.recheck;
  return best;
}

// Mean confidence of only the characters the date was read from: the shortest stretch of the
// text that still parses to the same date ("2令8.3.15" -> "令8.3.15", "R9.3.31-" -> "R9.3.31"),
// widened over digits glued to its ends so a shaky first year digit still counts
// ("2027/03/31" also parses from "027/03/31"). Noise beside the date (label border, lot code)
// no longer drags the score down.
export function dateConf(text, probs, iso, strict = true) {
  const c = [...text], n = c.length, sp = findDate(c, iso, strict);
  if (!probs || probs.length !== n || !sp) return null;
  let [a, b] = sp, s = 0;
  while (a > 0 && /\d/.test(c[a]) && /\d/.test(c[a - 1])) a--;
  while (b < n && /\d/.test(c[b - 1]) && /\d/.test(c[b])) b++;
  for (let i = a; i < b; i++) s += probs[i];
  return s / (b - a);
}

// shortest stretch [a, b) of chars c that parses to the date iso, or null. With `like` (a parsed
// date), a dekad also has to match its part ("2026.03初" does not confirm "2026.03末").
function findDate(c, iso, strict, like) {
  for (let len = 1; len <= c.length; len++)
    for (let a = 0; a + len <= c.length; a++) {
      const d = parseDate(c.slice(a, a + len).join(""), { strict });
      if (d?.iso === iso && (!like || sameDate(d, like))) return [a, a + len];
    }
  return null;
}

// same date, a dekad also the same part (初 / 中 / 末)
const sameDate = (d, e) => !!d && !!e && d.iso === e.iso && (d.precision !== "dekad") === (e.precision !== "dekad")
  && (d.precision !== "dekad" || d.latest === e.latest);

// confidence cut on the date characters (dateConf). On ExpDate tight and wide crops it gives the
// same right/wrong counts as the whole-line mean at 0.8; at 0.9 it keeps more right reads
// whose line carries junk ("2令8.3.15", "2021.04.18 까").
const MIN_CONF = 0.8;
// 初 vs 末 probability gap below which a dekad date is not handed out (synthetic dekad lines:
// 初<->末 swaps 22 -> 1 for 4.5% fewer right dekad reads)
const DEKAD_MARGIN = 0.9;
// a year-month whose last character is closer than this (band heights, along the band) to the
// frame's border, with ink there (contrast >= EDGE_INK of the date's own), is not handed out:
// a dekad mark may have been cut off
const EDGE_GAP = 2.0, EDGE_INK = 0.35;
// ink thinner than this (band heights) at the border does not count for the edge guard (opts.edgeThin; 0 = off)
const EDGE_THIN = 0.03;
// a year-month whose band goes on with ink closer than PARTIAL_GAP band heights after its last
// character, spanning PARTIAL_H of the band's height, is not handed out (opts.partialGap; 0 = off)
// (camera bench 13 sets: wrong summed 33.2 -> 31.2, no right date lost on exp-crop or the bench)
const PARTIAL_GAP = 1.3, PARTIAL_H = 0.5, PARTIAL_W = 0.05;
// opts.around: an end of the read line closer than EXT_GAP band heights to the frame's border is
// followed past it, over ink gaps under EXT_JOIN, at most EXT_LEN band heights
const EXT_GAP = 3, EXT_JOIN = 1.6, EXT_LEN = 6, EXT_MIN_SKEW = 8;
// straightening fill: false = edge pixels repeated, true = paper level (opts.fill)
const FILL = false;
// second look on by default: on ExpDate photos it cut wrong dates 4.1% -> 1.2% for 1.8% fewer
// right ones. In camera mode a missed frame is cheap (the next frame retries), a wrong date is not.
const RECHECK = true;
const AGREE = true;
// focus re-read margins left/right of the date characters, in band heights (0.7 on the right:
// more cut-off dates; 1.0 keeps the right count and fewer wrong)
const FOCUS_PAD = [0.5, 1.0];

function readTurns(model, img, o) {
  const g = toGray(img), w = img.width, h = img.height;
  let skew = estimateSkew(g, w, h);
  let best = readGray(model, g, w, h, skew, o);
  const both = o.skewBoth ?? SKEW_BOTH;
  if (!weak(best) && !both) return best;
  if (SKEW_RETRY) {
    const s2 = estimateSkew(g, w, h, SKEW_NORM_P);
    const d = Math.abs(((s2 - skew) % 180 + 270) % 180 - 90); // (modulo 180°)
    if (d >= 5) {
      const alt = readGray(model, g, w, h, s2, o);
      const P = { day: 3, dekad: 2, month: 1 }, pr = (r) => P[r.date?.precision] ?? 0;
      // (both: a confident read at the plain estimate may be a cut-off line, "2030.01.11" ->
      // "2030.01"; the other estimate wins with a more precise date)
      if (!weak(alt) ? (weak(best) || alt.score > best.score || (both === "prec" && pr(alt) > pr(best))) : alt.date && !best.date) { best = alt; skew = s2; }
    }
  }
  if (!weak(best)) return best;
  // the line direction is only known modulo 180°: try the other way up, then (tall box) ±90°.
  // Turns are taken relative to the estimated skew — re-estimating on a turned image can land
  // on the same upside-down solution again (+90° and -90° look alike).
  const turns = [180, ...(h > w * 0.8 ? [90, 270] : [])];
  for (const t of turns) {
    const alt = readGray(model, g, w, h, skew + t, o);
    alt.turn = t;
    if (!weak(alt) ? (weak(best) || alt.score > best.score) : alt.date && !best.date) best = alt;
  }
  return best;
}

// Read with the text straightened by `angle` degrees (any angle; |angle| < 3 is left as is).
function readGray(model, g, w, h, angle, o) {
  const skew = ((angle % 360) + 540) % 360 - 180; // -> [-180, 180)
  const w0 = w, h0 = h, g0 = g; // frame before straightening
  const rotated = Math.abs(skew) >= 3;
  if (rotated) ({ g, w, h } = rotateGray(g, w, h, skew, o.fill ? paperLevel(g) : undefined));
  const lines = textLines(g, w, h);
  const cands = [[0, h]];
  const [b0, b1] = textBand(g, w, h);
  if (b1 - b0 < h * 0.85) cands.push([b0, b1]);
  if (lines.length > 1)
    for (const l of lines) if (!cands.some(([a, b]) => Math.abs(a - l[0]) + Math.abs(b - l[1]) < 0.15 * (l[1] - l[0]))) cands.push(l);
  let best = null;
  const reads = [];
  // expect: the read only counts as a date when it gives this one (focus re-reads)
  const read = (y0, y1, x0, x1, expect) => {
    const inp = toInput(crop(g, w, y0, y1, x0, x1), x1 - x0, y1 - y0, model);
    const r = recognize(model, inp.x, inp.w);
    r.date = parseDate(r.text, { strict: o.strict });
    if (expect && r.date?.iso !== expect) r.date = null;
    r.band = [y0, y1];
    r.cols = [x0, x1];
    r.input = inp;
    reads.push(r);
    // a bare label line ("賞味期限") is never the answer; a manufacturing date (生产日期, 제조일자,
    // MFG) loses to an expiry line in the same box
    r.score = r.conf + (r.date ? 0.5 : 0) - (/\d/.test(r.text) ? 0 : 0.5) - (r.date?.type === "production" ? 0.6 : 0);
    if (!best || r.score > best.score) best = { ...r };
    return r;
  };
  // Detector (o.det, web/kigen-det.bin): read just the box it points at. A confident date there
  // skips the rule-based search below (every candidate line, strips, trims, focus).
  let fast = false, detBox = null;
  if (o.det) {
    // Straightening grows the canvas (45°: 972x404 -> ~970x970); squeezed to the detector's 48px
    // rows the date gets too small to find. Give it the centre at the frame's own size (the
    // rotation keeps the frame centred) and shift the box back.
    let d, ox = 0, oy = 0;
    if ((w !== w0 || h !== h0) && o.detCentre !== false) {
      const cw = Math.min(w, w0), ch = Math.min(h, h0);
      ox = Math.floor((w - cw) / 2); oy = Math.floor((h - ch) / 2);
      d = detectDate(o.det, crop(g, w, oy, oy + ch, ox, ox + cw), cw, ch);
      if (d.box) d.box = [d.box[0] + ox, d.box[1] + oy, d.box[2] + ox, d.box[3] + oy];
    } else d = detectDate(o.det, g, w, h);
    detBox = { box: d.box, score: d.score };
    if (d.box) {
      const [bx0, by0, bx1, by1] = d.box, bh = by1 - by0;
      const y0 = Math.max(0, Math.floor(by0 - DET_PAD[0] * bh)), y1 = Math.min(h, Math.ceil(by1 + DET_PAD[0] * bh));
      const t0 = Math.max(0, Math.floor(by0 - DET_PAD2 * bh)), t1 = Math.min(h, Math.ceil(by1 + DET_PAD2 * bh));
      // a confident date there gets a second look with a tighter band (readRegion's recheck frames
      // taller, which on the detector's already roomy band pulls in neighbouring lines and throws
      // right dates away). Both agree -> done; they count as `agree`, so no recheck follows.
      const settle = (x0, x1) => {
        const r = read(y0, y1, x0, x1);
        r.det = d.score;
        if (weak(r) || r.conf < (o.detConf ?? DET_FAST_CONF)) return false;
        const r2 = t1 - t0 >= 4 && (t0 !== y0 || t1 !== y1) ? read(t0, t1, x0, x1) : null;
        return !!r2?.date && r2.date.iso === r.date.iso;
      };
      // the box tends to stop short of the first / last glyph ("2021.05.16" -> "2021.05.1", a
      // different date): widen it over the ink clusters it touches
      let ix0 = bx0, ix1 = bx1;
      for (const [a, b] of inkClusters(g, w, Math.max(0, Math.floor(by0)), Math.min(h, Math.ceil(by1)), 0, w))
        if (b > bx0 && a < bx1) { ix0 = Math.min(ix0, a); ix1 = Math.max(ix1, b); }
      const x0 = Math.max(0, Math.floor(ix0 - DET_PAD[1] * bh)), x1 = Math.min(w, Math.ceil(ix1 + DET_PAD[2] * bh));
      if (y1 - y0 >= 4 && x1 - x0 >= 8) {
        fast = settle(x0, x1);
        // still cut short ("年3月31日", "27/03/3": wide gaps between the glyphs stop the clusters
        // above): once more over all the ink in that band, before the full rule-based search.
        // Off by default (opts.detWiden): on ExpDate photos it settled 1-4% more frames but added
        // wrong dates on far / tilted frames (other text at the date's height comes in)
        if (!fast && o.detWiden) {
          const [wx0, wx1] = inkCols(g, w, y0, y1);
          if (wx0 < x0 - 0.3 * bh || wx1 > x1 + 0.3 * bh) fast = settle(Math.min(wx0, x0), Math.max(wx1, x1));
        }
      }
    }
  }
  // (stopping at the first confident date was tried: 10-18% faster, but more wrong dates and
  // fewer 賞味/消費 labels on two-line boxes, so every candidate is read)
  if (!fast) for (const [y0, y1] of cands) read(y0, y1, ...inkCols(g, w, y0, y1));
  // no solid date: big print hidden by dense small print (only then — cheap, but every extra band
  // read on frames that already read well costs time and adds wrong dates)
  const near = (l) => cands.some(([a, b]) => Math.abs(a - l[0]) + Math.abs(b - l[1]) < 0.15 * (l[1] - l[0]));
  // (weak() alone is too lenient here: a squashed whole-box read of the big date often gives a
  // misread date at conf 0.6-0.9, which the recheck then throws away)
  const fromLine = lines.some(([a, b]) => a === best.band[0] && b === best.band[1]);
  if (!fast && (weak(best) || best.conf < 0.9 || !fromLine))
    for (const l of (o.bigMode === "big" ? bigLines(g, w, h, lines.raw) : o.bigMode === "off" ? [] : downUpLines(g, w, h)))
      if (!near(l)) { cands.push(l); lines.push(l); read(l[0], l[1], ...inkCols(g, w, l[0], l[1])); }
  // no solid date: look for lines strip by strip (box framed loosely, other text beside the date).
  // Only then — on boxes that already read well they cost ~25ms and add wrong dates.
  if (!fast && weak(best) && o.strips !== false) {
    const sl = stripLines(g, w, h);
    for (const l of sl)
      if (!near(l)) { cands.push(l); read(l[0], l[1], ...inkCols(g, w, l[0], l[1])); }
    if (weak(best))
      // (only a band not read yet: re-reading a known band with strip columns mostly cuts the
      // date short, "2021.11.17" -> "2021.1", a month date that then wins)
      for (const { a, b, x0, x1 } of sl.singles ?? []) if (!near([a, b])) read(a, b, ...stripCols(g, w, a, b, x0, x1));
  }
  // Junk at a line's ends (label border, cut neighbour glyphs, lot code) turns "2022.09.10"
  // into "22022.09.10" / "2021.11.17I". If no solid date came out, re-read the most confident
  // lines without their outermost ink cluster. Cutting a real part ("25 09 2021" -> "25 09")
  // leaves a yearless/broken date, which strict parsing drops, so the right variant wins.
  if (weak(best))
    for (const r of [...reads].filter((r) => /\d{2}/.test(r.text)).sort((p, q) => q.conf - p.conf).slice(0, 2)) {
      const [y0, y1] = r.band, cl = inkClusters(g, w, y0, y1, ...r.cols);
      if (cl.length < 2) continue;
      const pad = Math.round((y1 - y0) * 0.3), [x0, x1] = r.cols;
      const L = Math.max(x0, cl[1][0] - pad), R = Math.min(x1, cl[cl.length - 2][1] + pad);
      read(y0, y1, L, x1);
      read(y0, y1, x0, R);
      if (cl.length >= 3 && R - L > (y1 - y0)) read(y0, y1, L, R);
      if (!weak(best)) break;
    }
  // Focus: with the phone held far away the line also holds other text beside the date, which
  // gets glued to it ("22021.10.06 BL04"). Find the characters a date parses from, map them back
  // to x through where the model emitted them, and re-read just that stretch.
  if (!fast && o.focus !== false)
    for (const r of [...reads].filter((r) => r.pos && /\d{2}/.test(r.text)).sort((p, q) => q.score - p.score).slice(0, 2)) {
      const sp = dateSpan(r.text, o.strict);
      if (!sp) continue;
      const [y0, y1] = r.band, [x0, x1] = r.cols, k = r.input.w * (y1 - y0) / model.h, bh = y1 - y0;
      // a character is emitted before its right edge: more room on the right
      const L = Math.max(x0, Math.floor(x0 + r.pos[sp[0]] * k - FOCUS_PAD[0] * bh));
      const R = Math.min(x1, Math.ceil(x0 + r.pos[sp[1] - 1] * k + FOCUS_PAD[1] * bh));
      if (R - L > 0.8 * (x1 - x0) || R - L < bh) continue; // already snug / nonsense
      // it has to confirm the date found in the wider read: a cut-off re-read ("18/04/2021" ->
      // "18/04/2") otherwise parses to a different date and slips through
      const iso = parseDate([...r.text].slice(...sp).join(""), { strict: o.strict }).iso;
      read(y0, y1, L, R, iso).focus = true;
    }
  // label from a neighbouring line; one telltale kanji is enough there ("2費期", "2味:")
  if (best.date && !best.date.kind) {
    // reference = the single line the date was read from (best may be the whole box)
    const isLine = (r) => lines.length > 1 && lines.some(([a, b]) => Math.abs(a - r.band[0]) + Math.abs(b - r.band[1]) < 0.15 * (b - a));
    const ref = reads.filter((r) => r.date && isLine(r)).sort((p, q) => q.conf - p.conf)[0] ?? best;
    for (const r of reads) {
      if (r === ref || !isLine(r)) continue; // only a separately split line can be the label line
      // a real label line sits beside the date line, about as tall, with ~no digits;
      // halves of a wrongly split date line overlap it or are much shorter
      const [a, b] = r.band, [c, d] = ref.band;
      if (Math.min(b, d) - Math.max(a, c) > 0.3 * (b - a) || b - a < 0.6 * (d - c)) continue;
      if ((r.text.match(/\d/g) || []).length > 2) continue;
      // a 제조일자 / 生产日期 / MFG line above an unlabelled date makes it a manufacturing date
      const k = labelOf(r.text) ?? (/[消費]/.test(r.text) ? { kind: "消費期限", type: "expiry" }
        : /[賞味]/.test(r.text) ? { kind: "賞味期限", type: "expiry" } : null);
      if (k) { best.date = { ...best.date, ...k }; break; }
    }
  }
  best.lines = lines;
  best.detFast = fast; // the detector's box alone settled it (no rule-based search)
  if (detBox) best.detBox = detBox; // the detector's box (straightened image) and score
  best.skew = skew;
  best.turn = 0;
  // canvas (straightened) -> frame pixel coordinates (rotateGray's mapping), and whether a canvas
  // point shows the frame itself rather than straightening fill
  const an = skew * Math.PI / 180, ca = Math.cos(an), sa = Math.sin(an);
  const toFrame = (X, Y) => rotated ? [(X - w / 2) * ca - (Y - h / 2) * sa + w0 / 2 - 0.5, (X - w / 2) * sa + (Y - h / 2) * ca + h0 / 2 - 0.5] : [X, Y];
  const inside = (X, Y) => {
    if (X < 0 || X > w - 1 || Y < 0 || Y > h - 1) return false;
    const [fx, fy] = toFrame(X, Y);
    return fx >= -0.5 && fx <= w0 - 0.5 && fy >= -0.5 && fy <= h0 - 0.5;
  };
  // the source the chosen read's band / columns refer to: the canvas, or (beyond the frame) a strip
  let G = g, GW = w, GH = h, valid = inside;
  // The line runs out of the frame (a tilted label in a flat guide: its ends cross the guide's top /
  // bottom edge, "R9.3.31" -> "R9.3.3", "R8.1.31" -> "28.1.31"). With the camera picture around the
  // frame (opts.around), follow the band past the frame there and read it again.
  // (only on a frame straightened by EXT_MIN_SKEW or more: near 0° a date touching the guide's side
  // read right and the longer stretch beside it cost right dates)
  const tilt = Math.abs(((skew % 180) + 270) % 180 - 90);
  if (o.around && tilt >= EXT_MIN_SKEW && best.pos && /\d/.test(best.text)) {
    const ext = extendBand(model, o, best, g, w, h, toFrame, inside, w0, h0);
    if (ext) {
      const { r, strip } = ext;
      r.score = r.conf + (r.date ? 0.5 : 0);
      // judged on the date's own characters: the longer stretch often picks up other text
      // beside the date ("BB0月15日10.01.21")
      const dc = r.date ? dateConf(r.text, r.probs, r.date.iso, o.strict) ?? 0 : 0;
      const P = { day: 3, dekad: 2, month: 1 }, pr = (d) => P[d?.precision] ?? 0;
      const span = (t, d) => { const sp = d && findDate([...t], d.iso, o.strict, d); return sp ? sp[1] - sp[0] : 0; };
      if (r.date && sameDate(r.date, best.date)) best.extendedSame = true;
      else if (r.date && dc >= (o.minConf ?? MIN_CONF) && (!best.date || pr(r.date) > pr(best.date)
          || (pr(r.date) === pr(best.date) && span(r.text, r.date) > span(best.text, best.date)))) {
        // more of the line came in: "R9.3.3" -> "R9.3.31", "2030.01" -> "2030.01.11"
        reads.push(r);
        best = { ...best, ...r, extended: true, was: best.text };
        ({ g: G, w: GW, h: GH, valid } = strip);
      } else if (best.date && !findDate([...r.text], best.date.iso, o.strict, best.date))
        // the line seen in full does not hold the date read from the cut one: not handed out
        best.extConflict = r.text;
    }
  }
  // second look at the chosen line with slightly different vertical framing (for readRegion)
  // (taller framing; rows beyond the image are edge rows repeated — shrinking cut glyphs)
  const [vy0, vy1] = best.band, [vx0, vx1] = best.cols, e = Math.max(1, Math.round((vy1 - vy0) * 0.12));
  best.recheck = () => {
    const cw = vx1 - vx0, nh = vy1 - vy0 + 2 * e, buf = new Float32Array(cw * nh);
    for (let y = 0; y < nh; y++) {
      const sy = Math.min(GH - 1, Math.max(0, vy0 - e + y));
      buf.set(G.subarray(sy * GW + vx0, sy * GW + vx1), y * cw);
    }
    const inp = toInput(buf, cw, nh, model);
    return recognize(model, inp.x, inp.w).text;
  };
  // Where the date line runs into the frame's border. Followed along the band in the straightened
  // canvas from the date's last character until the band leaves the frame as it came in (the right
  // edge; on a tilted label often the top or bottom edge, where straightening fills streaks), in
  // band heights; and how much ink sits in the band just before that point, against the date's own
  // contrast. A cut-off last glyph shows as ink there ("2028.07初" -> "2028.07", the month's end).
  // Lines above / below the date stay out of it (they are other rows of the straightened canvas;
  // the frame's last columns as a whole picked them up on tilted labels: "BB 2026.02" stopped).
  if (best.date && best.pos) {
    const sp = findDate([...best.text], best.date.iso, o.strict);
    if (sp) {
      const bh = vy1 - vy0, kx = best.input.w * bh / model.h;
      const xr = vx0 + best.pos[sp[1] - 1] * kx, yc = (vy0 + vy1) / 2;
      const dy = 0.3 * bh, step = Math.max(0.5, bh / 12);
      let xb = xr;
      while (valid(xb + step, yc - dy) && valid(xb + step, yc) && valid(xb + step, yc + dy) && xb - xr < 50 * bh) xb += step;
      best.edgeGap = (xb - xr) / bh;
      const ya = Math.max(0, Math.round(yc - dy)), yb = Math.min(GH, Math.round(yc + dy) + 1);
      const ea = Math.max(0, Math.floor(xb - Math.max(2, 0.15 * bh))), eb = Math.min(GW, Math.ceil(xb) + 1);
      // Only ink about as heavy as the date's counts: strokes thinner than ~EDGE_THIN band heights
      // (small print the date was stamped over, "2023.11" across a 栄養成分表示 table) are closed
      // away first; a cut 初 / 上旬 has the date's own strokes and stays.
      const da = Math.max(0, Math.floor(vx0)), db = Math.min(GW, Math.ceil(xr));
      const rr = o.edgeThin ?? EDGE_THIN, r = rr > 0 ? Math.max(1, Math.round(rr * bh)) : 0;
      const C = r ? thinOff(G, GW, GH, Math.min(da, ea), Math.max(db, eb), ya, yb, r) : null;
      const at = (x, y) => C ? C.g[(y - ya) * C.w + (x - C.x0)] : G[y * GW + x];
      let elo = Infinity, ehi = -Infinity, blo = Infinity, bhi = -Infinity;
      for (let y = ya; y < yb; y++) {
        for (let x = da; x < db; x++) {
          const v = at(x, y);
          if (v < blo) blo = v; if (v > bhi) bhi = v;
        }
        for (let x = ea; x < eb; x++) {
          if (!valid(x, y)) continue;
          const v = at(x, y);
          if (v < elo) elo = v; if (v > ehi) ehi = v;
        }
      }
      best.edgeInk = ehi > elo && bhi > blo ? (ehi - elo) / (bhi - blo) : 0;
      // What follows the date in its band: the first ink cluster starting past its last character
      // (gap in band heights, width, and how much of the band's height its ink spans). A dropped
      // day leaves glyph-sized ink right there ("2022.11.14" read "2022.11", the month's end).
      const y0b = Math.max(0, Math.floor(vy0)), y1b = Math.min(GH, Math.ceil(vy1));
      const xe = Math.min(GW, Math.ceil(xr + 4 * bh));
      if (y1b - y0b >= 4 && xe - Math.floor(xr) > 2) {
        const cl = inkClusters(G, GW, y0b, y1b, Math.max(0, Math.floor(xr)), xe);
        const nx = cl.find(([a]) => a > xr + 0.05 * bh && valid(a, yc));
        if (nx) {
          const [a, b] = nx;
          let mx = 0;
          const rows = new Float32Array(y1b - y0b);
          for (let y = y0b; y < y1b; y++) {
            let e = 0;
            for (let x = Math.max(1, a); x < b; x++) e += Math.abs(G[y * GW + x] - G[y * GW + x - 1]);
            rows[y - y0b] = e;
            if (e > mx) mx = e;
          }
          let lo = 0, hi = rows.length - 1;
          while (lo < hi && rows[lo] < 0.2 * mx) lo++;
          while (hi > lo && rows[hi] < 0.2 * mx) hi--;
          best.after = { gap: (a - xr) / bh, w: (b - a) / bh, h: (hi - lo + 1) / (y1b - y0b) };
        }
      }
    }
  }
  // another read with different framing already gave the same date: a second look for free
  const same = (a, b) => a[0] === b[0] && a[1] === b[1];
  // (a focus re-read counts too: it only keeps a date that the wider read also gave)
  best.agree = !!best.date && reads.some((r) => sameDate(r.date, best.date) && !(same(r.band, best.band) && same(r.cols, best.cols)));
  best.candidates = reads.map(({ text, conf, band }) => ({ text, conf, band }));
  return best;
}

// ------------------------------------------------------------------ parsing
const KNUM = { "〇": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9 };

function kanjiToDigits(s) { // 二〇二五年十二月三十一日 -> 2025年12月31日
  return s.replace(/[〇一二三四五六七八九十]+/g, (m) => {
    if (!m.includes("十")) return [...m].map((c) => KNUM[c]).join("");
    const [a, b] = m.split("十");
    return String((a ? KNUM[a] : 1) * 10 + (b ? KNUM[b] : 0));
  });
}

// English month names -> "#MM#" marker. OCR slips (AU6, EEB, PPR) are accepted when exactly
// one month is one character away; digits only count as their look-alike letter.
const MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"];
const LOOK = { 0: "O", 1: "I", 2: "Z", 5: "S", 6: "G", 8: "B" };
function markMonths(s) {
  let out = "", i = 0;
  const isL = (c) => c >= "A" && c <= "Z";
  while (i < s.length) {
    const t = s.slice(i, i + 3);
    if (t.length === 3 && !isL(s[i - 1] ?? "") && !isL(s[i + 3] ?? "") && (t.match(/[A-Z]/g) || []).length >= 2) {
      let mi = MONTHS.indexOf(t);
      if (mi < 0) {
        const u = [...t].map((c) => LOOK[c] ?? c).join("");
        if (/^[A-Z]{3}$/.test(u)) {
          const near = MONTHS.map((m, k) => [k, [...m].filter((c, j) => c !== u[j]).length]).filter(([, d]) => d <= 1);
          if (near.length === 1) mi = near[0][0];
        }
      }
      if (mi >= 0) { out += `#${pad2(mi + 1)}#`; i += 3; continue; }
    }
    out += s[i++];
  }
  return out;
}

// one-kanji forms (令7.12.31 / 平31.4.30 / 昭64.1.7) are common abbreviations on labels
const ERA = { R: 2018, H: 1988, S: 1925, "令和": 2018, "平成": 1988, "昭和": 1925, "令": 2018, "平": 1988, "昭": 1925 };
const pad2 = (n) => String(n).padStart(2, "0");

function mkDate(y, m, d) {
  if (y < 100) y += 2000;
  if (y >= 2500 && y <= 2650) y -= 543; // Thai Buddhist era (2569 = 2026)
  if (m < 1 || m > 12 || y < 1950 || y > 2099) return null;
  if (d == null) return { y, m };
  const dim = new Date(y, m, 0).getDate();
  if (d < 1 || d > dim) return null;
  return { y, m, d };
}

// Date labels. type "expiry" = best-before / use-by, "production" = manufacturing date, which
// must never be taken for the expiry (Chinese/Korean labels often print both).
// kind keeps the Japanese names for 賞味/消費 and EXP/BB/USE BY (backward compatible); other
// labels are reported as printed (유통기한, 保质期, 有效日期, 제조일자, 生产日期, MFG ...).
const LABELS = [
  [/消費期限|消費|USE ?BY/, "消費期限", "expiry"],
  [/賞味期限|賞味|BEST ?BEFORE|EXP|BB/, "賞味期限", "expiry"],
  [/소비기한/, "소비기한", "expiry"],
  [/유통기한/, "유통기한", "expiry"],
  [/품질유지기한/, "품질유지기한", "expiry"],
  [/保质期|保質期/, "保质期", "expiry"],
  [/有效期|有效日期|有效期限/, "有效期", "expiry"],
  [/到期日|保存期限/, "到期日", "expiry"],
  [/HSD/, "HSD", "expiry"],
  [/SEBELUM/, "賞味期限", "expiry"],                    // ID/MY: BAIK DIGUNAKAN SEBELUM / GUNA SEBELUM
  [/製造年月日|製造日期|製造日|生产日期|生產日期|生产|生產/, "製造日", "production"],
  [/제조일자|제조일|생산일|제조/, "제조일자", "production"],
  [/MFG|MFD|PROD|PRD|NSX|PRODUKSI/, "MFG", "production"],
];
function labelOf(text) {
  const s = (text || "").normalize("NFKC").toUpperCase();
  // an expiry label wins when a line carries both ("製造 2026.01 賞味期限 2026.12")
  for (const [re, kind, type] of LABELS) if (type === "expiry" && re.test(s)) return { kind, type };
  for (const [re, kind, type] of LABELS) if (type === "production" && re.test(s)) return { kind, type };
  return null;
}

// "賞味期限 R7.12.31 A3" -> {kind:"賞味期限", type:"expiry", iso:"2025-12-31", precision:"day", ...}
// opts.today: reference date for plausibility (default: now)
export function parseDate(text, opts = {}) {
  if (!text) return null;
  let s = kanjiToDigits(text.normalize("NFKC")).replace(/元年/g, "1年")
    // Korean 2026년 3월 31일까지 / Chinese 至 2026年… : same structure as 年月日
    .replace(/(\d)\s*년/g, "$1年").replace(/(\d)\s*월/g, "$1月").replace(/(\d)\s*일/g, "$1日")
    // Korean 10-day parts -> the Japanese marks: 상순/초순/월초 = 上旬, 중순 = 中旬, 하순 = 下旬,
    // 월말/말일/말 = 末, 초 = 初 (a bare 초 / 말 / 중 counts only where a bare 初 / 末 / 中 would)
    .replace(/상순|초순/g, "上旬").replace(/중순/g, "中旬").replace(/하순/g, "下旬")
    .replace(/월말|말일/g, "月末").replace(/월초/g, "月初")
    .replace(/(?<=[\d月.\/\-\s])말(?=$|\s|까)/g, "末").replace(/(?<=[\d月.\/\-\s])초(?=$|\s|까)/g, "初")
    .replace(/까지|迄|至/g, " ")
    .replace(/\s*([.\/\-:年月])\s*/g, "$1")          // "R8. 11. 16" -> "R8.11.16"
    .replace(/([年月])[.\/\-]+(?=\d)/g, "$1")        // "２０２６年　／　０８月　／　１１日" -> "2026年08月11日"
    .replace(/(\d)\s+(?=[日旬])/g, "$1")             // "2026 年 04 月 23 日" (spaced print)
    .replace(/(令和|平成|昭和|民國|民国)\s+(?=\d)/g, "$1") // "令和 8 年"
    .replace(/(^|[^A-Z])([RHS]) (?=\d)/g, "$1$2");   // "R 8.11.16"
  const label = labelOf(s);
  // day-first regions label in Latin script (EXP, BB, HSD, SEBELUM ...); judged before the
  // label words are stripped below
  const foreign = /EXP|BB|BEST|USE ?BY|HSD|NSX|SEBELUM|MFG|MFD/.test(s);
  const kind = label?.kind ?? null, type = label?.type ?? null;
  // both labels on one line ("MFG 2026.01.15 EXP 2027.01.14"): keep only the expiry part
  const reOf = (t) => new RegExp(LABELS.filter((l) => l[2] === t).map((l) => l[0].source).join("|"), "g");
  const ex = [...s.matchAll(reOf("expiry"))], pr = [...s.matchAll(reOf("production"))];
  if (ex.length && pr.length) {
    const e = ex[0].index, p = pr[0].index;
    s = e > p ? s.slice(e) : s.slice(0, p);
  }
  // drop label words so an era letter glued to them still parses: "EXPH1.12.12", "BBR8.3.1"
  s = markMonths(s.replace(/BEST ?BEFORE|USE ?BY|EXP\.?|BB|MFG|MFD|PROD|HSD|NSX/g, " "))
    .replace(/(?<=\d)O(?![A-Z])|(?<![A-Z])O(?=\d)/g, "0"); // "2022.09.1O", "202O" (letter O next to digits)
  // date and time as one digit run: 20261231235959 (YYYYMMDDhhmmss) / 202612312359 (YYYYMMDDhhmm),
  // or the time apart: "20261231 2359" / "20261231 235959". The time is taken only when it is one
  // (hh < 24, mm / ss < 60); the date goes on as the compact 8-digit form.
  let ctime = null;
  s = s.replace(/(?<!\d)(20\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01]))\s?([01]\d|2[0-3])([0-5]\d)([0-5]\d)?(?!\d)/,
    (all, date, h, mi) => { ctime = `${h}:${mi}`; return date + " "; });
  // time: 14時 / 14時30分 / 午後2時 / 14:30
  let time = ctime;
  const tm = s.match(/(午前|午後)?(\d{1,2})時(?:(\d{1,2})分)?|(?:^|\D)(\d{1,2}):(\d{2})(?!\d)/);
  if (tm && !time) {
    let h = +(tm[2] ?? tm[4]);
    const mi = +(tm[3] ?? tm[5] ?? 0);
    if (tm[1] === "午後" && h < 12) h += 12;
    if (tm[1] === "午前" && h === 12) h = 0;
    if (h <= 24 && mi < 60) time = `${pad2(h)}:${pad2(mi)}`;
  }
  s = s.replace(/(午前|午後)?\d{1,2}時(\d{1,2}分)?|(^|\D)\d{1,2}:\d{2}(?!\d)/g, "$3 "); // drop time
  // strict: a wrong expiry entered silently is worse than no read. A digit run of 5+ glued to a
  // separator means the year is broken ("22027/03/31": label edge read as "2") -> no date.
  if (opts.strict && /\d{5,}[.\/\-年]|[.\/\-]\d{5,}/.test(s)) return null;
  let cands = findCandidates(s, kind, opts.today || new Date(), !!time, /有效|保存期限|製造|生產|到期|民國|民国/.test(s), foreign);
  if (opts.strict) cands = cands.filter((c) => !c.loose);
  if (!cands.length) return null;
  const r = cands[0];
  let part = null;
  // 上旬/初旬/初/月初 = 1-10, 中旬/中 = 11-20, 下旬/末/月末 = 21-end
  if (!r.d) {
    // a bare 初 / 中 / 末 counts only at the end or before a space / 旬 / 日: glued to more junk it is
    // usually a misread lot-code symbol ("2028年02月+AJ" read as "2028年02月中지" / "中0")
    const pm = s.match(/上旬|初旬|月初|中旬|下旬|月末|(?:初|中|末)(?=$|\s|[旬日])/);
    if (pm) part = /上|初/.test(pm[0]) ? "上" : /中/.test(pm[0]) ? "中" : "下";
  }
  const precision = r.d ? "day" : part ? "dekad" : "month";
  let iso = `${r.y}-${pad2(r.m)}` + (r.d ? `-${pad2(r.d)}` : "");
  // report the last day of the range (conservative for expiry)
  const last = part ? { 上: 10, 中: 20, 下: new Date(r.y, r.m, 0).getDate() }[part] : null;
  const latest = r.d ? iso : `${r.y}-${pad2(r.m)}-${pad2(last ?? new Date(r.y, r.m, 0).getDate())}`;
  const toIso = (c) => `${c.y}-${pad2(c.m)}` + (c.d ? `-${pad2(c.d)}` : "");
  const alternatives = [...new Set(cands.slice(1).filter((c) => c.score >= r.score - 2 && (!r.d || c.d)).map(toIso))]
    .filter((v) => v !== iso);
  return { kind, type, iso, precision, part, latest, time, order: r.order, alternatives };
}

// month-day without a year: this year, or next year if it already passed (>60 days ago)
function inferYear(m, d, today) {
  const y = today.getFullYear();
  return new Date(y, m - 1, d) < new Date(y, today.getMonth(), today.getDate() - 60) ? y + 1 : y;
}

// All readings of every date-like token, best first.
// Explicit forms (era, 年月日) beat bare digit groups; for bare digits every
// order (YMD / DMY / MDY) is tried and judged by validity and plausibility.
function findCandidates(s, kind, today, hasTime, taiwan = false, foreign = false) {
  const out = [];
  const t0 = Date.UTC(today.getFullYear(), today.getMonth(), today.getDate());
  // loose = a reading that OCR noise produces easily ("2/8", "03/31"); dropped in strict mode
  const add = (y, m, d, order, base, loose = false) => {
    const r = mkDate(y, m, d);
    if (!r) return;
    const days = (Date.UTC(r.y, r.m - 1, r.d || 15) - t0) / 864e5;
    // expiry dates sit near today, mostly in the future
    const plaus = days >= -400 && days <= 6 * 366 ? 3 : days >= -3 * 366 && days <= 12 * 366 ? 1 : 0;
    // loose "far": doubtful only when the date is not near today ("26.03" yes, "10.08" -> 2010 no)
    if (loose === "far") loose = plaus < 3;
    out.push({ ...r, order, score: base + plaus, loose });
  };
  const marked = /[旬末初中月]/.test(s); // "26.4月初" / "R8.3下旬": a two-part date with an explicit part
  let m;
  // trailing 日 is optional (OCR often drops it), but a bare day must not run into a lot code
  for (m of s.matchAll(/(令和|平成|昭和|令|平|昭)(\d{1,2})年(\d{1,2})月(?:(\d{1,2})(?:日|(?![\dA-Z])))?/g))
    add(ERA[m[1]] + +m[2], +m[3], m[4] && +m[4], "era", 10);
  // R8.3.31 / 令和9.3.31
  // (?!\d): "H05.05.2022" is not 平成5年5月20日
  for (m of s.matchAll(/(?:^|[^A-Z])(令和|平成|昭和|令|平|昭|[RHS])(\d{1,2})[.\/\-年](\d{1,2})(?:[.\/\-月](\d{1,2}))?(?![\d]|[.\/\-]\d)/g))
    add(ERA[m[1]] + +m[2], +m[3], m[4] && +m[4], "era", 9);
  // Taiwan (ROC) era: 民國115年3月31日 / 民國115.03.31; a bare 3-digit year (115.03.31) only
  // next to a Taiwanese label (有效日期, 製造日期 ...) — elsewhere it is likely a broken year
  for (m of s.matchAll(/(民國|民国)(\d{2,3})[年.\/\-](\d{1,2})(?:[月.\/\-](\d{1,2}))?(?![\d]|[.\/\-]\d)/g))
    add(1911 + +m[2], +m[3], m[4] && +m[4], "roc", 10);
  for (m of s.matchAll(/(?<![\d.\/\-])(1[01]\d)[年.\/\-](\d{1,2})[月.\/\-](\d{1,2})(?!\d)/g))
    add(1911 + +m[1], +m[2], +m[3], "roc", 7, !taiwan);
  for (m of s.matchAll(/(?<!\d)(\d{2}|\d{4})年(\d{1,2})月(?:(\d{1,2})日)?/g))
    add(+m[1], +m[2], m[3] && +m[3], "YMD", 8);
  for (m of s.matchAll(/(?<![\d年])(\d{1,2})月(\d{1,2})日/g)) // 11月9日 (no year)
    add(inferYear(+m[1], +m[2], today), +m[1], +m[2], "MD", 7);
  // month names (marked #MM#): 24.APR.2021 / AUG 13 2021 / AUG292020 / 2022.JUN.14 / NOV.2021
  const S = "[.\\/\\- ]*";
  for (m of s.matchAll(new RegExp(`(?<!\\d)(\\d{1,2})${S}#(\\d\\d)#${S}(\\d{4}|\\d{2})(?!\\d)`, "g")))
    add(+m[3], +m[2], +m[1], "DMY", 9);
  for (m of s.matchAll(new RegExp(`#(\\d\\d)#${S}(\\d{1,2})(?:[.\\/\\- ]+(\\d{4}|\\d{2})|(\\d{4}))(?!\\d)`, "g")))
    add(+(m[3] ?? m[4]), +m[1], +m[2], "MDY", 9);
  for (m of s.matchAll(new RegExp(`(?<!\\d)(\\d{4})${S}#(\\d\\d)#${S}(\\d{1,2})(?!\\d)`, "g")))
    add(+m[1], +m[2], +m[3], "YMD", 9);
  for (m of s.matchAll(new RegExp(`#(\\d\\d)#${S}(\\d{4})(?!\\d)`, "g")))
    add(+m[2], +m[1], null, "MY", 8);
  if (out.length) return out.sort((a, b) => b.score - a.score);

  const P = { YMD: 3, DMY: foreign ? 2.5 : 1.5, MDY: foreign ? 1.5 : 0.5 };
  // separated: a.b.c or a.b
  for (m of s.matchAll(/(?<![\dA-Z])(\d{1,4})[.\/\- ](\d{1,2})(?:[.\/\- ](\d{1,4}))?(?![\dA-Z])/g)) {
    const [a, b, c] = [m[1], m[2], m[3]];
    if (c) {
      // An end glyph cut off by the frame edge and left out by the recognizer leaves a shorter
      // date that still parses: "2021/12/15" -> "021/12/15" (= 21.12.2015), "2022.09.10" ->
      // "2022.09.1", "11.09.2021" -> "1.09.2021". A 3-digit field is neither a year nor a day, and
      // a 1-digit outer field (the cut end) beside a zero-padded inner one is not how a coder
      // prints: both loose (dropped in strict mode). ("2026.9/06" is not a cut shape: kept.)
      const three = a.length === 3 || c.length === 3;
      const mixed = (outer, inner) => outer.length === 1 && inner.length === 2 && inner[0] === "0";
      if (a.length !== 4 && (c.length === 4 || c.length === 2)) {
        // "7/2/10" with a 2-digit year is usually 令7/2/10 with the era lost, not 7 Feb 2010
        const lostEra = a.length === 1 && c.length === 2, cut = three || mixed(a, b);
        add(+c, +b, +a, "DMY", P.DMY + (c.length === 4 ? 0.5 : 0), lostEra || cut);
        add(+c, +a, +b, "MDY", P.MDY + (c.length === 4 ? 0.5 : 0), lostEra || cut);
        // Thai labels often print the Buddhist-era year with 2 digits: 31/03/69 = 2569 = 2026
        if (c.length === 2 && +c >= 60 && +c <= 80) add(2500 + +c, +b, +a, "DMY", P.DMY, lostEra || cut);
      }
      if (c.length <= 2 && (a.length === 4 || a.length === 2)) add(+a, +b, +c, "YMD", P.YMD + (a.length === 4 ? 1 : 0), mixed(c, b));
    } else {
      // a two-part date touching a separator is a cut-off three-part one ("2022.01.", "/12/2021")
      // ("2026.9/CK", "2026.9/0K": a lot code after the separator is not a cut-off day)
      const nx = m.index + m[0].length;
      const cut = /[.\/\-]/.test(s[m.index - 1] ?? "") || (/[.\/\-]/.test(s[nx] ?? "") && !/^\s?\d?[A-Z]/.test(s.slice(nx + 1, nx + 4)));
      if (a.length === 4 || a.length === 2) add(+a, +b, null, "YM", 2 + (a.length === 4 ? 1 : 0), cut || (a.length === 2 && !marked && "far"));
      if (a.length <= 2 && b.length === 2) add(+b, +a, null, "MY", 1, cut || !marked);
      // 11.09 14:00 -> month-day without year (likely when a time follows)
      if (a.length <= 2) add(inferYear(+a, +b, today), +a, +b, "MD", hasTime ? 4 : 0.5, !hasTime);
    }
  }
  // a complete date with a 4-digit year and one separator kind, with a single letter glued to an
  // end ("X2023.01.13", "2022.07.27B", "15/03/2022X": label border or lot code read into the
  // line). Only next to a field that a glued digit could not extend into a valid date (4-digit
  // year, 2-digit day), so a letter that was really a digit cannot change the date. A short
  // first field after a letter ("H05.05.2022") may be the tail of a code: not taken.
  for (m of s.matchAll(/(?<![\dA-Z])([A-Z]?)(\d{4})([.\/\-])(\d{1,2})\3(\d{2}|\d(?![A-Z]))([A-Z]?)(?![\dA-Z])/g))
    if (m[1] || m[6]) add(+m[2], +m[4], +m[5], "YMD", P.YMD + 0.5);
  for (m of s.matchAll(/(?<![\dA-Z])(\d{1,2})([.\/\-])(\d{1,2})\2(\d{4})[A-Z](?![\dA-Z])/g)) {
    add(+m[4], +m[3], +m[1], "DMY", P.DMY); add(+m[4], +m[1], +m[3], "MDY", P.MDY);
  }
  // MM.YYYY
  for (m of s.matchAll(/(?<!\d)(\d{1,2})[.\/\-](\d{4})(?!\d)/g))
    add(+m[2], +m[1], null, "MY", 2, /[.\/\-]/.test(s[m.index - 1] ?? "") || /[.\/\-]/.test(s[m.index + m[0].length] ?? ""));
  // compact digits: 20260811, 260917, 11082026, 170926
  for (m of s.matchAll(/(?<![\d])(\d{8}|\d{6})(?!\d)/g)) {
    const n = m[1], q = (i, l) => +n.slice(i, i + l);
    if (n.length === 8) {
      add(q(0, 4), q(4, 2), q(6, 2), "YMD", P.YMD + 1);
      add(q(4, 4), q(2, 2), q(0, 2), "DMY", P.DMY + 0.5);
      add(q(4, 4), q(0, 2), q(2, 2), "MDY", P.MDY + 0.5);
    } else {
      add(q(0, 2), q(2, 2), q(4, 2), "YMD", P.YMD);
      // "EXP 310326" (SE Asia, Europe): day first; unlabelled / Japanese "260331": year first
      add(q(4, 2), q(2, 2), q(0, 2), "DMY", P.DMY + (foreign ? 1 : 0));
      add(q(4, 2), q(0, 2), q(2, 2), "MDY", P.MDY);
      // a 6-digit run can also be YYYYMM (202608)
      add(q(0, 4), q(4, 2), null, "YM", 1.5);
    }
  }
  return out.sort((a, b) => b.score - a.score || (b.d ? 1 : 0) - (a.d ? 1 : 0));
}
