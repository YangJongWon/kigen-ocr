// Real cigarette / heat-stick pack-bottom photos: datasets/tobacco/labels.json (not published).
//   { "items": [ { "file": "mevius_01.jpg", "maker": "jt", "text": "2027.03", "bbox": [x0, y0, x1, y1] } ] }
// maker: jt (expiry printed as year.month) | pm | bat | as | ktg | ploom (codes: no expiry date).
// bbox (optional): the date / code line; without it the whole photo is read (photos framed like the
// app's guide). JPEG only.
//   node eval_tobacco_real.mjs            MODEL=web/other.bin  SHOW=1
import { readFileSync, existsSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import jpeg from "jpeg-js";
import * as K from "./web/kigen-ocr.js";

const ROOT = dirname(fileURLToPath(import.meta.url));
const LAB = join(ROOT, "datasets/tobacco/labels.json");
if (!existsSync(LAB)) { console.log("no datasets/tobacco/labels.json yet"); process.exit(0); }
const b = readFileSync(join(ROOT, process.env.MODEL || "web/kigen.bin"));
const model = await K.loadModel(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
const set = JSON.parse(readFileSync(LAB, "utf8"));
const norm = (s) => s.normalize("NFKC").replace(/[\s.\/\-:]/g, "");
const st = {};
for (const it of set.items) {
  const raw = jpeg.decode(readFileSync(join(ROOT, "datasets/tobacco", it.file)), { useTArray: true, formatAsRGBA: true, maxMemoryUsageInMB: 1024 });
  let [x0, y0, x1, y1] = it.bbox ?? [0, 0, raw.width, raw.height];
  if (it.bbox) {
    const p = Math.round((y1 - y0) * 0.3);
    x0 = Math.max(0, x0 - p); y0 = Math.max(0, y0 - p); x1 = Math.min(raw.width, x1 + p); y1 = Math.min(raw.height, y1 + p);
  }
  const w = x1 - x0, h = y1 - y0, data = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) data.set(raw.data.subarray(((y0 + y) * raw.width + x0) * 4, ((y0 + y) * raw.width + x1) * 4), y * w * 4);
  const r = K.readRegion(model, { data, width: w, height: h });
  const expiry = it.maker === "jt";
  const gt = expiry ? K.parseDate(it.text, { strict: false })?.iso : null;
  // jt: right / wrong / none like any date; codes: any date returned is wrong, none is right
  const out = expiry ? (r.date ? (r.date.iso === gt ? "right" : "wrong") : "none") : (r.date ? "wrong" : "right");
  const seen = norm(r.text).includes(norm(it.text));
  const s = (st[it.maker] ??= { n: 0, right: 0, wrong: 0, none: 0, seen: 0 });
  s.n++; s[out]++; s.seen += seen;
  if (process.env.SHOW || out !== "right") console.log(`${it.maker.padEnd(5)} ${out.padEnd(5)} ${it.file.padEnd(22)} ${it.text.padEnd(14)} "${r.text}"${r.date ? " -> " + r.date.iso : ""}${r.rejected ? " " + r.rejected.reason : ""}`);
}
for (const [k, s] of Object.entries(st))
  console.log(`== ${k} n=${s.n} right ${s.right} wrong ${s.wrong} none ${s.none} | characters seen ${s.seen}`);
