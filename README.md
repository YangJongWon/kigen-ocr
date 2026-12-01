<div align="center">

# kigen-ocr

**Reads the expiry date on a package. Nothing else, and nothing wrong.**

A tiny OCR for best-before / use-by dates (賞味期限 · 消費期限 · 소비기한) on product packaging.<br>
One ES module plus an 0.8 MB int8 model, no dependencies, in the browser or Node. Trained for dates only.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![No dependencies](https://img.shields.io/badge/dependencies-none-555)
![Model 0.8 MB](https://img.shields.io/badge/model-0.8%20MB%20int8-555)
![Browser · Node](https://img.shields.io/badge/runs%20in-browser%20%C2%B7%20Node-339933?logo=javascript&logoColor=white)

**English** · [한국어](README.ko.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md)

<br>

<table>
  <tr>
    <td align="center"><img src="docs/demo1.png" width="200" alt="賞味期限 2026年3月下旬 read as 2026-03, late March"><br><sub><b>Kanji</b>, 10-day parts</sub></td>
    <td align="center"><img src="docs/demo2.png" width="200" alt="Inkjet dot-matrix R8.11.15 read as 2026-11-15"><br><sub><b>Inkjet dots</b>, Reiwa era</sub></td>
    <td align="center"><img src="docs/demo3.png" width="200" alt="소비기한 2026년 3월 하순 read as 2026-03, late March"><br><sub><b>Korean</b> labels</sub></td>
  </tr>
</table>

</div>

## Why kigen-ocr

- **Made for one job.** General OCR engines are tens of megabytes and read everything on the label. kigen-ocr only knows the characters dates are written with, so it fits in under 1 MB and reads a date line in tens of milliseconds on a PC.
- **Strict by default.** A wrong expiry date entered silently is worse than none. When a read is cut off, unstable or ambiguous, it returns no date and says why, and the camera simply tries the next frame (see [Strict mode](#strict-mode)).
- **Knows how dates are really printed.** Inkjet dot-matrix, faint laser etching and embossing; `令和8年3月`, `R8.3.31`, `2026年3月下旬`, `二〇二六年…`, `소비기한 2026.03.31`, `2026년 3월 하순`, `31/03/2026`, `24 APR 2026`, `20261231235959`; full-width digits and spaces.
- **Runs where the camera is.** Plain JavaScript and a small WebAssembly SIMD kernel: no server, nothing uploaded.

## What it reads

- Printed, inkjet dot-matrix, faint laser-etched and embossed date lines
- Japanese formats: `2026年3月31日`, `令和8年3月`, `R8.3.31`, `令8.3.31`, `平31.4.30`, `2026年3月下旬`, `二〇二六年…`, times (`14時30分`, `午後2時`)
- Korean formats: `2026년 3월 31일`, `2026년 3월 하순` / `상순` / `중순`, `26년 2월말`, `2026.04 초`
- Numeric and English formats: `2026.03.31`, `31/03/2026`, `260331`, `24 APR 2026`, `AUG292026`
- Date and time as one digit run: `202612312359`, `20261231235959`, `20261231 2359`
- Full-width digits, letters and spaces (`２０２６　年．　１２　月`, `ＥＸＰ`)
- Cigarette pack bottoms: JT's `2026.12` is read as the expiry; manufacture codes (Philip Morris, BAT, American Spirit, KT&G) are read as text and never returned as a date
- Tilted text (any angle), upside down and sideways; a box with several lines (it takes the label, e.g. 賞味期限, from the neighbouring line)

## Quick start

```html
<script type="module">
import { loadModel, readRegion } from "./kigen-ocr.js";

const model = await loadModel("kigen.bin");

// img: ImageData of the area around the date line (e.g. from a canvas)
const r = readRegion(model, img);
if (r.date) {
  console.log(r.date.kind, r.date.iso);   // "賞味期限" "2026-03-31"
} else if (r.rejected) {
  console.log("not sure, ask for a retake:", r.rejected.reason);
}
</script>
```

Node:

```js
import { readFileSync } from "node:fs";
import { loadModel, readRegion, parseDate } from "./kigen-ocr.js";

const buf = readFileSync("kigen.bin");
const model = await loadModel(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
const r = readRegion(model, { data: rgbaBytes, width, height }); // ImageData-like
```

`web/index.html` is a small demo (camera with a guide frame, or pick an image and drag a box). Serve the `web` folder over HTTP(S); the camera needs HTTPS or `localhost`.

## API

### `loadModel(src) → Promise<model>`
`src` is a URL or an `ArrayBuffer` of `kigen.bin`.

### `readRegion(model, img, opts?) → result`
`img` is RGBA `ImageData` (or `{data, width, height}`) of the framed area. Frame **the date line as tightly as possible**: accuracy drops a lot when the box also holds other lines, label edges or packaging graphics.

| option | default | |
|---|---|---|
| `strict` | `true` | drop readings OCR noise produces easily (see below) |
| `minConf` | `0.8` | strict mode: reject results whose `dateConf` is below this |
| `recheck` | `true` | strict mode: read the chosen line a second time with slightly different framing, reject if the date differs (skipped when another candidate framing already gave the same date — `agree: false` turns that off) |
| `strips` | `true` | wide box with no solid date yet: also look for lines strip by strip (each ~2 box heights wide), so text beside the date at other heights no longer merges it into one tall line |
| `focus` | `true` | when the line also holds text beside the date (box framed loosely), re-read just the date characters, located from where the model emitted them; kept only if it confirms the wider read |
| `det` | — | date-line detector (`await loadModel("kigen-det.bin")`, 43 KB): read the box it points at first; a confident date there, confirmed by a tighter second read, skips the rule-based search. Faster on loosely framed boxes, slower on tight crops |
| `detConf` | `0.9` | with `det`: confidence the box's read needs to skip the rule-based search |
| `detWiden` | `false` | with `det`: when that read is not confident, read the band once more over all its ink before the rule-based search (settles a few more frames; more wrong dates on far / tilted frames in ExpDate) |

Result:

| field | |
|---|---|
| `date` | parsed date (see `parseDate`) or `null` |
| `rejected` | when strict mode dropped a reading: `{ date, reason }`, reason `"lowconf"`, `"unstable"`, `"dekad"` (10-day mark unclear), `"edge"` / `"partial"` / `"cut"` (the end may be cut off), `"production"` (a manufacturing date) |
| `text`, `conf` | raw recognized text and mean character confidence of the chosen line |
| `dateConf` | mean confidence of only the characters the date was read from (`"2令8.3.15-"` → `令8.3.15`), so junk beside the date does not lower it; `null` when no date was found. Use this, not `conf`, to judge a date |
| `probs` | per-character confidence, aligned with `[...text]` |
| `skew`, `turn` | degrees the text was straightened by, and the extra 90/180/270° turn if one was needed |
| `lines`, `band`, `cols` | detected text lines and the area that was read (in the straightened image) |
| `candidates` | every area that was read, with its text and confidence |
| `detFast` | with `det`: the detector's box alone settled the result |
| `detBox` | with `det`: `{ box, score }`, the detector's box (in the straightened image) and its score |
| `input` | the 32 px model input that was read (`{x, w}`), useful for debugging |

### Whole views without a guide frame: `kigen-scene.js`

For cameras with no frame to aim with (smart glasses, a photo of a whole pack):

```js
import { readScene, readCrops, guideAround } from "./kigen-scene.js";
const r = readScene(model, det, img);   // whole view: the detector finds the date lines
// or, when the platform finds text lines itself (Apple Vision on iOS):
const r2 = readCrops(model, det, [{ img: crop, box, text: visionText }, ...]);
```

- `readScene` scans the view with guide-shaped windows at several sizes, then reads the strongest boxes. This is slow on large views: each window costs ~7 ms, so a 0.3 MP view takes ~2 s on a PC. `opts.keep: 0.3` makes it 2–3x faster but misses faint dot or etched dates.
- `readCrops` / `readLines` read lines found elsewhere. `guideAround(box, w, h)` gives the crop readRegion expects. With `text` (another engine's reading of the line), `result.agree` tells that both engines read the same date.
- Several different dates in view (manufacturing beside expiry, a misread lot code): no date, `rejected.reason` `"several"`, all of them in `dates`. It never guesses the latest or the most confident one. Production-labelled and yearless dates are left out.

### `parseDate(text, opts?) → date | null`
Parses OCR text. `opts.today` (default: now) is used to judge plausibility and to infer the year of month-day dates; `opts.strict` as above.

```js
parseDate("賞味期限 R8.3下旬")
// { kind: "賞味期限", iso: "2026-03", precision: "dekad", part: "下",
//   latest: "2026-03-31", time: null, order: "era", alternatives: [] }
```

- `precision`: `"day"`, `"dekad"` (上旬/中旬/下旬, 初/中/末) or `"month"`
- `latest`: the last day the date can mean (conservative for expiry)
- `order`: how digits were read (`era`, `YMD`, `DMY`, `MDY`, `YM`, `MY`, `MD`)
- `alternatives`: other plausible readings of ambiguous digit orders

### Low-level
`recognize(model, x, w)`, `toGray(img)`, `toInput(gray, w, h, model)`, `estimateSkew(gray, w, h)`.


## Strict mode

A wrong expiry date entered silently is worse than no read, so `readRegion` drops:

- broken years (`22027/03/31`: a label edge read as "2")
- yearless numeric month-day (`2/8`), unless a time follows (`11.09 14:00`)
- two-part dates with a 2-digit year (`03/31`, `26.3`) unless marked (`26.4月初`)
- cut-off dates (`2022.01.`, `/12/2021`), dates whose era was likely lost (`7/2/10`), and dates whose last glyph may lie beyond the frame or behind its edge
- 10-day marks it cannot tell apart (初 / 末, 上 / 下, 초 / 말, 상 / 하): reading the wrong one moves the date by 20 days
- low-confidence and unstable reads (`minConf`, `recheck`)

Kanji month-day (`11月9日`) and anything with a 4-digit year or an era are kept. In camera mode a dropped frame is cheap: the next frame tries again.

## Accuracy (measured on a PC, strict mode)

| set | result |
|---|---|
| ExpDate product photos, cropped to the date, `readRegion` (664) | 92.3% exact date |
| ExpDate date-line crops, recognizer only (510) | 98.0% of digits right |
| ExpDate photos in a 7:1 camera guide, with the detector (300) | 96% right, 1.7% wrong date |
| the same, 3.5x farther away (300) | 89% right, 5.0% wrong date |
| the same, guide 2:1 and label tilted 30° (300) | 82% right, 2.3% wrong date |
| date + time as one digit run `20261231235959`, synthetic (600) | 83% all digits right |
| Korean 10-day parts `2026년 3월 하순`, synthetic (600) | 72% date and part right |

ExpDate is mostly numeric and English dates, so Japanese and Korean formats are covered by synthetic tests; real Japanese label photos have not been benchmarked yet.

Speed (PC, single thread, Node 24): ~32 ms for a tight crop, ~130 ms for a wide box with neighbouring lines (one 256 px line: ~14 ms). The convolutions run in a small WebAssembly SIMD kernel embedded in `kigen-ocr.js` (`web/gemm.wat`): each layer input is quantized once to 13-bit integers, unfolded (im2col) and multiplied by the int8 weights with `i32x4.dot_i16x8_s` (exact int32 sums). `loadModel(src, { int8: false })` uses a float32 SIMD kernel instead (~2x slower, same accuracy); without WebAssembly SIMD it falls back to plain JS (~9x slower). Not measured on phones.

## Limitations

- Works best when the user frames the date line. Whole views without a frame (`kigen-scene.js`) are slow: ~2 s for a 0.3 MP view on a PC.
- Model input is 32 px high: very small or blurry text loses digits.
- Japanese and Korean formats are measured on synthetic images only.

## Training (optional)

The model is trained mostly on **synthetic images** (`gen.py`): text rendered with fonts in random styles (print, inkjet dots, faint etching, embossing) on packaging-like backgrounds. With `KIGEN_REAL=1` it also mixes in date lines from the ExpDate training split (`real_lines.py`, not distributed); the accuracy above is measured on the other splits.

```
uv run python run_train.py --steps 40000          # from scratch
uv run python run_train.py --init model.pt --lr 5e-4 --steps 6000 --out model_ft.pt
uv run python run_train.py --init model.pt --teacher model.pt --lr 1e-4 --steps 5000 --out model_kd.pt   # keep the rest close to model.pt
uv run python export.py --ckpt model.pt           # -> web/kigen.bin, web/fixture.json
node web/test-parse.mjs && node web/test-model.mjs
```

The date-line detector (`kigen-det.bin`) is trained on synthetic frames (`detgen.py`) and fine-tuned with real photos from two MIT-licensed Roboflow sets (`realdet.py`: [expiry-date-detection](https://universe.roboflow.com/abhilashasacademicworkspace-8igt2/expiry-date-detection-ssxnm), [expiry-date-2](https://universe.roboflow.com/muhammedalibakaka/expiry-date-2); not distributed). Their boxes are drawn with a margin, so only each box's core is taught as the date. Dates of unknown kind are left out of the loss: these labels do not tell expiry from manufacturing dates. ExpDate copies inside the first set (`img_*`, `test_*`) are excluded.

```
uv run python run_det.py train --steps 30000 --out det.pt                       # synthetic
uv run python run_det.py train --init det.pt --real 0.4 --lr 1e-3 --steps 16000 --out det_real.pt
uv run python run_det.py export --ckpt det_real.pt                              # -> web/kigen-det.bin
```

After editing `web/gemm.wat`, rebuild the embedded kernel with `npm install && node tools/build-wasm.mjs` (needs the `wabt` dev dependency).

`gen.py` uses Windows fonts from `C:/Windows/Fonts` (MS Gothic/Mincho, Meiryo, Yu Gothic, BIZ UD, UD Digi Kyokasho, Noto Sans JP, and Latin fonts); adjust the paths on other systems. No font files are distributed.


## License

[MIT](LICENSE)
