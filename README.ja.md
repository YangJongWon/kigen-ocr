<div align="center">

# kigen-ocr

**パッケージの期限表示だけを読む。間違えるくらいなら読まない。**

商品パッケージの賞味期限・消費期限（소비기한 も）を読む小さな OCR です。<br>
ES モジュール 1 つと 0.8 MB の int8 モデルだけ。依存ライブラリなしでブラウザでも Node でも動きます。日付だけを学習しています。

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![No dependencies](https://img.shields.io/badge/dependencies-none-555)
![Model 0.8 MB](https://img.shields.io/badge/model-0.8%20MB%20int8-555)
![Browser · Node](https://img.shields.io/badge/runs%20in-browser%20%C2%B7%20Node-339933?logo=javascript&logoColor=white)

[English](README.md) · [한국어](README.ko.md) · **日本語** · [简体中文](README.zh-CN.md)

<br>

<table>
  <tr>
    <td align="center"><img src="docs/demo1.png" width="200" alt="賞味期限 2026年3月下旬 を 2026-03 下旬と読む"><br><sub><b>漢字</b>表記、上・中・下旬</sub></td>
    <td align="center"><img src="docs/demo2.png" width="200" alt="インクジェットのドット R8.11.15 を 2026-11-15 と読む"><br><sub><b>インクジェット</b>、令和</sub></td>
    <td align="center"><img src="docs/demo3.png" width="200" alt="소비기한 2026년 3월 하순 を 2026-03 下旬と読む"><br><sub><b>韓国語</b>表記</sub></td>
  </tr>
</table>

</div>

## なぜ kigen-ocr か

- **仕事は 1 つだけ。** 汎用 OCR エンジンは数十 MB あり、ラベルの文字をすべて読みます。kigen-ocr は日付に使われる文字しか知らないので 1 MB 未満に収まり、PC なら日付 1 行を数十 ms で読みます。
- **標準で厳格モード。** 間違った期限が黙って入るのは、読めないより悪いことです。切れている、不安定、あいまいなときは日付を返さず理由を返します。カメラなら次のフレームで読み直すだけです（[厳格モード](#厳格モード)）。
- **実際の印字を知っている。** インクジェットのドット、薄いレーザー刻印、エンボス。`令和8年3月`、`R8.3.31`、`2026年3月下旬`、`二〇二六年…`、`소비기한 2026.03.31`、`2026년 3월 하순`、`31/03/2026`、`24 APR 2026`、`20261231235959`、全角数字や全角スペースも。
- **カメラのある場所で動く。** 素の JavaScript と小さな WebAssembly SIMD カーネル。サーバー不要で、何もアップロードしません。

## 読めるもの

- 印刷、インクジェットのドット、薄いレーザー刻印、エンボスの日付行
- 日本の表記: `2026年3月31日`、`令和8年3月`、`R8.3.31`、`令8.3.31`、`平31.4.30`、`2026年3月下旬`、`二〇二六年…`、時刻（`14時30分`、`午後2時`）
- 韓国の表記: `2026년 3월 31일`、`2026년 3월 하순` / `상순` / `중순`、`26년 2월말`、`2026.04 초`
- 数字・英語の表記: `2026.03.31`、`31/03/2026`、`260331`、`24 APR 2026`、`AUG292026`
- 日付と時刻が続いた数字列: `202612312359`、`20261231235959`、`20261231 2359`
- 全角の数字・文字・スペース（`２０２６　年．　１２　月`、`ＥＸＰ`）
- たばこの箱の底: JT の `2026.12` は賞味期限として読み、製造コード（フィリップ モリス、BAT、アメリカン・スピリット、KT&G）は文字として読むだけで日付にはしない
- 傾いた文字（どの角度でも）、逆さ・横向き、複数行の入った枠（賞味期限などの区分は隣の行から取ります）

## クイックスタート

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


`web/index.html` は小さなデモです（ガイド枠つきのカメラ、または画像を選んで枠をドラッグ）。`web` フォルダを HTTP(S) で配信してください。カメラは HTTPS か `localhost` でのみ使えます。

API のオプションと結果、枠なしの全体画面（`kigen-scene.js`）、学習方法は [English README](README.md#api) にあります。

## 厳格モード

間違った期限が黙って入るのは読めないより悪いので、`readRegion` は次を捨てます。

- 壊れた年（`22027/03/31`: ラベルの端を「2」と読んだ）
- 年のない数字の月日（`2/8`）。後ろに時刻があれば残す（`11.09 14:00`）
- 2 桁年の 2 部構成（`03/31`、`26.3`）。印があれば残す（`26.4月初`）
- 切れた日付（`2022.01.`、`/12/2021`）、元号が落ちたらしい日付（`7/2/10`）、最後の文字が枠の外や枠の端にかかっているかもしれない日付
- 見分けられない旬の印（初 / 末、上 / 下、초 / 말、상 / 하）: 読み違えると日付が 20 日ずれます
- 信頼度が低い・不安定な読み（`minConf`、`recheck`）

漢字の月日（`11月9日`）と、4 桁の年や元号のある日付は残します。カメラでは捨てたフレームのコストは小さく、次のフレームがまた読みます。

## 精度（PC、厳格モード）

| セット | 結果 |
|---|---|
| ExpDate 商品写真、日付部分を切り出し、`readRegion`（664） | 日付一致 92.3% |
| ExpDate 日付行、認識器のみ（510） | 数字 98.0% |
| ExpDate 写真、7:1 カメラガイド、検出器あり（300） | 正解 96%、誤った日付 1.7% |
| 同条件、3.5 倍遠く（300） | 正解 89%、誤った日付 5.0% |
| 同条件、2:1 ガイドでラベルを 30° 傾け（300） | 正解 82%、誤った日付 2.3% |
| 日付＋時刻の数字列 `20261231235959`、合成（600） | 数字すべて正解 83% |
| 韓国語の旬 `2026년 3월 하순`、合成（600） | 日付と旬が正解 72% |

ExpDate はほぼ数字・英語表記なので、日本語・韓国語の表記は合成画像でのみ測っています。実際の日本のラベル写真ではまだ測っていません。

速度（PC、シングルスレッド、Node 24）: 日付ぴったりの枠で約 32 ms、隣の行を含む広い枠で約 130 ms。スマホでは未計測です。

## 制限

- 利用者が日付行を枠に合わせたときに最もよく読めます。枠なしで全体を読む `kigen-scene.js` は遅く、PC で 0.3 MP の画面に約 2 秒かかります。
- モデル入力の高さが 32 px なので、とても小さい文字やぼけた文字は数字を落とします。
- 日本語・韓国語の表記は合成画像でのみ測っています。

## ライセンス

[MIT](LICENSE)
