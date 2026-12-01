<div align="center">

# kigen-ocr

**只读包装上的保质期。宁可不读，也不读错。**

读取商品包装上保质期（賞味期限 · 消費期限 · 소비기한）的小型 OCR。<br>
一个 ES 模块加一个 0.8 MB 的 int8 模型，无依赖，可在浏览器和 Node 中运行。只针对日期训练。

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![No dependencies](https://img.shields.io/badge/dependencies-none-555)
![Model 0.8 MB](https://img.shields.io/badge/model-0.8%20MB%20int8-555)
![Browser · Node](https://img.shields.io/badge/runs%20in-browser%20%C2%B7%20Node-339933?logo=javascript&logoColor=white)

[English](README.md) · [한국어](README.ko.md) · [日本語](README.ja.md) · **简体中文**

<br>

<table>
  <tr>
    <td align="center"><img src="docs/demo1.png" width="200" alt="把 賞味期限 2026年3月下旬 读为 2026-03 下旬"><br><sub><b>汉字</b>写法，上·中·下旬</sub></td>
    <td align="center"><img src="docs/demo2.png" width="200" alt="把喷码点阵 R8.11.15 读为 2026-11-15"><br><sub><b>喷码点阵</b>，令和年号</sub></td>
    <td align="center"><img src="docs/demo3.png" width="200" alt="把 소비기한 2026년 3월 하순 读为 2026-03 下旬"><br><sub><b>韩文</b>标签</sub></td>
  </tr>
</table>

</div>

## 为什么用 kigen-ocr

- **只做一件事。** 通用 OCR 引擎有几十 MB，会读出标签上的所有文字。kigen-ocr 只认识写日期用的字符，所以不到 1 MB，在 PC 上读一行日期只需几十毫秒。
- **默认严格模式。** 悄悄录入错误的保质期比读不出来更糟。日期被截断、不稳定或有歧义时，它不返回日期，而是说明原因；摄像头只需在下一帧重读（见[严格模式](#严格模式)）。
- **了解日期的实际印刷方式。** 喷码点阵、浅的激光刻印、凹凸压印；`令和8年3月`、`R8.3.31`、`2026年3月下旬`、`二〇二六年…`、`소비기한 2026.03.31`、`2026년 3월 하순`、`31/03/2026`、`24 APR 2026`、`20261231235959`，以及全角数字和全角空格。
- **在摄像头所在的地方运行。** 纯 JavaScript 加一个小型 WebAssembly SIMD 内核：无需服务器，不上传任何内容。

## 能读什么

- 印刷、喷码点阵、浅激光刻印、凹凸压印的日期行
- 日文写法：`2026年3月31日`、`令和8年3月`、`R8.3.31`、`令8.3.31`、`平31.4.30`、`2026年3月下旬`、`二〇二六年…`、时间（`14時30分`、`午後2時`）
- 韩文写法：`2026년 3월 31일`、`2026년 3월 하순` / `상순` / `중순`、`26년 2월말`、`2026.04 초`
- 数字和英文写法：`2026.03.31`、`31/03/2026`、`260331`、`24 APR 2026`、`AUG292026`
- 日期和时间连在一起的数字串：`202612312359`、`20261231235959`、`20261231 2359`
- 全角数字、字母和空格（`２０２６　年．　１２　月`、`ＥＸＰ`）
- 香烟盒底部：JT 的 `2026.12` 读作保质期；生产代码（菲利普莫里斯、BAT、美国精神、KT&G）只读出文字，不当作日期
- 倾斜的文字（任意角度）、倒置和侧放的文字；含多行的框（从相邻行取 賞味期限 等标签）

## 快速开始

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


`web/index.html` 是一个小演示（带取景框的摄像头，或选择图片后拖出一个框）。请通过 HTTP(S) 提供 `web` 文件夹；摄像头只能在 HTTPS 或 `localhost` 下使用。

API 选项与结果字段、无取景框的整幅画面（`kigen-scene.js`）以及训练方法见 [English README](README.md#api)。

## 严格模式

悄悄录入错误的保质期比读不出来更糟，所以 `readRegion` 会丢弃：

- 损坏的年份（`22027/03/31`：把标签边缘读成了“2”）
- 没有年份的数字月日（`2/8`），后面跟着时间时保留（`11.09 14:00`）
- 两位年份的两段式日期（`03/31`、`26.3`），带标记时保留（`26.4月初`）
- 被截断的日期（`2022.01.`、`/12/2021`）、可能丢了年号的日期（`7/2/10`），以及最后一个字可能在框外或压在框边上的日期
- 分辨不清的旬标记（初 / 末、上 / 下、초 / 말、상 / 하）：读错会让日期相差 20 天
- 置信度低或不稳定的读数（`minConf`、`recheck`）

汉字月日（`11月9日`）以及带四位年份或年号的日期会保留。在摄像头模式下，丢弃一帧的代价很小，下一帧会再读。

## 准确率（PC，严格模式）

| 数据集 | 结果 |
|---|---|
| ExpDate 商品照片，裁剪到日期，`readRegion`（664） | 日期完全正确 92.3% |
| ExpDate 日期行，仅识别器（510） | 数字 98.0% |
| ExpDate 照片，7:1 摄像头取景框，使用检测器（300） | 正确 96%，错误日期 1.7% |
| 同上，距离远 3.5 倍（300） | 正确 89%，错误日期 5.0% |
| 同上，2:1 取景框，标签倾斜 30°（300） | 正确 82%，错误日期 2.3% |
| 日期+时间数字串 `20261231235959`，合成（600） | 数字全部正确 83% |
| 韩文旬标记 `2026년 3월 하순`，合成（600） | 日期和旬都正确 72% |

ExpDate 大多是数字和英文日期，所以日文和韩文写法只用合成图像测过；还没有在真实的日本标签照片上做基准测试。

速度（PC，单线程，Node 24）：紧贴日期的框约 32 ms，含相邻行的宽框约 130 ms。未在手机上测量。

## 局限

- 用户把日期行对准取景框时效果最好。不用取景框读取整幅画面的 `kigen-scene.js` 较慢（PC 上 0.3 MP 画面约 2 秒）。
- 模型输入高 32 px，很小或模糊的文字会丢数字。
- 日文和韩文写法只用合成图像测过。

## 许可证

[MIT](LICENSE)
