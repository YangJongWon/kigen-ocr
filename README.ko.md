<div align="center">

# kigen-ocr

**포장지의 유통기한만 읽습니다. 틀리게 읽느니 읽지 않습니다.**

상품 포장의 소비기한·유통기한(賞味期限 · 消費期限 · 소비기한)을 읽는 작은 OCR입니다.<br>
ES 모듈 하나와 0.8 MB int8 모델, 의존성 없이 브라우저와 Node에서 동작합니다. 날짜만 학습했습니다.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![No dependencies](https://img.shields.io/badge/dependencies-none-555)
![Model 0.8 MB](https://img.shields.io/badge/model-0.8%20MB%20int8-555)
![Browser · Node](https://img.shields.io/badge/runs%20in-browser%20%C2%B7%20Node-339933?logo=javascript&logoColor=white)

[English](README.md) · **한국어** · [日本語](README.ja.md) · [简体中文](README.zh-CN.md)

<br>

<table>
  <tr>
    <td align="center"><img src="docs/demo1.png" width="200" alt="賞味期限 2026年3月下旬을 2026-03 하순으로 읽음"><br><sub><b>한자</b> 표기, 상·중·하순</sub></td>
    <td align="center"><img src="docs/demo2.png" width="200" alt="잉크젯 도트 R8.11.15를 2026-11-15로 읽음"><br><sub><b>잉크젯 도트</b>, 레이와 연호</sub></td>
    <td align="center"><img src="docs/demo3.png" width="200" alt="소비기한 2026년 3월 하순을 2026-03 하순으로 읽음"><br><sub><b>한국어</b> 표기</sub></td>
  </tr>
</table>

</div>

## 왜 kigen-ocr인가

- **한 가지 일만 합니다.** 범용 OCR 엔진은 수십 MB이고 라벨의 모든 글자를 읽습니다. kigen-ocr은 날짜에 쓰이는 글자만 알기 때문에 1 MB가 안 되고, PC에서 날짜 한 줄을 수십 ms에 읽습니다.
- **기본이 엄격 모드입니다.** 틀린 유통기한이 조용히 입력되는 것은 읽지 못한 것보다 나쁩니다. 잘렸거나, 불안정하거나, 애매하면 날짜를 돌려주지 않고 이유를 알려 줍니다. 카메라는 다음 프레임에서 다시 읽으면 됩니다([엄격 모드](#엄격-모드)).
- **실제 인쇄 방식을 압니다.** 잉크젯 도트, 흐린 레이저 각인, 양각·음각. `令和8年3月`, `R8.3.31`, `2026年3月下旬`, `二〇二六年…`, `소비기한 2026.03.31`, `2026년 3월 하순`, `31/03/2026`, `24 APR 2026`, `20261231235959`, 전각 숫자와 전각 공백까지.
- **카메라가 있는 곳에서 돕니다.** 순수 JavaScript와 작은 WebAssembly SIMD 커널. 서버도 없고 아무것도 업로드하지 않습니다.

## 읽는 것

- 인쇄, 잉크젯 도트, 흐린 레이저 각인, 양각·음각 날짜 줄
- 일본어 표기: `2026年3月31日`, `令和8年3月`, `R8.3.31`, `令8.3.31`, `平31.4.30`, `2026年3月下旬`, `二〇二六年…`, 시각(`14時30分`, `午後2時`)
- 한국어 표기: `2026년 3월 31일`, `2026년 3월 하순` / `상순` / `중순`, `26년 2월말`, `2026.04 초`
- 숫자·영어 표기: `2026.03.31`, `31/03/2026`, `260331`, `24 APR 2026`, `AUG292026`
- 날짜와 시각이 붙은 숫자열: `202612312359`, `20261231235959`, `20261231 2359`
- 전각 숫자·문자·공백 (`２０２６　年．　１２　月`, `ＥＸＰ`)
- 담배 갑 밑면: JT의 `2026.12`는 유통기한으로 읽고, 제조 코드(필립모리스, BAT, 아메리칸 스피릿, KT&G)는 글자로만 읽고 날짜로 내지 않음
- 기울어진 글자(어느 각도든), 거꾸로·옆으로 놓인 글자, 여러 줄이 든 상자(옆 줄에서 賞味期限 같은 구분을 가져옴)

## 빠른 시작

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


`web/index.html`은 작은 데모입니다(가이드 틀이 있는 카메라, 또는 이미지를 골라 상자를 드래그). `web` 폴더를 HTTP(S)로 서비스하세요. 카메라는 HTTPS나 `localhost`에서만 열립니다.

API 옵션·결과 필드, 프레임 없는 전체 화면(`kigen-scene.js`), 학습 방법은 [English README](README.md#api)에 있습니다.

## 엄격 모드

틀린 유통기한이 조용히 입력되는 것은 읽지 못한 것보다 나쁘므로, `readRegion`은 다음을 버립니다.

- 깨진 연도 (`22027/03/31`: 라벨 가장자리를 "2"로 읽음)
- 연도 없는 숫자 월·일 (`2/8`). 뒤에 시각이 있으면 유지 (`11.09 14:00`)
- 2자리 연도의 두 부분 날짜 (`03/31`, `26.3`). 표시가 있으면 유지 (`26.4月初`)
- 잘린 날짜 (`2022.01.`, `/12/2021`), 연호가 빠졌을 날짜 (`7/2/10`), 마지막 글자가 틀 밖이나 틀 가장자리에 걸렸을 수 있는 날짜
- 구분이 안 되는 순 표시 (初 / 末, 上 / 下, 초 / 말, 상 / 하): 잘못 읽으면 날짜가 20일 움직입니다
- 신뢰도가 낮거나 불안정한 판독 (`minConf`, `recheck`)

한자 월·일(`11月9日`)과 4자리 연도나 연호가 있는 날짜는 유지합니다. 카메라에서는 버린 프레임의 비용이 작습니다. 다음 프레임이 다시 읽습니다.

## 정확도 (PC, 엄격 모드)

| 세트 | 결과 |
|---|---|
| ExpDate 상품 사진, 날짜 부분만 자름, `readRegion` (664) | 날짜 정확 92.3% |
| ExpDate 날짜 줄, 인식기만 (510) | 숫자 98.0% |
| ExpDate 사진, 7:1 카메라 가이드, 검출기 사용 (300) | 정답 96%, 틀린 날짜 1.7% |
| 같은 조건, 3.5배 멀리서 (300) | 정답 89%, 틀린 날짜 5.0% |
| 같은 조건, 2:1 가이드에 라벨 30° 기울임 (300) | 정답 82%, 틀린 날짜 2.3% |
| 날짜+시각 숫자열 `20261231235959`, 합성 (600) | 숫자 전부 정답 83% |
| 한국어 순 표기 `2026년 3월 하순`, 합성 (600) | 날짜와 순 정답 72% |

ExpDate는 대부분 숫자·영어 표기라서 일본어·한국어 표기는 합성 이미지로만 측정했습니다. 실제 일본 라벨 사진 벤치마크는 아직 없습니다.

속도(PC, 단일 스레드, Node 24): 날짜에 딱 맞춘 상자 ~32 ms, 옆 줄이 함께 든 넓은 상자 ~130 ms. 폰에서는 측정하지 않았습니다.

## 한계

- 사용자가 날짜 줄을 틀에 맞출 때 가장 잘 읽습니다. 틀 없이 전체 화면을 읽는 `kigen-scene.js`는 느립니다(PC에서 0.3 MP 화면에 ~2초).
- 모델 입력 높이가 32 px이라 아주 작거나 흐린 글자는 숫자를 놓칩니다.
- 일본어·한국어 표기는 합성 이미지로만 측정했습니다.

## 라이선스

[MIT](LICENSE)
