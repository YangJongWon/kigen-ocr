"""Synthetic training data for Japanese expiry-date OCR (賞味期限 / 消費期限).

Generates one text line (date + optional prefix/suffix) rendered in a random
style: printed font, inkjet dot-matrix, faint laser/emboss, on packaging-like
backgrounds with curvature, glare, blur and JPEG damage.
"""
import math
import random
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# index 0 is the CTC blank
CHARS = (" 0123456789〇一二三四五六七八九十年月日上中下旬初末令和平成昭元"
         "賞味期限消費時分午前後ABCDEFGHIJKLMNOPQRSTUVWXYZ./-:()"
         # appended for Korean / Chinese labels (indices of the characters above stay the same)
         "유통기한소비품질지제조일자년월까생산"
         "保质質有效至生产產製造到存民國国"
         # lot-code symbols after the date ("2028年02月+AJ"); without them "+" was read as 中 / 初,
         # which parses as a dekad (中旬) and moves the expiry 9-19 days early
         "+*#"
         # Korean dekad marks: 상순 / 중순 / 하순 / 초순, 초 / 말 / 월말 / 말일
         "상하초중순말")
VOCAB = ["<b>"] + list(CHARS)
C2I = {c: i for i, c in enumerate(VOCAB)}
import os
IMG_H = int(os.environ.get("KIGEN_H", 32))  # model input height (32 = shipped model; 48 = experiment)
MAX_W = 512 * IMG_H // 32

FD = "C:/Windows/Fonts/"
JP_FONTS = [(FD + f, i) for f, i in [
    ("msgothic.ttc", 0), ("msgothic.ttc", 1), ("msmincho.ttc", 0),
    ("meiryo.ttc", 0), ("meiryob.ttc", 0), ("YuGothR.ttc", 0), ("YuGothM.ttc", 0),
    ("YuGothB.ttc", 0), ("YuGothL.ttc", 0), ("BIZ-UDGothicR.ttc", 0),
    ("BIZ-UDGothicB.ttc", 0), ("BIZ-UDMinchoM.ttc", 0), ("UDDigiKyokashoN-R.ttc", 0),
    ("UDDigiKyokashoN-B.ttc", 0), ("NotoSansJP-VF.ttf", 0)]]
LATIN_FONTS = [(FD + f, 0) for f in [
    "arial.ttf", "arialbd.ttf", "ARIALN.TTF", "bahnschrift.ttf", "consola.ttf",
    "consolab.ttf", "cour.ttf", "courbd.ttf", "impact.ttf", "lucon.ttf", "OCRAEXT.TTF",
    "segoeui.ttf", "segoeuib.ttf", "tahoma.ttf", "verdana.ttf", "calibri.ttf"]]
KR_FONTS = [(FD + f, i) for f, i in [
    ("malgun.ttf", 0), ("malgunbd.ttf", 0), ("gulim.ttc", 0), ("batang.ttc", 0),
    ("NotoSansKR-VF.ttf", 0), ("H2GTRM.TTF", 0)]]
SC_FONTS = [(FD + f, i) for f, i in [("msyh.ttc", 0), ("msyhbd.ttc", 0), ("simsun.ttc", 0)]]
# (mingliub.ttc is MingLiU-ExtB: Extension B only, common hanzi came out as boxes under labels
# like 有效日期; replaced by the other JhengHei weights)
TC_FONTS = [(FD + f, i) for f, i in [("msjh.ttc", 0), ("msjhbd.ttc", 0), ("msjhl.ttc", 0)]]
TH_FONTS = [(FD + f, 0) for f in ["leelawui.ttf", "tahoma.ttf"]]


def script_fonts(text):
    """CJK font list that has the glyphs of `text` (Japanese fonts lack Hangul and most hanzi)."""
    if any("฀" <= c <= "๿" for c in text):
        return TH_FONTS
    if any("가" <= c <= "힣" for c in text):
        return KR_FONTS
    if any(c in "质产国" for c in text):
        return SC_FONTS
    if any(c in "質產國效" for c in text):
        return TC_FONTS + SC_FONTS
    if any(c in "保有至到存民" for c in text):
        return SC_FONTS + TC_FONTS
    return JP_FONTS


CLUTTER = "原材料名小麦粉砂糖植物油脂食塩保存方法直射日光高温多湿を避けて内容量製造者株式会社東京都栄養成分表示"

_font_cache = {}


def font(spec, size):
    key = (spec, size)
    if key not in _font_cache:
        _font_cache[key] = ImageFont.truetype(spec[0], size, index=spec[1])
    return _font_cache[key]


# ---------------------------------------------------------------- text
KN = "〇一二三四五六七八九"


def kanji_num(n):  # 31 -> 三十一
    if n < 10:
        return KN[n]
    t, o = divmod(n, 10)
    return ("" if t == 1 else KN[t]) + "十" + (KN[o] if o else "")


def pad(n, p):
    return f"{n:02d}" if p else str(n)


def rand_code():
    n = random.randint(1, 5)
    al = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    return "".join(random.choice(al) for _ in range(n))


MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
LABEL_ONLY = ["賞味期限", "消費期限", "賞味期限:", "消費期限:", "期限", "賞味期限 ", "消費期限 "]


ML_P = 0.3  # share of non-Japanese lines (Korean, Chinese, Taiwan, South-East Asia)
# share of date+time lines printed as one 12 / 14-digit run (YYYYMMDDhhmm[ss]). KIGEN_DT14=1
# KIGEN_DT14=2: twice as many date+time lines, 70% of them as one digit run
_DT14 = os.environ.get("KIGEN_DT14", "0")
DT14_P = {"1": 0.5, "2": 0.7}.get(_DT14, 0.0)
DT_W = 18 if _DT14 == "2" else 9
# share of Korean lines given as a 10-day part (2026년 3월 하순). KIGEN_KODEKAD=1
KODEKAD_P = 0.5 if os.environ.get("KIGEN_KODEKAD", "0") == "1" else 0.0

# Dekad fine-tune (KIGEN_DEKAD=1): more 上旬/中旬/下旬/初/中/末 lines, digits leaning on the pairs
# the model mixes up (0<->2: 07/27, 2020/2022), lines turned 0-90 deg, shrunk to a 640 px frame
# and turned back like rotateGray does, and end glyphs clipped a little (the label stays).
_DEKAD_ON = os.environ.get("KIGEN_DEKAD", "0") == "1"
DEKAD_P = float(os.environ.get("KIGEN_DEKAD_P", 0.10)) if _DEKAD_ON else 0.0   # extra dekad lines (k == 4 is ~5% otherwise)
CONF_P = 0.15 if _DEKAD_ON else 0.0    # ordinary dates with 0 / 2 / 7 heavy fields
ROTRT_P = float(os.environ.get("KIGEN_ROTRT_P", 0.10)) if _DEKAD_ON else 0.0   # rotate, shrink, rotate back
CLIP_P = 0.06 if _DEKAD_ON else 0.0    # per side: up to 8% of the end glyph's width cut off


THAI_MFG, THAI_EXP, THAI_BB = "ผลิต", "หมดอายุ", "ควรบริโภคก่อน"

# Cigarette / heat-stick pack bottoms (KIGEN_TOBACCO=1). From public how-to-read articles (2026-12,
# not maker specs): JT prints the expiry itself as "2026.12"; Philip Morris a 10-character code
# (5th = year digit, 6-8 = day of year: manufacture); BAT 12 characters with year digit + month
# letter A-M without I; American Spirit 6 digits (day of year + year); KT&G 5 digits YMMDD
# (manufacture), export packs "1122 00515". Only JT's line is an expiry; the codes are read as
# plain text so the model gets their letters and digits right (the parser leaves them alone).
TOBACCO_P = 0.08 if os.environ.get("KIGEN_TOBACCO", "0") == "1" else 0.0
BAT_MONTH = "ABCDEFGHJKLM"
AL = "ABCDEFGHJKLMNPRSTUVWXYZ"  # codes: no I / O / Q (they read as 1 / 0 in many fonts)


def tobacco_text(kind=None):
    y, m = random.randint(2024, 2031), random.randint(1, 12)
    dig = lambda n: "".join(random.choice("0123456789") for _ in range(n))
    aln = lambda n: "".join(random.choice(AL + "0123456789") for _ in range(n))
    k = kind or random.choices(["jt", "pm", "bat", "as", "ktg"], [5, 2, 2, 1, 2])[0]
    if k == "jt":
        t = f"{y}.{m:02d}"
        r = random.random()
        if r < 0.2:
            t = random.choice(["賞味期限 ", "賞味期限", "賞味期限:"]) + t
        elif r < 0.35:
            t = t + " " + aln(random.randint(2, 6))           # line / machine code beside it
    elif k == "pm":
        t = random.choice(AL) + random.choice(AL) + dig(2) + str(y % 10) + f"{random.randint(1, 366):03d}" + dig(2)
    elif k == "bat":
        t = aln(random.randint(2, 4)) + str(y % 10) + random.choice(BAT_MONTH)
        t += aln(12 - len(t))
    elif k == "as":
        t = f"{random.randint(1, 366):03d}" + dig(1) + f"{y % 100:02d}"
    else:
        t = f"{y % 10}{m:02d}{random.randint(1, 28):02d}"
        r = random.random()
        if r < 0.3:
            t += " " + dig(4)                                   # machine number
        elif r < 0.45:
            t = f"{m:02d}{random.randint(1, 28):02d} {random.randint(0, 9)}{dig(4)}"  # export "1122 00515"
    if " " not in t and len(t) >= 10 and random.random() < 0.3:   # long codes often split in two groups
        c = random.randint(4, len(t) - 4)
        t = t[:c] + " " + t[c:]
    return visual_variant(t), norm_label(t)


def ml_text(lang=None):
    """Date lines as printed in Korea, China, Taiwan, Thailand, Vietnam, Indonesia/Malaysia.

    Returns (visual, label). Thai script is drawn but not in the vocabulary: it is left out of
    the label so the model learns to skip it and read the digits."""
    y, m, d = random.randint(2016, 2034), random.randint(1, 12), random.randint(1, 28)
    p, yy = random.random() < 0.8, f"{y % 100:02d}"
    lot = (" " + rand_code()) if random.random() < 0.2 else ""
    thai = ""
    # Taiwan and Thailand read worst in the per-country check: weighted up
    lang = lang or random.choices(["kr", "cn", "tw", "th", "vn", "id"], [4, 3, 2.5, 2.5, 1, 1])[0]
    kodekad = False
    if lang == "kr" and random.random() < KODEKAD_P:
        # 2026년 3월 하순 / 2026.03 상순 / 26년 3월말 / 2026.03 말: the same 10-day parts as 上旬 / 末
        kodekad = True
        part = random.choice(["상순", "중순", "하순", "초순", "초", "말", "월말", "말일"])
        if random.random() < 0.5:  # confusable pairs side by side in training (초 <-> 하 / 말, 상 <-> 하)
            part = random.choice({"상순": ["상순", "하순"], "하순": ["하순", "상순", "초순"], "초순": ["초순", "하순"],
                                  "중순": ["중순", "상순", "하순"], "초": ["초", "말"], "말": ["말", "초"],
                                  "월말": ["월말", "월초"], "말일": ["말일"]}[part])
        f = random.random()
        sp = random.choice(["", " "])
        s = (f"{y}년 {pad(m, p)}월{sp}{part}" if f < 0.45 else f"{y}.{m:02d}{sp}{part}" if f < 0.75
             else f"{yy}년 {m}월{sp}{part}" if f < 0.9 else f"{y}-{m:02d} {part}")
        if random.random() < 0.3:
            s += random.choice(["까지", " 까지"])
        pre = random.choices(["소비기한 ", "소비기한:", "유통기한 ", "품질유지기한 ", ""], [5, 2, 2, 1, 3])[0]
    elif lang == "kr":
        # 소비기한 is the norm since 2024 (유통기한 on older / imported stock): "소비기한 2026.03.31까지"
        f = random.random()
        s = (f"{y}.{m:02d}.{d:02d}" if f < 0.4 else f"{y}. {m}. {d}." if f < 0.5 else f"{y}.{m:02d}.{d:02d}." if f < 0.55
             else f"{yy}.{m:02d}.{d:02d}" if f < 0.7 else f"{y}년 {pad(m, p)}월 {pad(d, p)}일" if f < 0.85
             else f"{y}-{m:02d}-{d:02d}")
        if random.random() < 0.1 and "년" not in s:
            s += f" {random.randint(0, 23):02d}:{random.choice(['00', '00', '30'])}"  # ready meals
        if random.random() < 0.4:
            s += random.choice(["까지", " 까지"])
        pre = random.choices(["소비기한 ", "소비기한:", "소비기한 : ", "유통기한 ", "유통기한:", "품질유지기한 ",
                              "제조일자 ", "제조일자:", "제조일 ", ""], [5, 3, 2, 2, 2, 1, 2, 1, 1, 4])[0]
    elif lang == "cn":
        # GB 7718: 生产日期 + 保质期 (often a duration); a date is given as 保质期至 / 有效期至
        f = random.random()
        s = (f"{y}{m:02d}{d:02d}" if f < 0.35 else f"{y}年{m:02d}月{d:02d}日" if f < 0.6
             else f"{y}/{m:02d}/{d:02d}" if f < 0.75 else f"{y}-{m:02d}-{d:02d}" if f < 0.9 else f"{y}.{m:02d}.{d:02d}")
        pre = random.choices(["生产日期:", "生产日期", "生产日期 ", "保质期至:", "保质期至", "有效期至:",
                              "有效期至", "到期日:", ""], [4, 2, 1, 2, 2, 2, 1, 1, 3])[0]
    elif lang == "tw":
        # mostly 西元; some products use the ROC year (民國115 = 2026)
        r, f = y - 1911, random.random()
        s = (f"{y}.{m:02d}.{d:02d}" if f < 0.3 else f"{y}/{m:02d}/{d:02d}" if f < 0.55 else f"{y}年{m:02d}月{d:02d}日" if f < 0.65
             else f"{r}.{m:02d}.{d:02d}" if f < 0.85 else f"{r}/{m:02d}/{d:02d}" if f < 0.92 else f"民國{r}年{m:02d}月{d:02d}日")
        pre = random.choices(["有效日期:", "有效日期", "製造日期:", "製造日期", "有效期限:", ""], [4, 2, 3, 1, 1, 2])[0]
    elif lang == "th":
        # Thai labels: ผลิต (MFG) / หมดอายุ (EXP) / ควรบริโภคก่อน (BB), Buddhist-era years (2569, or 69)
        f = random.random()
        yv = str(y) if f < 0.45 else str(y + 543) if f < 0.75 else f"{(y + 543) % 100:02d}"
        sep = random.choice("/./-")
        s = f"{d:02d}{sep}{m:02d}{sep}{yv}"
        tl = random.choices([("EXP ", ""), ("MFG ", ""), ("", THAI_EXP), ("", THAI_MFG), ("", THAI_BB), ("BBE ", "")],
                            [3, 2, 2, 1, 1, 1])[0]
        pre, thai = tl
    elif lang == "vn":
        # NSX (ngày sản xuất) and HSD (hạn sử dụng), often both on one line
        a = f"{d:02d}/{m:02d}/{y}" if random.random() < 0.7 else f"{d:02d}.{m:02d}.{yy}"
        y2 = y + random.randint(0, 2)
        b = f"{d:02d}/{m:02d}/{y2}" if random.random() < 0.7 else f"{d:02d}.{m:02d}.{y2 % 100:02d}"
        f = random.random()
        s, pre = ((f"NSX: {a} HSD: {b}", "") if f < 0.35 else (b, random.choice(["HSD: ", "HSD ", "HSD:"])) if f < 0.7
                  else (a, random.choice(["NSX: ", "NSX ", "NSX:"])))
    else:
        # Indonesia / Malaysia: BAIK DIGUNAKAN SEBELUM, EXP / BB, day first
        sep = random.choice(["/", ".", " ", "-", ""])
        s = f"{d:02d}{sep}{m:02d}{sep}{y if random.random() < 0.6 else yy}"
        pre = random.choices(["EXP ", "EXP:", "BB ", "BAIK DIGUNAKAN SEBELUM ", "GUNA SEBELUM ", "MFG ", ""],
                             [3, 2, 2, 1, 1, 1, 1])[0]
    if random.random() < 0.08 and pre.strip(" :"):
        t = pre.strip(" :")  # the label line alone
        return visual_variant(t), norm_label(t)
    t = " ".join((pre + s + lot).split())
    if len(t) > 26:
        t = " ".join((s + lot).split()) if len(s + lot) <= 26 else s
    vis = visual_variant(t)
    if kodekad and random.random() < 0.35:  # full-width digits / letters with U+3000 spaces
        vis = "".join(FW.get(c, c) if c != " " else "　" for c in t)
    if thai:
        vis = thai + random.choice([" ", ": ", " "]) + vis
    return vis, norm_label(t)


def rand_text():
    if random.random() < TOBACCO_P:
        return tobacco_text()
    if random.random() < ML_P:
        return ml_text()
    # a label line on its own (the line above the date once a box is split into lines)
    if random.random() < 0.06:
        t = random.choice(LABEL_ONLY).strip()
        return visual_variant(t), norm_label(t)
    y = random.randint(2016, 2034)
    m = random.randint(1, 12)
    d = random.randint(1, 31)
    conf = random.random() < CONF_P + DEKAD_P
    if conf:  # 0 <-> 2 and 2 <-> 7 neighbours: 07/27, 02/20/22, 2020/2022/2027
        y = random.choice([2020, 2022, 2027, 2026, 2028, 2029, 2025, y])
        m = random.choice([7, 2, 10, 12, 1, 11, m])
        d = random.choice([7, 27, 2, 20, 22, 17, 12, 10, 30, 28, 29, 5, 15, 25, d])  # (5 <-> 0: "１５" read "１０")
        m = random.choice([m, m, 5])
    if random.random() < END1_P:  # …01 / …11 / …21 / …31, year-months ending in 1 / 11
        d = random.choice([1, 11, 21, 31])
        m = random.choice([1, 11, m])
    p = random.random() < 0.75
    sep = random.choices([".", "/", "-", " ", ""], [10, 4, 2, 2, 4])[0]
    if sep == "":
        p = True
    k = random.choices(range(11), [22, 22, 6, 9, 5, 9, 4, 3, 1.5, DT_W, 7])[0]
    if random.random() < DEKAD_P:
        k = 4
    ksep = random.random() < KSEP_P
    era_r = random.random() < ERA_R_P
    if era_r:
        k = 5
    yy = pad(y % 100, True)
    if k == 0:    # 2025.12.31
        s = f"{y}{sep}{pad(m, p)}{sep}{pad(d, p)}"
    elif k == 1:  # 25.12.31
        s = f"{yy}{sep}{pad(m, p)}{sep}{pad(d, p)}"
    elif k == 2:  # 2026.03 / 26.3
        s = f"{random.choice([str(y), yy])}{sep or '.'}{pad(m, p)}"
    elif ksep:    # 2026年/08月/11日, 2026年-08月-11日, R9年.3月.31日, 2026年/08月
        ks = random.choices(["/", "-", "."], [6, 3, 2])[0]
        ys = random.choice([str(y), str(y), yy, f"R{random.randint(1, 16)}", f"令和{pad(random.randint(1, 16), p)}"])
        s = f"{ys}年{ks}{pad(m, p)}月" + ("" if random.random() < 0.15 else f"{ks}{pad(d, p)}日")
    elif k == 3:  # 2025年12月31日 / 2028年02月 (beverages: year-month, often with a lot code after)
        s = f"{random.choice([str(y), yy])}年{pad(m, p)}月" + ("" if random.random() < 0.3 else f"{pad(d, p)}日")
    elif k == 4:  # 2026年3月 (上旬) / 2026.03末 / 26年3月初旬 / R8.3 下旬
        PART = ["上旬", "中旬", "下旬", "初旬", "初", "中", "末"]
        r4 = random.random()
        ys = str(y) if random.random() < 0.6 else yy
        if r4 < 0.45:
            s = f"{ys}年{pad(m, p)}月" + random.choice(["", ""] + PART + ["末日"[:1]])
        elif r4 < 0.7:
            s = f"{ys}{random.choice('./-')}{pad(m, p)}" + random.choice(["", " "]) + random.choice(PART + ["月末", "月初"])
        elif r4 < 0.85:
            s = f"R{random.randint(1, 16)}.{pad(m, p)}" + random.choice(["", " "]) + random.choice(PART + ["月末"])
        else:
            s = f"令和{random.randint(1, 16)}年{m}月" + random.choice(PART)
        if conf and random.random() < 0.5:  # 初 <-> 末, 上 <-> 下 side by side in training
            s = re.sub(r"(上旬|中旬|下旬|初旬|月末|月初|初|中|末)$", lambda q: random.choice(
                {"上旬": ["上旬", "下旬"], "下旬": ["下旬", "上旬"], "初旬": ["初旬", "下旬", "上旬"],
                 "初": ["初", "末"], "末": ["末", "初"], "月末": ["月末", "月初"], "月初": ["月初", "月末"],
                 "中旬": ["中旬", "上旬", "下旬"], "中": ["中", "末", "初"]}[q.group(1)]), s)
    elif k == 5:  # R7.12.31  H31.4.30  S / one-kanji 令7.12.31 平31.4.30 昭64.1.7
        e, base = random.choices([("R", 2018), ("H", 1988), ("S", 1925), ("令", 2018), ("平", 1988), ("昭", 1925)],
                                 [10, 2, 0.3, 5, 1.5, 0.3])[0] if not era_r else ("R", 2018)
        n = random.randint(1, 31 if e != "S" else 64)
        s = f"{e}{pad(n, random.random() < 0.3)}{sep if sep not in ('', ' ') else '.'}{pad(m, p)}"
        if random.random() < 0.85:
            s += f"{sep if sep not in ('', ' ') else '.'}{pad(d, p)}"
    elif k == 6:  # 令和7年12月31日
        e = random.choices(["令和", "平成", "昭和", "令", "平", "昭"], [10, 3, 0.5, 4, 1.2, 0.2])[0]
        n = random.randint(1, 31)
        ys = "元" if n == 1 and random.random() < 0.6 else pad(n, p)  # 令和8年 / 令和08年
        if random.random() < 0.3:  # 令和9.3.31 / 令和09.03.31
            sp = random.choice("../")
            s = f"{e}{pad(n, p)}{sp}{pad(m, p)}" + (f"{sp}{pad(d, p)}" if random.random() < 0.9 else "")
        else:
            s = f"{e}{ys}年{m}月" + (f"{d}日" if random.random() < 0.85 else "")
    elif k == 7:  # 31.12.2025 (imports)
        yv = str(y) if random.random() < 0.7 else yy
        a, b = (pad(d, p), pad(m, p)) if random.random() < 0.65 else (pad(m, p), pad(d, p))  # DMY / MDY
        s = f"{a}{sep}{b}{sep}{yv}" if sep else f"{pad(int(a), True)}{pad(int(b), True)}{yv}"
    elif k == 8:  # 二〇二五年十二月三十一日
        s = "".join(KN[int(c)] for c in str(y)) + "年" + kanji_num(m) + "月" + kanji_num(d) + "日"
        if random.random() < 0.3:
            s = "令和" + kanji_num(y - 2018) + "年" + kanji_num(m) + "月" + kanji_num(d) + "日"
    elif k == 10:  # imports with month names: 24.APR.2021 / AUG 13 2021 / 2022.JUN.14 / NOV.2021 / 04APR21
        mon = MONTHS[m - 1]
        yv = str(y) if random.random() < 0.7 else yy
        dd = pad(d, random.random() < 0.85)
        s1, s2 = (random.choices([".", " ", "/", "-", ""], [8, 7, 3, 2, 2])[0] for _ in range(2))
        if random.random() < 0.6:
            s2 = s1
        o = random.choices(["DMY", "MDY", "YMD", "MY"], [10, 9, 3, 2])[0]
        if o == "DMY":
            s = f"{dd}{s1}{mon}{s2}{yv}"
        elif o == "MDY":
            s = f"{mon}{s1}{pad(d, True) if not s2 else dd}{s2}{yv}"
        elif o == "YMD":
            s = f"{y}{s1}{mon}{s2}{dd}"
        else:
            s = f"{mon}{s1 or ' '}{y}"
    else:         # date + time (消費期限 of bento etc.)
        sp = sep if sep not in ("", " ") else "."
        dk = random.choices(range(7), [5, 4, 3, 5, 4, 1.5, 1.5])[0]
        if dk == 0:    # 25.11.09
            s = f"{yy}{sp}{pad(m, p)}{sp}{pad(d, p)}"
        elif dk == 1:  # 2025.11.09
            s = f"{y}{sp}{pad(m, p)}{sp}{pad(d, p)}"
        elif dk == 2:  # 2025年11月9日
            s = f"{random.choice([str(y), yy])}年{pad(m, p)}月{pad(d, p)}日"
        elif dk == 3:  # 11月9日 (no year)
            s = f"{pad(m, p)}月{pad(d, p)}日"
        elif dk == 4:  # 11.09 (no year)
            s = f"{pad(m, p)}{random.choice('./')}{pad(d, p)}"
        elif dk == 5:  # R7.11.9
            s = f"R{random.randint(1, 16)}.{pad(m, p)}.{pad(d, p)}"
        else:          # 251109 / 20251109
            s = f"{random.choice([str(y), yy])}{pad(m, True)}{pad(d, True)}"
        hh, mm = random.randint(0, 23), random.choice([0, 0, 0, 30, random.randint(0, 59)])
        h12 = random.randint(1, 12)
        tm = random.choice([
            f"{hh}時", f"{hh:02d}時", f"{hh}時{mm:02d}分", f"{hh}時{mm}分",
            f"午前{h12}時", f"午後{h12}時", f"午後{h12}時{mm}分", f"午前{h12}時{mm:02d}分",
            f"{hh:02d}:{mm:02d}", f"{hh}:{mm:02d}", f"{hh:02d}:{mm:02d}"])
        s += ("" if s.endswith("日") and random.random() < 0.5 else " ") + tm
        if random.random() < DT14_P:  # date and time as one digit run: 20261231235959 / 202612312359 / 20261231 2359
            se = random.choice([0, 0, random.randint(0, 59)])
            s = f"{y}{m:02d}{min(d, 28):02d}" + random.choice(["", "", " "]) + f"{hh:02d}{mm:02d}" + (f"{se:02d}" if random.random() < 0.6 else "")

    r = random.random()
    if r < 0.22:
        pre = random.choice(["賞味期限", "消費期限", "賞味期限:", "消費期限:", "賞味期限 ", "消費期限 "])
    elif r < 0.32:
        pre = random.choice(["EXP", "EXP.", "EXP ", "BB ", "BEST BEFORE ", "USE BY ", "期限"])
    else:
        pre = ""
    suf = ""
    # year-month lines on bottle necks / caps usually carry a lot code right after 月 ("2028年02月+AJ")
    if random.random() < (0.5 if s.endswith("月") else 0.25):
        suf = random.choice([" ", " ", " ", "/", " /", "+", "+", " +", "*", "#"]) + rand_code()
    t = " ".join((pre + s + suf).split())
    if len(t) > 24:
        t = s
    label = norm_label(t)
    return visual_variant(t), label


FW = {chr(c): chr(c + 0xFEE0) for c in range(0x21, 0x7F)}
FW[" "] = "　"
SEPS = "./-:年月"


def norm_label(t):
    """Training target: half-width, no spaces around separators."""
    import re
    t = " ".join(t.split())
    t = re.sub(r"\s*([./\-:年月])\s*", lambda m: m.group(1), t)
    t = re.sub(r"\s+(?=[上中下初末])", "", t)
    return re.sub(r"(?<![A-Z])([RHS]) (?=\d)", lambda m: m.group(1), t).strip()


def visual_variant(t):
    """What is actually printed: optional spaces after separators, full-width glyphs."""
    import re as _re  # (this function also imports re further down, which makes "re" local)
    if random.random() < UNITSP_P and _re.search(r"\d[年月日]", t):
        # "２０２６　年．　１２　月．　３１日" / "2026 年. 12 月. 31 日": a space before the unit and
        # after the separator that follows it (none between the unit and the separator)
        t = _re.sub(r"(令和|平成|昭和)(?=\d)", lambda q: q.group(1) + (" " if random.random() < 0.6 else ""), t)  # 令和　０８　年
        t = _re.sub(r"(\d)([年月日])", lambda q: q.group(1) + (" " if random.random() < 0.8 else "") + q.group(2), t)
        t = _re.sub(r"([年月])([./\-]?)(?=\d)", lambda q: q.group(1) + q.group(2) + (" " if random.random() < 0.8 else ""), t)
        r = random.random()
        if r < 0.6:                                        # full-width with U+3000
            return "".join(FW.get(c, c) if c != " " else "\u3000" for c in t)
        if r < 0.8:                                        # full-width digits / letters, half spaces
            return "".join(FW[c] if c.isascii() and c.isalnum() else c for c in t)
        return t
    if random.random() < SPACED_P and _re.search(r"\d[./\-]\d|[年月][./\-]", t):
        # "２０２６　／　０８　／　１１" / "２０２６年　／　０８月　／　１１日" / "2026 / 08 / 11"
        t = _re.sub(r"\s*([./\-])\s*", lambda q: " " + q.group(1) + " ", t).strip()
        r = random.random()
        if r < 0.6:
            return "".join(FW.get(c, c) for c in t)       # full-width, U+3000 around the separators
        if r < 0.8:                                        # full-width digits only
            return "".join(FW[c] if c.isascii() and c.isalnum() else c for c in t)
        return t
    if random.random() < 0.25:  # "R8. 11. 16" / "2026 / 8 / 13" / "2026年 8月 13日"
        both = random.random() < 0.3
        out = ""
        for c in t:
            if c in SEPS:
                out += (" " if both else "") + c + " "
            else:
                out += c
        t = out
    if random.random() < 0.15:  # "R 8.11.16"
        import re
        t = re.sub(r"(?<![A-Z])([RHS])(?=\d)", lambda m: m.group(1) + " ", t, count=1)
    r = random.random()
    if r < 0.2:    # all full-width
        t = "".join(FW.get(c, c) for c in t)
    elif r < 0.3:  # mixed (e.g. full-width digits, half-width dots)
        p = random.random()
        t = "".join(FW[c] if c in FW and random.random() < p else c for c in t)
    return t

# ---------------------------------------------------------------- render
def line_mask(text, h=64):
    """White-on-black mask of the text line at height ~h."""
    size = int(h * random.uniform(0.7, 0.85))
    jp = random.choice(script_fonts(text))
    lat = random.choice(LATIN_FONTS) if random.random() < 0.55 else jp
    track = random.uniform(-0.05, 0.25) * size
    squash = random.uniform(0.75, 1.25)  # horizontal scale
    pieces, x = [], 0
    for ch in text:
        f = font(lat if ch.isascii() else jp, size)
        if ch == " ":
            x += size * random.uniform(0.3, 0.8)
            continue
        bb = f.getbbox(ch)
        w = max(1, bb[2] - bb[0])
        pieces.append((x, ch, f, bb))
        x += w + track + size * 0.06
    W = int(x + size)
    img = Image.new("L", (max(W, 8), h * 2), 0)
    dr = ImageDraw.Draw(img)
    base = int(h * 0.3)
    for px, ch, f, bb in pieces:
        dr.text((px - bb[0] + size * 0.3, base), ch, fill=255, font=f)
    m = np.array(img)
    if squash != 1:
        m = cv2.resize(m, (max(8, int(m.shape[1] * squash)), m.shape[0]))
    # stroke weight
    r = random.random()
    if r < 0.2:
        m = cv2.dilate(m, np.ones((2, 2), np.uint8))
    elif r < 0.3:
        m = cv2.erode(m, np.ones((2, 2), np.uint8))
    return m


# 5x7 dot-matrix font of inkjet date coders (CIJ printers on bottles, cans, cups)
DOT5X7 = {k: v.split() for k, v in {
    "0": "01110 10001 10011 10101 11001 10001 01110", "1": "00100 01100 00100 00100 00100 00100 01110",
    "2": "01110 10001 00001 00010 00100 01000 11111", "3": "11111 00010 00100 00010 00001 10001 01110",
    "4": "00010 00110 01010 10010 11111 00010 00010", "5": "11111 10000 11110 00001 00001 10001 01110",
    "6": "00110 01000 10000 11110 10001 10001 01110", "7": "11111 00001 00010 00100 01000 01000 01000",
    "8": "01110 10001 10001 01110 10001 10001 01110", "9": "01110 10001 10001 01111 00001 00010 01100",
    "A": "01110 10001 10001 11111 10001 10001 10001", "B": "11110 10001 10001 11110 10001 10001 11110",
    "C": "01110 10001 10000 10000 10000 10001 01110", "D": "11100 10010 10001 10001 10001 10010 11100",
    "E": "11111 10000 10000 11110 10000 10000 11111", "F": "11111 10000 10000 11110 10000 10000 10000",
    "G": "01110 10001 10000 10111 10001 10001 01111", "H": "10001 10001 10001 11111 10001 10001 10001",
    "I": "01110 00100 00100 00100 00100 00100 01110", "J": "00111 00010 00010 00010 00010 10010 01100",
    "K": "10001 10010 10100 11000 10100 10010 10001", "L": "10000 10000 10000 10000 10000 10000 11111",
    "M": "10001 11011 10101 10101 10001 10001 10001", "N": "10001 10001 11001 10101 10011 10001 10001",
    "O": "01110 10001 10001 10001 10001 10001 01110", "P": "11110 10001 10001 11110 10000 10000 10000",
    "Q": "01110 10001 10001 10001 10101 10010 01101", "R": "11110 10001 10001 11110 10100 10010 10001",
    "S": "01111 10000 10000 01110 00001 00001 11110", "T": "11111 00100 00100 00100 00100 00100 00100",
    "U": "10001 10001 10001 10001 10001 10001 01110", "V": "10001 10001 10001 10001 10001 01010 00100",
    "W": "10001 10001 10001 10101 10101 10101 01010", "X": "10001 10001 01010 00100 01010 10001 10001",
    "Y": "10001 10001 10001 01010 00100 00100 00100", "Z": "11111 00001 00010 00100 01000 10000 11111",
    ".": "00 00 00 00 00 11 11", ":": "00 11 11 00 11 11 00", "-": "0000 0000 0000 1111 0000 0000 0000",
    "/": "00001 00001 00010 00100 01000 10000 10000", "(": "001 010 100 100 100 010 001",
    ")": "100 010 001 001 001 010 100",
    "+": "00000 00100 00100 11111 00100 00100 00000", "*": "00000 10101 01110 11111 01110 10101 00000",
    "#": "01010 01010 11111 01010 11111 01010 01010",
}.items()}
# variants seen on real coders: zero without the slash dot, 1 without foot, open-top 4
DOT5X7_ALT = {"0": ["01110 10001 10001 10001 10001 10001 01110"], "1": ["00100 01100 00100 00100 00100 00100 00100"],
              "4": ["10010 10010 10010 11111 00010 00010 00010"], "7": ["11111 00001 00001 00010 00100 00100 00100"],
              "9": ["01110 10001 10001 01111 00001 00001 01110"], "6": ["01110 10000 10000 11110 10001 10001 01110"]}


def dot_ok(text):
    import unicodedata
    return all(c == " " or c in DOT5X7 for c in unicodedata.normalize("NFKC", text))


def dot_matrix(text, h=64):
    """Mask of a line printed by a 5x7 (or 5x5-ish squashed) inkjet coder."""
    import unicodedata
    text = unicodedata.normalize("NFKC", text)
    p = h * random.uniform(0.11, 0.13)          # vertical dot pitch: 7 rows ≈ 0.8 h
    px = p * random.uniform(0.75, 1.35)         # horizontal pitch (print speed)
    gap = random.choice([1, 1, 1, 2])           # empty columns between characters
    bold = random.random() < 0.2                 # each column fired twice (double-strike)
    rad = p * random.uniform(0.3, 0.55)
    jit = p * random.uniform(0, 0.12)
    slant = random.uniform(-0.15, 0.15) if random.random() < 0.3 else 0.0  # nozzle head tilt
    alts = random.random() < 0.5
    dots, col = [], 0
    for ch in text:
        if ch == " ":
            col += random.randint(2, 5)
            continue
        rows = DOT5X7[ch]
        if alts and ch in DOT5X7_ALT:
            rows = DOT5X7_ALT[ch][0].split()
        for r, row in enumerate(rows):
            for c, bit in enumerate(row):
                if bit == "1":
                    dots.append((col + c, r))
                    if bold:
                        dots.append((col + c + 0.5, r))
        col += len(rows[0]) + gap
    W = int((col + 4) * px + 2 * h)
    out = np.zeros((h * 2, W), np.uint8)
    y0 = h * 0.5
    for (c, r) in dots:
        if random.random() < 0.02:  # missing nozzle
            continue
        cx = h * 0.5 + c * px + r * p * slant + random.gauss(0, jit)
        cy = y0 + r * p + random.gauss(0, jit)
        rr = rad * random.uniform(0.85, 1.15)
        cv2.circle(out, (int(cx * 4), int(cy * 4)), max(1, int(rr * 4)), 255, -1, lineType=cv2.LINE_AA, shift=2)
    return out



def dotify(m, text):
    """Inkjet dot-matrix look: sample mask on a coarse grid, draw a dot per cell."""
    ys, xs = np.nonzero(m > 128)
    if len(ys) == 0:
        return m
    th = ys.max() - ys.min() + 1
    has_kanji = any(not c.isascii() for c in text)
    grid = random.randint(13, 18) if has_kanji else random.randint(9, 16)  # dots per line height
    if grid < 12:
        m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    cell = th / grid
    small = cv2.resize(m, (max(1, int(m.shape[1] / cell)), max(1, int(m.shape[0] / cell))),
                       interpolation=cv2.INTER_AREA)
    on = np.argwhere(small > random.uniform(70, 140))
    out = np.zeros_like(m)
    rad = cell * random.uniform(0.32, 0.6)
    jit = cell * random.uniform(0, 0.15)
    for (yy, xx) in on:
        if random.random() < 0.02:  # missing nozzle
            continue
        cx = (xx + 0.5) * cell + random.gauss(0, jit)
        cy = (yy + 0.5) * cell + random.gauss(0, jit)
        cv2.circle(out, (int(cx * 4), int(cy * 4)), max(1, int(rad * 4)), 255, -1,
                   lineType=cv2.LINE_AA, shift=2)
    return out


def background(h, w):
    c1 = np.array([random.randint(0, 255) for _ in range(3)], np.float32)
    if random.random() < 0.45:  # white / cream / silver packaging
        c1 = np.full(3, random.uniform(170, 255), np.float32) + np.random.uniform(-20, 10, 3)
    c2 = c1 + np.random.uniform(-60, 60, 3)
    t = np.linspace(0, 1, w if random.random() < 0.5 else h, dtype=np.float32)
    g = t[None, :, None] if len(t) == w else t[:, None, None]
    bg = c1 * (1 - g) + c2 * g
    bg = np.broadcast_to(bg, (h, w, 3)).copy()
    if random.random() < 0.4:  # printed graphics: random shapes
        for _ in range(random.randint(1, 4)):
            col = [random.randint(0, 255) for _ in range(3)]
            if random.random() < 0.5:
                cv2.rectangle(bg, (random.randint(-w, w), random.randint(-h, h)),
                              (random.randint(0, 2 * w), random.randint(0, 2 * h)), col, -1)
            else:
                cv2.circle(bg, (random.randint(0, w), random.randint(0, h)),
                           random.randint(h // 2, 3 * h), col, -1)
    if random.random() < 0.3:  # metallic / film texture
        n = cv2.GaussianBlur(np.random.randn(h, w).astype(np.float32), (0, 0), random.uniform(0.5, 3))
        bg += n[:, :, None] * random.uniform(5, 25)
    return np.clip(bg, 0, 255)


def clutter(canvas, mask_h, ink):
    """Partially visible unrelated text above/below the line."""
    h, w = canvas.shape[:2]
    for top in (True, False):
        if random.random() < 0.35:
            f = font(random.choice(JP_FONTS), max(6, int(mask_h * random.uniform(0.4, 0.8))))
            s = "".join(random.choice(CLUTTER) for _ in range(random.randint(4, 20)))
            img = Image.fromarray(canvas.astype(np.uint8))
            dr = ImageDraw.Draw(img)
            y = random.randint(-mask_h // 2, 0) if top else h - random.randint(2, max(3, mask_h // 2))
            dr.text((random.randint(-50, w // 2), y), s, fill=tuple(int(v) for v in ink), font=f)
            canvas[:] = np.array(img, np.float32)


NEIGHBOR_P = 0.2  # per side
NEIGHBOR = ["賞味期限", "消費期限", "賞味期限:", "消費期限:", "製造所固有記号", "保存方法", "LOT"]


def neighbor(canvas, th, mt, mb, ink):
    """Edge of a same-size adjacent line (e.g. 賞味期限 right above the date) cut by the crop.
    Only its outer 10-40% may show, and never inside the margin next to the target line."""
    h, w = canvas.shape[:2]
    for top in (True, False):
        room = mt if top else mb
        if random.random() > NEIGHBOR_P or room < 3:
            continue
        s = random.choice(NEIGHBOR + ["".join(random.choice("0123456789./") for _ in range(random.randint(6, 10)))])
        f = font(random.choice(JP_FONTS), max(8, int(th * random.uniform(0.95, 1.25))))
        bb = f.getbbox(s)
        gh = bb[3] - bb[1]
        vis = int(min(room - 1, gh * random.uniform(0.1, 0.4)))
        if vis < 2:
            continue
        y = vis - bb[3] if top else h - vis - bb[1]
        img = Image.fromarray(canvas.astype(np.uint8))
        ImageDraw.Draw(img).text((random.randint(-w // 4, w // 3), y), s, fill=tuple(int(v) for v in ink), font=f)
        canvas[:] = np.array(img, np.float32)


def render(text, style=None, curve=None, edge=None):
    """edge: {"side": "L"|"R", "cut": bool} -> a frame boundary at that end (see frame_edge);
    edge["done"] is set when it was drawn (with cut: the end glyph is then partly gone)."""
    style = style or random.choices(["print", "dot", "faint", "emboss"], [4, 5, 1.5, EMBOSS_W])[0]
    if style == "dot5x7" or (style == "dot" and random.random() < 0.55 and dot_ok(text)):
        style = "dot"
        m = dot_matrix(text)
    else:
        if style == "dot5x7":
            style = "dot"
        m = line_mask(text)
        if style == "emboss" and random.random() < 0.3:  # pin-dot embossing
            m = dotify(m, text)
        if style == "dot":
            m = dotify(m, text)
    ys, xs = np.nonzero(m > 40)
    if len(ys) == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    th = y1 - y0
    # margins (tight crops and loose crops)
    mt, mb = int(th * random.uniform(0.05, 0.6)), int(th * random.uniform(0.05, 0.6))
    ml, mr = int(th * random.uniform(0.05, 1.5)), int(th * random.uniform(0.05, 1.5))
    # tight crops: a whole end glyph touching the crop edge is still read (with the cut samples
    # of frame_edge alone the model dropped it: "2022.08.31" -> "2022.08.3", a valid wrong date)
    if random.random() < TOUCH_P:
        ml = int(th * random.uniform(0, 0.03))
    if random.random() < TOUCH_P:
        mr = int(th * random.uniform(0, 0.03))
    m = np.pad(m, ((mt + 2, mb + 2), (ml + 2, mr + 2)))[y0:y1 + mt + mb + 4, x0:x1 + ml + mr + 4]
    if random.random() < CLIP_P:  # crop edge a little into the first glyph
        m = m[:, ml + 2 + max(1, int(th * random.uniform(0.01, 0.08))):]
    if random.random() < CLIP_P:
        m = m[:, :m.shape[1] - (mr + 2 + max(1, int(th * random.uniform(0.01, 0.08))))]
    h, w = m.shape
    a = (m.astype(np.float32) / 255.0)[:, :, None]

    bg = background(h, w)
    lum = bg.mean()
    if style != "emboss" and random.random() < UNDER_P:
        under_text(bg, th, mt + 2, h, w)
    if style == "emboss":  # pressed into the box / can lid, no ink: light on one slope, shadow on the other
        img = emboss(bg, a[:, :, 0], th)
    elif style == "faint":  # laser etch: low contrast, edge highlight
        delta = random.choice([-1, 1]) * random.uniform(25, 70)
        ink = np.clip(bg.mean((0, 1)) + delta, 0, 255)
        sh = np.roll(a, (1, 1), (0, 1))
        img = bg * (1 - a) + ink * a
        img = img + (sh - a) * random.uniform(-40, 40)
    else:
        if lum > 110 or random.random() < 0.15:
            ink = np.array([random.uniform(0, 70)] * 3) + np.random.uniform(0, 40, 3) * (random.random() < 0.3)
        else:
            ink = np.array([random.uniform(200, 255)] * 3)
        clutter(bg, th, ink)
        neighbor(bg, th, mt + 2, mb + 2, ink)
        img = bg * (1 - a * random.uniform(0.75, 1.0)) + ink * a * random.uniform(0.75, 1.0)
    img = np.clip(img, 0, 255)
    on = a[:, :, 0] > 0.5
    if on.sum() < 10:
        return None
    # legibility: ink must differ from its own surrounding background
    bgl = cv2.blur(bg.mean(2), (9, 9))
    diff = np.abs(img.mean(2) - bgl)[on]
    if style not in ("faint", "emboss") and np.mean(diff < 45) > 0.08:
        return None
    if random.random() < LINES_P:
        cross_lines(img, th)
    if edge is not None and not (edge["cut"] and style == "dot"):
        out = frame_edge(img, a[:, :, 0], th, edge["side"], edge["cut"], edge.get("partial", False),
                         edge.get("phi", (15, 60)))
        if out is not None:
            img, edge["done"] = out, True
    img = img.astype(np.uint8)
    img = geometric(img, curve)
    if random.random() < ROTRT_P:
        img = rot_roundtrip(img, th)
    img = photometric(img)
    return img


def rot_roundtrip(img, th, ang=None, small=None):
    """The label turned 0-90 deg in a 640 px frame, then straightened (rotateGray): two bilinear
    resamplings at the size the date really has in the frame (text 11-24 px), with a small angle
    error left over."""
    small = small or random.uniform(11, 24)
    s = min(1.0, small / th)
    h, w = img.shape[:2]
    img = cv2.resize(img, (max(4, int(w * s)), max(4, int(h * s))), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    ang = random.uniform(0, 90) if ang is None else ang
    D = int(math.ceil(math.hypot(w, h))) + 4
    c = (D / 2, D / 2)
    canvas = cv2.copyMakeBorder(img, (D - h) // 2, D - h - (D - h) // 2, (D - w) // 2, D - w - (D - w) // 2,
                                cv2.BORDER_REPLICATE)
    M1 = cv2.getRotationMatrix2D(c, ang, 1.0)
    r = cv2.warpAffine(canvas, M1, (D, D), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    M2 = cv2.getRotationMatrix2D(c, -ang + random.uniform(-1.5, 1.5), 1.0)
    r = cv2.warpAffine(r, M2, (D, D), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    y0, x0 = (D - h) // 2, (D - w) // 2
    return r[y0:y0 + h, x0:x0 + w]


# Embossed / debossed dates (pressed into a carton or can lid, no ink) look thick: what shows is
# a lit slope next to a shaded one, a pair as wide as the bevel, often with the stroke centre at
# background level. Rendered from a height map (the glyph mask blurred by the bevel) lit from a
# random direction; raised or sunk, on paperboard grain or brushed metal.
EMBOSS_W = 1.0   # style weight (print 4, dot 5, faint 1.5)
# unlabelled dents / scratches on embossed lines (read as "." / "1" otherwise). KIGEN_SCRATCH=1
SCRATCH_P = float(os.environ.get("KIGEN_SCRATCH_P", 0.5)) if os.environ.get("KIGEN_SCRATCH", "0") == "1" else 0.0


def dents(a, th):
    """Unlabelled dents and scratches on an embossed surface (handling marks), as extra height map.
    Round dents stay out of the bottom 30% of the text rows, where a real "." sits: a dent the size and
    place of a period cannot be told from one, and learning to skip those would drop real separators."""
    h, w = a.shape
    m = np.zeros((h, w), np.float32)
    rows, cols = np.where(a.max(1) > 0)[0], np.where(a.max(0) > 0)[0]
    if not len(rows) or not len(cols):
        return m
    t0, t1, c0, c1 = rows[0], rows[-1], cols[0], cols[-1]
    th_px = max(4, t1 - t0)
    for _ in range(random.randint(1, 4)):
        x = random.uniform(c0 - 0.3 * th_px, c1 + 0.3 * th_px)
        if random.random() < 0.55:  # round-ish dent, irregular
            y = random.uniform(t0, t0 + 0.7 * th_px)
            rx, ry = th_px * random.uniform(0.03, 0.10), th_px * random.uniform(0.03, 0.10)
            cv2.ellipse(m, (int(x), int(y)), (max(1, int(rx)), max(1, int(ry))), random.uniform(0, 180), 0, 360, random.uniform(0.4, 1.0), -1)
        else:  # scratch: a thin line, any angle, anywhere on the text rows
            y = random.uniform(t0 - 0.2 * th_px, t1 + 0.2 * th_px)
            L, ang = th_px * random.uniform(0.2, 1.5), random.uniform(0, math.pi)
            p0 = (int(x - L / 2 * math.cos(ang)), int(y - L / 2 * math.sin(ang)))
            p1 = (int(x + L / 2 * math.cos(ang)), int(y + L / 2 * math.sin(ang)))
            cv2.line(m, p0, p1, random.uniform(0.3, 0.9), max(1, int(th_px * random.uniform(0.015, 0.05))))
    return m


def emboss(bg, a, th):
    h, w = a.shape
    bevel = th * random.uniform(0.03, 0.12)
    src = a.astype(np.float32)
    if random.random() < SCRATCH_P:
        src = np.maximum(src, dents(a, th) * (src.max() or 1))
    hm = cv2.GaussianBlur(src, (0, 0), bevel) * random.choice([1, -1])
    gx, gy = cv2.Sobel(hm, cv2.CV_32F, 1, 0), cv2.Sobel(hm, cv2.CV_32F, 0, 1)
    t = random.uniform(0, 2 * math.pi)
    shade = gx * math.cos(t) + gy * math.sin(t)
    shade = shade / (np.abs(shade).max() + 1e-6) * random.uniform(30, 110)
    if random.random() < 0.5:  # light falls off: shadows deeper than highlights, or the reverse
        shade = np.where(shade > 0, shade * random.uniform(0.3, 1), shade)
    base = bg.copy()
    if random.random() < 0.5:  # plain packaging: carton white, kraft, silver
        base[:] = np.clip(np.array([random.uniform(150, 245)] * 3) + np.random.uniform(-25, 15, 3), 0, 255)
    r = random.random()
    if r < 0.35:  # paperboard grain
        n = cv2.GaussianBlur(np.random.randn(h, w).astype(np.float32), (0, 0), random.uniform(0.6, 1.5))
        base += n[:, :, None] * random.uniform(4, 14)
    elif r < 0.6:  # brushed metal: streaks along the line
        n = cv2.GaussianBlur(np.random.randn(h, w).astype(np.float32), (0, 0), sigmaX=random.uniform(4, 12), sigmaY=0.6)
        base += n[:, :, None] * random.uniform(10, 30)
    img = base + shade[:, :, None]
    if random.random() < 0.2:  # a little ink or dirt caught in the dents
        img = img * (1 - a[:, :, None] * random.uniform(0.05, 0.3))
    return np.clip(img, 0, 255)


# Another string printed under the date (inkjet date over the package design): different colour /
# size, partly or wholly across the date's rows. The label stays the date only. Same colour, size and
# font would be unreadable for anyone; those are not made.
UNDER_P = 0.10


def under_text(bg, th, top, h, w):
    lum = bg.mean()
    for _ in range(random.randint(1, 2)):
        size = max(8, int(th * random.uniform(0.5, 1.6)))
        s = "".join(random.choice(CLUTTER + "0123456789ABCDEFGHJKLMNPRSTUVWXYZ%g") for _ in range(random.randint(3, 16)))
        spec = random.choice(JP_FONTS)
        f = font(spec, size)
        # a design colour clearly apart from both the background and (usually) the date ink
        if random.random() < 0.5:
            col = np.random.uniform(0, 255, 3)
        else:
            v = lum + random.choice([-1, 1]) * random.uniform(40, 90)
            col = np.full(3, np.clip(v, 0, 255))
        img = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8))
        y = top + int(th * random.uniform(-0.6, 0.6)) - int(size * 0.2)
        ImageDraw.Draw(img).text((random.randint(-w // 3, w // 2), y), s, fill=tuple(int(c) for c in col), font=f)
        bg[:] = np.array(img, np.float32)


# Lines across the glyphs (crosshatch film, white print lines, a stripe of the design, a bar):
# drawn over the date.
LINES_P = 0.08


def cross_lines(img, th):
    h, w = img.shape[:2]
    col = random.choice([np.full(3, random.uniform(200, 255)), np.full(3, random.uniform(0, 60)), np.random.uniform(0, 255, 3)])
    alpha = random.uniform(0.4, 1)
    over = img.copy()
    kind = random.random()
    if kind < 0.3:  # crosshatch
        step = max(4, int(th * random.uniform(0.3, 0.8)))
        for sgn in (1, -1):
            for x in range(-h, w + h, step):
                cv2.line(over, (x, 0), (x + sgn * h, h), col.tolist(), 1)
    elif kind < 0.8:  # a few straight lines / stripes
        for _ in range(random.randint(1, 4)):
            t = max(1, int(th * random.uniform(0.04, 0.25)))
            if random.random() < 0.3:  # near vertical bar
                x = random.randint(0, w - 1)
                cv2.line(over, (x, 0), (x + random.randint(-h // 3, h // 3), h), col.tolist(), t)
            else:
                y0, y1 = random.randint(-h // 2, h + h // 2), random.randint(-h // 2, h + h // 2)
                cv2.line(over, (0, y0), (w, y1), col.tolist(), t)
    else:  # scribble / scratch
        pts = np.array([[random.randint(0, w), random.randint(0, h)] for _ in range(random.randint(3, 7))], np.int32)
        cv2.polylines(over, [pts], False, col.tolist(), max(1, int(th * 0.06)))
    img[:] = img * (1 - alpha) + over * alpha


# Frame boundaries. readRegion straightens a tilted guide crop with rotateGray, which fills what
# lies outside the crop with its border pixels stretched outwards: a slanted edge (the tilt, here
# 15-60° from vertical) with streaks beyond it. The edge can also run through the first / last
# glyph of the date. Without such samples the model read the streaks as digits and filled a cut
# glyph with an invented one ("2027年" cut to "027年" came out as "7年..." / "2027年").
_EDGE_ON = os.environ.get("KIGEN_EDGE", "0") == "1"  # off: the shipped model was trained without them (see edge_eval.py)
CUT_P = 0.10 if _EDGE_ON else 0.0  # the end glyph mostly cut off (5-45% of its ink left); the label drops it
EDGE_P = 0.08 if _EDGE_ON else 0.0  # the edge in the margin or grazing the end glyph (>= 90% left); the label stays
TOUCH_P = 0.15 if _EDGE_ON else 0.0  # per side: a whole end glyph touching the crop edge (no margin); the label stays

# Tilted labels (KIGEN_TILTEND=1): on a label turned 30-60° the date line's end crosses the guide's
# top / bottom edge, straightened with streaks beyond it; the shipped model then dropped or changed
# the last "1" at full confidence ("R9.3.31" -> "R9.3.3", "2026.11" -> "2026.1", "…/01" -> "…/07").
# A slanted edge at the end in the margin, grazing, or through the end glyph with 60-90% of it left;
# the label always keeps the glyph (no "drop it" samples). Dates ending in 1 more often.
_TILTEND_ON = os.environ.get("KIGEN_TILTEND", "0") == "1"
# 年 / 月 followed by a separator ("２０２６年　／　０８月　／　１１日", "2026年-08月-11日") and
# separators with spaces on both sides ("２０２６　／　０８　／　１１"): the shipped model read "月－"
# as the lot-code "+" and dropped endings. KIGEN_KSEP=1
_KSEP_ON = os.environ.get("KIGEN_KSEP", "0") == "1"
KSEP_P = 0.12 if _KSEP_ON else 0.0      # 年/月/日 lines with a separator after 年 and 月
SPACED_P = 0.10 if _KSEP_ON else 0.0    # separators spaced on both sides (U+3000 when full-width)
UNITSP_P = 0.08 if _KSEP_ON else 0.0    # a space before 年/月/日 and after "年." ("２０２６　年．　１２　月．　３１日")
TILTEND_P = 0.25 if _TILTEND_ON else 0.0
END1_P = 0.30 if _TILTEND_ON else 0.0
ERA_R_P = 0.08 if _TILTEND_ON else 0.0   # extra R-era dates (R vs 2: 令和 abbreviation read as a digit)


def glyph_runs(a, th):
    """Column runs of ink (a: HxW mask 0..1), gaps under 0.06 x th bridged."""
    col = a.max(0) > 0.5
    runs, x = [], 0
    w = len(col)
    while x < w:
        if not col[x]:
            x += 1
            continue
        x1 = x
        while x1 + 1 < w and col[x1 + 1]:
            x1 += 1
        if runs and x - runs[-1][1] < 0.06 * th:
            runs[-1][1] = x1 + 1
        else:
            runs.append([x, x1 + 1])
        x = x1 + 1
    return runs


def frame_edge(img, a, th, side, cut, partial=False, phi_range=(15, 60)):
    """Slanted frame edge at the left (side "L") or right end, with rotateGray's streaks beyond it.
    cut: through the end glyph, leaving 5-45% of its ink and every other glyph whole; else in the
    margin or grazing the end glyph (>= 90% of it left). Between the two (45-90%) is not taught:
    neither "drop it" nor "read it" is safe there. Returns the new image or None (no room / glyphs touch)."""
    if side == "R":
        out = frame_edge(img[:, ::-1], a[:, ::-1], th, "L", cut, partial, phi_range)
        return None if out is None else np.ascontiguousarray(out[:, ::-1])
    h, w = a.shape
    runs = glyph_runs(a, th)
    if len(runs) < 2:
        return None
    (g0, g1), nxt = runs[0], runs[1][0]
    if (cut or partial) and not (0.08 * th <= g1 - g0 <= 1.3 * th):
        return None  # touching glyphs: not one character
    ys = np.nonzero(a.max(1) > 0.5)[0]
    ym = (ys.min() + ys.max()) / 2
    Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
    ink0, rest = a[:, g0:g1].sum(), a[:, g1:].sum()
    for _ in range(12):
        phi = math.radians(random.uniform(*phi_range)) * random.choice([-1, 1])
        graze = not cut and not partial and (g0 < 0.15 * th or random.random() < 0.5)
        if partial:
            xm = g0 + random.uniform(0.05, 0.5) * (g1 - g0)
        elif cut:
            xm = g0 + random.uniform(0.45, 0.95) * (g1 - g0)
        elif graze:
            xm = g0 + random.uniform(0, 0.2) * (g1 - g0)
        else:
            xm = random.uniform(0.1, 0.9) * g0
        outside = X < xm + (Y - ym) * math.tan(phi)
        kept = a[:, g0:g1][~outside[:, g0:g1]].sum() / max(ink0, 1e-6)
        if a[:, g1:][outside[:, g1:]].sum() > 0.01 * rest or outside.mean() > 0.6 or not outside.any():
            continue
        if (partial and 0.6 <= kept <= 0.9) or (cut and not partial and 0.05 <= kept <= 0.45)                 or (graze and kept >= 0.9) or (not cut and not partial and not graze and kept > 0.99):
            break
    else:
        return None
    # beyond the edge: the pixel where the edge's normal through it meets the edge
    n = np.float32([-math.cos(phi), math.sin(phi)])
    d = (X - xm) * n[0] + (Y - ym) * n[1]
    mx, my = X - d * n[0], Y - d * n[1]
    src = img.astype(np.float32)
    far = cv2.remap(src, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.where(outside[:, :, None], far, src)


def geometric(img, curve=None):
    h, w = img.shape[:2]
    curved = random.random() < 0.4 if curve is None else curve
    if curved and random.random() < 0.6:
        # cylinder seen from the front: glyphs narrow towards the edges (bottle / can shoulder)
        th = math.radians(random.uniform(20, 70))
        sx = np.linspace(-1, 1, w, dtype=np.float32)
        u = np.arcsin(np.clip(sx * math.sin(th), -1, 1)) / th
        off = random.uniform(-0.25, 0.25)  # the line need not sit centred on the axis
        u = np.clip(u + off * (1 - np.abs(u)), -1, 1)
        mx = np.tile(((u + 1) / 2 * (w - 1)).astype(np.float32), (h, 1))
        my = np.tile(np.arange(h, dtype=np.float32)[:, None], (1, w))
        img = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if curved:  # curved surface (bottle / cup)
        amp = random.uniform(0, 0.2) * h
        ph = random.uniform(0, math.pi)
        fx = np.arange(w, dtype=np.float32)
        mx = np.tile(fx, (h, 1))
        my = np.arange(h, dtype=np.float32)[:, None] + amp * np.sin(fx / w * math.pi + ph)[None, :]
        img = cv2.remap(img, mx, my.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    d = 0.06
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + np.float32([[random.uniform(-d, d) * h * 3, random.uniform(-d, d) * h] for _ in range(4)])
    ang = random.uniform(-4, 4) * math.pi / 180
    c = np.float32([w / 2, h / 2])
    rot = np.float32([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    dst = (dst - c) @ rot.T + c
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def photometric(img):
    h, w = img.shape[:2]
    f = img.astype(np.float32)
    if random.random() < 0.35:  # glare from shop lights on film
        cx, cy = random.uniform(0, w), random.uniform(-h, 2 * h)
        yy, xx = np.mgrid[0:h, 0:w]
        rr = ((xx - cx) / (h * random.uniform(0.5, 3))) ** 2 + ((yy - cy) / (h * random.uniform(0.3, 1.5))) ** 2
        f += (np.exp(-rr) * random.uniform(40, 110))[:, :, None]
    if random.random() < 0.3:  # shadow / uneven light
        g = np.linspace(random.uniform(0.5, 1), random.uniform(0.5, 1.1), w, dtype=np.float32)
        f *= g[None, :, None]
    f = np.clip(f, 0, 255).astype(np.uint8)
    # downscale to near target then degrade (simulates low-res camera crop)
    scale = random.uniform(0.6, 1.6) * IMG_H / h
    sw, sh = max(4, int(w * scale)), max(4, int(h * scale))
    f = cv2.resize(f, (sw, sh), interpolation=cv2.INTER_AREA)
    r = random.random()
    if r < 0.3:
        k = random.choice([3, 5])
        f = cv2.GaussianBlur(f, (k, k), random.uniform(0.3, 1.3))
    elif r < 0.45:
        k = random.randint(3, 7)
        ker = np.zeros((k, k), np.float32)
        ker[k // 2, :] = 1 / k
        M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), random.uniform(0, 180), 1)
        ker = cv2.warpAffine(ker, M, (k, k))
        f = cv2.filter2D(f, -1, ker / max(ker.sum(), 1e-6))
    if random.random() < 0.5:
        f = np.clip(f + np.random.randn(*f.shape) * random.uniform(2, 14), 0, 255).astype(np.uint8)
    if random.random() < 0.6:
        q = random.randint(15, 90)
        f = cv2.imdecode(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
    return f


def to_input(img_bgr_or_rgb):
    """Any color image -> float32 (32, W) in [0,1]. Must match the JS preprocessing."""
    g = cv2.cvtColor(img_bgr_or_rgb, cv2.COLOR_RGB2GRAY) if img_bgr_or_rgb.ndim == 3 else img_bgr_or_rgb
    h, w = g.shape
    nw = min(MAX_W, max(8, int(round(w * IMG_H / h))))
    g = cv2.resize(g, (nw, IMG_H), interpolation=cv2.INTER_AREA).astype(np.float32)
    lo, hi = np.percentile(g, 2), np.percentile(g, 98)  # per-line contrast stretch
    g = np.clip((g - lo) / max(hi - lo, 1), 0, 1)
    return g


def make_batch(args):
    """Pool worker: (seed, n) -> list of (x, text). Imports no torch."""
    seed, n = args
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    return [sample() for _ in range(n)]


def edge_plan(vis, t):
    """Pick a frame edge for this line (or None): a cut needs a digit / Latin letter at that end,
    the same glyph on screen and in the label."""
    import unicodedata
    if random.random() < TILTEND_P:  # tilted label: an end crosses the guide's top / bottom edge
        # labels tilted 15-60° (the edge then runs 30-75° from vertical); the start too: streaks on
        # the era letter turned "R8.1.31" into "28.1.31"
        side = "R" if random.random() < 0.6 else "L"
        k = random.random()
        return {"side": side, "cut": False, "partial": k < 0.35, "phi": (30, 75)}
    r = random.random()
    if r >= CUT_P + EDGE_P:
        return None
    side = random.choice("LR")
    if r >= CUT_P:
        return {"side": side, "cut": False}
    v = unicodedata.normalize("NFKC", vis).strip()
    end = (lambda z: z[0]) if side == "L" else (lambda z: z[-1])
    if not v or not t or not re.match(r"[0-9A-Z]", end(t)) or end(v) != end(t):
        return None
    return {"side": side, "cut": True}


_REAL = None
_REAL_ON = os.environ.get("KIGEN_REAL", "0") == "1"
# share of training lines taken from real photos (real_lines.py: Products-Real train split only).
# Synthetic-only fine-tunes raised wrong reads on camera frames; real lines anchor the model.
REAL_P = float(os.environ.get("KIGEN_REAL_P", 0.3)) if _REAL_ON else 0.0


def real_sample():
    """A real date line, framed / shrunk / blurred / tilted a little at random -> (x, text)."""
    global _REAL
    if _REAL is None:
        import pickle
        _REAL = pickle.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets/real_lines_train.pkl"), "rb"))
    r = random.choice(_REAL)
    g, (x0, y0, x1, y1) = r["g"].astype(np.float32), r["box"]
    h = y1 - y0
    if random.random() < 0.5:  # slight tilt left over after straightening
        a = random.uniform(-4, 4)
        M = cv2.getRotationMatrix2D(((x0 + x1) / 2, (y0 + y1) / 2), a, 1.0)
        g = cv2.warpAffine(g, M, (g.shape[1], g.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    H, W = g.shape
    t0, t1 = random.uniform(0.0, 0.4) * h, random.uniform(0.0, 0.4) * h
    # (narrow sides: wider ones bring in unlabelled glyphs beside the date, "2021.07.13.A", which
    # would teach the model to drop glyphs it sees)
    l0, l1 = random.uniform(0.05, 0.35) * h, random.uniform(0.05, 0.35) * h
    c = g[max(0, int(y0 - t0)):min(H, int(y1 + t1 + 1)), max(0, int(x0 - l0)):min(W, int(x1 + l1 + 1))]
    if c.shape[0] < 4 or c.shape[1] < 8:
        return None
    th = random.uniform(9, 40)  # text height in the camera frame
    if th < h:
        k = th / h
        c = cv2.resize(c, (max(8, int(c.shape[1] * k)), max(4, int(c.shape[0] * k))), interpolation=cv2.INTER_AREA)
    if random.random() < 0.3:
        c = cv2.GaussianBlur(c, (0, 0), random.uniform(0.3, 1.0))
    if random.random() < 0.3:
        c = np.clip(c + np.random.randn(*c.shape) * random.uniform(2, 6), 0, 255)
    c = c.astype(np.uint8)
    if random.random() < 0.3:
        c = cv2.imdecode(cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, random.randint(40, 85)])[1], cv2.IMREAD_GRAYSCALE)
    return to_input(c), r["text"]


def sample():
    if REAL_P and random.random() < REAL_P:
        while True:
            s = real_sample()
            if s is not None:
                return s
    while True:
        vis, t = rand_text()
        edge = edge_plan(vis, t)
        img = render(vis, edge=edge)
        if edge and edge.get("done") and edge["cut"]:
            t = " ".join((t[1:] if edge["side"] == "L" else t[:-1]).split())
        if img is not None and t:
            return to_input(img), t


if __name__ == "__main__":
    import os
    os.makedirs("samples", exist_ok=True)
    random.seed(1)
    rows = []
    for i in range(40):
        x, t = sample()
        rows.append((x, t))
        print(i, t)
    W = max(r[0].shape[1] for r in rows)
    sheet = np.ones((len(rows) * (IMG_H + 4), W), np.float32)
    for i, (x, _) in enumerate(rows):
        sheet[i * (IMG_H + 4):i * (IMG_H + 4) + IMG_H, :x.shape[1]] = x
    cv2.imwrite("samples/sheet.png", (sheet * 255).astype(np.uint8))
