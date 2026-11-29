"""Date + time as one 12 / 14-digit run (YYYYMMDDhhmm[ss]), 5 notations incl. full-width and U+3000:
share of lines with every digit right.   KIGEN_EDGE=0 uv run python dt14_eval.py model_a.pt model_b.pt"""
import random, re, sys
import numpy as np, torch
sys.path.insert(0, ".")
import gen, train
FW = {chr(c): chr(c + 0xFEE0) for c in range(0x21, 0x7F)}
STY = ["half", "half spaced", "full", "full+U3000", "FW letters"]
def text_for(i):
    y, m, d = random.randint(2025, 2031), random.randint(1, 12), random.randint(1, 28)
    h, mi, se = random.randint(0, 23), random.choice([0, 0, 30, random.randint(0, 59)]), random.choice([0, 0, random.randint(0, 59)])
    return f"{y}{m:02d}{d:02d}{h:02d}{mi:02d}" + (f"{se:02d}" if i % 2 == 0 else "")
def notation(t, st):
    if st == "half spaced": t = t[:8] + " " + t[8:]
    if st == "FW letters": t = random.choice(["EXP ", "BB ", "消費期限 "]) + t
    lab = gen.norm_label(t); s = t
    if st in ("full", "full+U3000"):
        if st == "full+U3000": s = s[:8] + " " + s[8:]; lab = gen.norm_label(t[:8] + " " + t[8:])
        s = "".join(FW.get(c, c) for c in s).replace(" ", "　")
    if st == "FW letters": s = "".join(FW[c] if c.isascii() and c.isalpha() else c for c in s)
    return s, lab
gen.ML_P = 0.0
data, i = [], 0
while len(data) < 500:
    random.seed(9000 + i); np.random.seed(9000 + i)
    st = STY[i % 5]; vis, lab = notation(text_for(i // 5), st); img = gen.render(vis); i += 1
    if img is not None: data.append((gen.to_input(img), lab, st))
for ck in sys.argv[1:]:
    sd = torch.load(ck, map_location="cpu"); m = train.Net(n=sd["fc.weight"].shape[0]); m.load_state_dict(sd); m.eval()
    ok, per, bad = 0, {}, []
    for j in range(0, len(data), 64):
        ch = data[j:j + 64]
        with torch.no_grad(): pr = train.decode(m(train.collate([(x, t) for x, t, _ in ch])[0]))
        for p, (_, t, st) in zip(pr, ch):
            g = "".join(re.findall(r"\d", p)) == "".join(re.findall(r"\d", t)); ok += g
            s = per.setdefault(st, [0, 0]); s[0] += g; s[1] += 1
            if not g and len(bad) < 10: bad.append(f"   {st} want {t!r} got {p!r}")
    print(ck, f"digits all right {ok / len(data):.3f}", " ".join(f"{k} {v[0] / v[1]:.2f}" for k, v in per.items()))
    print("\n".join(bad))
