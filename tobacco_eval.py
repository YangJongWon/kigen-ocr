"""Cigarette / heat-stick pack-bottom prints (gen.tobacco_text), same lines and seeds for every
checkpoint: exact text per maker format (JT "2026.12" expiry, Philip Morris 10-character, BAT
12-character, American Spirit 6-digit, KT&G 5-digit codes). Half-width, spaced, full-width,
full-width + U+3000, full-width letters; inkjet dots / print / faint laser.

  KIGEN_EDGE=0 uv run python tobacco_eval.py model_dt2.pt model_tb.pt [--n 750]
"""
import argparse
import random
import re

import numpy as np
import torch

import gen
import train

FW = {chr(c): chr(c + 0xFEE0) for c in range(0x21, 0x7F)}
STY = ["half", "half spaced", "full", "full+U3000", "FW letters"]
KINDS = ["jt", "pm", "bat", "as", "ktg"]


def notation(lab, st):
    s = lab
    if st == "half spaced":
        s = re.sub(r"\.(?=\d)", ". ", s)
    if st in ("full", "full+U3000"):
        s = "".join(FW.get(c, c) for c in s)
        s = s.replace(" ", "　" if st == "full+U3000" else " ")
        if st == "full+U3000":
            s = s.replace("．", "．　")
    if st == "FW letters":
        s = "".join(FW[c] if c.isascii() and c.isalpha() else c for c in s)
    return s


def lines(n, seed):
    out, i = [], 0
    while len(out) < n:
        random.seed(seed * 100003 + i)
        np.random.seed((seed * 100003 + i) % 2 ** 32)
        kind, st = KINDS[i % 5], STY[(i // 5) % 5]
        _, lab = gen.tobacco_text(kind)
        vis = notation(lab, st)
        style = random.choice(["dot5x7", "dot", "print", "faint"])
        if style == "dot5x7" and not gen.dot_ok(vis):
            style = "dot"
        img = gen.render(vis, style=style)
        i += 1
        if img is not None:
            out.append((gen.to_input(img), lab, kind, st))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--n", type=int, default=750)
    ap.add_argument("--show", type=int, default=0)
    a = ap.parse_args()
    gen.ML_P = 0.0
    data = lines(a.n, 13)
    for ck in a.ckpts:
        sd = torch.load(ck, map_location="cpu")
        m = train.Net(n=sd["fc.weight"].shape[0])
        m.load_state_dict(sd)
        m.eval()
        ok, per_k, per_s, shown = 0, {}, {}, 0
        for i in range(0, len(data), 64):
            ch = data[i:i + 64]
            with torch.no_grad():
                pr = train.decode(m(train.collate([(x, t) for x, t, _, _ in ch])[0]))
            for p, (_, t, k, st) in zip(pr, ch):
                good = p.replace(" ", "") == t.replace(" ", "")
                ok += good
                for d, key in ((per_k, k), (per_s, st)):
                    s = d.setdefault(key, [0, 0])
                    s[0] += good
                    s[1] += 1
                if not good and shown < a.show:
                    print(f"   {k} {st} want {t!r} got {p!r}")
                    shown += 1
        f = lambda d: ", ".join(f"{k} {v[0] / v[1]:.2f}" for k, v in d.items())
        print(f"== {ck}\n   exact {ok / len(data):.3f}  ({f(per_k)})\n   ({f(per_s)})")


if __name__ == "__main__":
    main()
