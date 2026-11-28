"""Lab 04 (development, in-sample): refine lab 03's lead, D1 minus b x the walk from the prompt's other content tokens
(larger items +0.022, small -0.035 at b 0.25). Which tokens, which b, subtraction at the seed or after the walk, and
applying it only when D1's own mask is not small (label-free area at 0.55)."""
import sys; sys.path.insert(0, "scripts")
import numpy as np, torch
from lab59_lib import *
X = load_dev(); B = Board(X); REF = "D1"
with torch.no_grad():
    for i, x in enumerate(X):
        it = item(x); s = it.seed(); add = lambda k, m: B.add(k, x["id"], it.counts(m))
        G = graph(it); r = mmt(walk(G, s)); add(REF, r); a = float((r >= 0.55).float().mean())
        tg = list(it.tg); TOK = {"all other": [t for t in range(1, 6) if t not in tg], "photograph": [2], "a/of": [1, 3, 4]}
        for nm, toks in TOK.items():
            c = 0
            for m in it.order:
                c = c + up64(it.ca(m, toks))
            c = mmt(c); rc = mmt(walk(G, c))
            for b in ((0.1, 0.15, 0.2, 0.25, 0.3) if nm == "all other" else (0.15, 0.25)):
                v = r - b * rc; add(f"{nm} b{b}", v)
                if nm == "all other":
                    for a0 in (0.03, 0.05, 0.1):
                        add(f"{nm} b{b} if area>={a0}", v if a >= a0 else r)
            if nm == "all other":
                for b in (0.15, 0.25):
                    add(f"seed-level {nm} b{b}", walk(G, (s - b * c).clamp_min(0)))
        del G, it; torch.cuda.empty_cache()
        if i % 100 == 0:
            print(i, flush=True)
print(f"\n{len(X)} items, {len(B.photos)} photos")
for k in B.r:
    print(B.line(k, REF))
