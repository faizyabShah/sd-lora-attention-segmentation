"""Lab 03 (development, in-sample): (a) size-dependent post-walk gate: the gate helps small items and hurts large ones
(lab 01), so apply it only when D1's own mask is small (label-free area at 0.55), or with an exponent that falls with
that area; (b) a competitor walk from the prompt's other content tokens ("photograph"), as a soft ratio."""
import sys; sys.path.insert(0, "scripts")
import numpy as np, torch
from lab59_lib import *
X = load_dev(); B = Board(X); REF = "D1"
with torch.no_grad():
    for i, x in enumerate(X):
        it = item(x); s = it.seed(); add = lambda k, m: B.add(k, x["id"], it.counts(m))
        G = graph(it); r = mmt(walk(G, s)); add(REF, r)
        g = up64(it.d["ga"][it.order[0]].float()).reshape(-1); a = float((r >= 0.55).float().mean())
        for a0 in (0.02, 0.05, 0.1, 0.2):
            for gm in (0.5, 1.0):
                add(f"switch a<{a0} gate^{gm}", r * g ** gm if a < a0 else r)
                add(f"ramp a0 {a0} gate^{gm}", r * g ** (gm * max(0.0, 1 - a / a0)))
        # competitor: walk from the CA of the other content tokens (prompt "A photograph of a {word}")
        toks = [t for t in range(1, 6) if t not in list(it.tg)]
        c = 0
        for m in it.order:
            c = c + up64(it.ca(m, toks))
        c = mmt(c); rc = mmt(walk(G, c))
        for b in (0.25, 0.5, 1.0):
            add(f"ratio vs other tokens b{b}", r / (r + b * rc + 1e-6))
            add(f"D1 - b*other b{b}", r - b * rc)
        del G, it; torch.cuda.empty_cache()
        if i % 100 == 0:
            print(i, flush=True)
print(f"\n{len(X)} items, {len(B.photos)} photos")
for k in B.r:
    print(B.line(k, REF))
