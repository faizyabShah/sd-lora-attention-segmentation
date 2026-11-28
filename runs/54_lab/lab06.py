"""Lab 06 (dev): other information in the same pass for the seed: end-of-text / padding tokens, heads, module subsets."""
import sys, math; sys.path.insert(0, "scripts")
import numpy as np, torch
from lab54_lib import *
X = load_set("dev"); B = Board(X)
def seedf(it, ca, mods=None):
    return it.seed(ca=ca, mods=mods)
with torch.no_grad():
    for x in X:
        it = Item(x, "dev"); ids = it.d["ids"]; eot = ids.index(49407); pads = list(range(eot + 1, 77))
        res = {m: math.isqrt(it.d["ca77"][m].shape[0]) for m in it.order}
        S = {"word": it.seed(),
             "eot": seedf(it, lambda m: it.ca(m, [eot])),
             "pads": seedf(it, lambda m: it.ca(m, pads)),
             "word+eot": mmt(it.seed() + seedf(it, lambda m: it.ca(m, [eot]))),
             "word*eot": mmt(it.seed() * seedf(it, lambda m: it.ca(m, [eot]))),
             "word/pads": seedf(it, lambda m: it.ca(m) / it.ca(m, pads).clamp_min(1e-6)),
             "word/(word+pads)": seedf(it, lambda m: it.ca(m) / (it.ca(m) + it.ca(m, pads)).clamp_min(1e-9)),
             "head max": seedf(it, lambda m: it.d["cah"][m].float().max(0).values),
             "head geo": seedf(it, lambda m: it.d["cah"][m].float().clamp_min(1e-8).log().mean(0).exp()),
             "res16": it.seed(mods=[m for m in it.order if res[m] == 16]),
             "res32": it.seed(mods=[m for m in it.order if res[m] == 32]),
             "res64": it.seed(mods=[m for m in it.order if res[m] == 64]),
             "res16+32": it.seed(mods=[m for m in it.order if res[m] < 64])}
        # head agreement weighting: weight heads by correlation with the head mean (label-free)
        def hw(m):
            h = it.d["cah"][m].float(); mu = h.mean(0); hc = h - h.mean(1, keepdim=True); c = (hc @ (mu - mu.mean())) / (hc.norm(dim=1) * (mu - mu.mean()).norm() + 1e-9)
            w = c.clamp_min(0) ** 2; return (w[:, None] * h).sum(0) / w.sum().clamp_min(1e-9)
        S["head agree"] = seedf(it, hw)
        for k, s in S.items():
            B.add(f"{k} V0", x["id"], it.counts(it.V0(s)))
            B.add(f"{k} RWR", x["id"], it.counts(it.rwr(s)))
        del it
B2 = Board(X); B2.r = B.r
for k in list(B.r): pass
B.r["V0"] = B.r["word V0"]; show(B, list(B.r))
