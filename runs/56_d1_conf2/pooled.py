"""Run 56 descriptive: D1 vs uL|V0 on run 54's conf + conf2 pooled (160 photos)."""
import sys, math; sys.path.insert(0, "scripts")
import torch
from lab54_lib import *
from lab54_conf import graph
X = [dict(x, set=s) for s in ("conf", "conf2") for x in load_set(s)]; B = Board(X)
with torch.no_grad():
    for x in X:
        it = Item(x, x["set"]); s = it.seed()
        B.add("uL|V0", x["id"], it.counts(it.V0(s))); B.add("D1", x["id"], it.counts(it.rwr(s, H=graph(it, 0.6), a=0.9)))
        del it
print(len(X), "items", len(B.photos), "photos"); show(B, ["uL|V0", "D1"], "uL|V0")
