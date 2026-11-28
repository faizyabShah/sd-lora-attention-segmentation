"""Lab 10 (dev): gated walk. The gate weights the walk's destination nodes, H_g = H diag(g^b), row-normalised, so mass
does not flow into regions the gate rejects. On M's graph (mean of the 3 decoder 64 x 64 layers). P/R per column."""
import sys, math; sys.path.insert(0, "scripts")
import numpy as np, torch
from lab54_lib import *
X = load_set("dev"); B = Board(X); stats = {}
U = ["up_blocks.3.attentions.%d.transformer_blocks.0.attn1" % i for i in range(3)]
def G(it, tau):
    out = 0
    for m in U:
        q, k = (t.float() for t in it.d["pair"][m]); out = out + torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (tau * math.sqrt(q.shape[-1])), -1)
    return out / 3
def g64(it):
    g = it.d["ga"]; return None if g is None else mmt(sum(up64(g[m].float()) for m in it.order) / len(it.order))
with torch.no_grad():
    for x in X:
        it = Item(x, "dev"); s = it.seed(); gg = g64(it); H = G(it, 0.6)
        M = {"V0": it.V0(s), "M": it.rwr(s, H=H, a=0.9)}
        for b in (0.5, 1.0, 2.0):
            if gg is None:
                M[f"M gated b{b}"] = M["M"]; M[f"M gated b{b} a.95"] = M["M"]; continue
            Hg = H * (gg.clamp_min(1e-3) ** b)[None, None, :]; Hg = Hg / Hg.sum(-1, keepdim=True)
            M[f"M gated b{b}"] = it.rwr(s, H=Hg, a=0.9); M[f"M gated b{b} a.95"] = it.rwr(s, H=Hg, a=0.95)
            del Hg
        for k, m in M.items():
            c = it.counts(m); B.add(k, x["id"], c); stats.setdefault(k, []).append((x["col"], x["area"] < SMALL, *c))
        del it, H
show(B, list(B.r))
print()
for k in ("V0", "M", "M gated b1.0"):
    S = stats[k]
    for c in COLS:
        for z in (True, False):
            r = np.array([t[2:] for t in S if t[0] == c and t[1] == z], float); tp, fp, fn, fo = r.sum(0)
            print(f"{k:14s} {c:8s} {'small' if z else 'large'} P {tp/(tp+fp):.2f} R {tp/(tp+fn):.2f}")
