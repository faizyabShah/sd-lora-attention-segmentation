"""Lab 09 (dev): label-free per-item threshold by a conductance sweep cut on the attention graph (Andersen-Chung-Lang
style: walk with restart + the sweep cut of least conductance), with a pull toward 0.55; and map vs graph averaging."""
import sys, math; sys.path.insert(0, "scripts")
import numpy as np, torch, torch.nn.functional as F
from lab54_lib import *
X = load_set("dev"); B = Board(X); TS = torch.arange(0.30, 0.801, 0.025)
U = ["up_blocks.3.attentions.%d.transformer_blocks.0.attn1" % i for i in range(3)]
def Hl(it, m, tau):
    q, k = (t.float() for t in it.d["pair"][m]); return torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (tau * math.sqrt(q.shape[-1])), -1)
def upm(m, it):   # map at mask size, min-maxed, as counts() does
    return m
def sweep(m, A, lam, lo=0.30, hi=0.80):
    v = mmt(m); best, bt = 1e9, 0.55
    for t in TS:
        t = float(t)
        if not lo <= t <= hi: continue
        u = (v >= t).float(); n1 = u.sum()
        if n1 < 4 or n1 > 4092: continue
        cut = u @ (A @ (1 - u)); phi = float(cut / torch.minimum(n1, 4096 - n1)) + lam * abs(t - 0.55)
        if phi < best: best, bt = phi, t
    return bt
with torch.no_grad():
    for x in X:
        it = Item(x, "dev"); s = it.seed(); add = lambda k, m, t=0.55: B.add(k, x["id"], it.counts(m, t))
        H1 = {m: Hl(it, m, 1.0) for m in U}; H6 = {m: Hl(it, m, 0.6) for m in U}
        G1 = sum(H1.values()) / 3; G6 = sum(H6.values()) / 3
        maps = {"V0": it.V0(s), "RWR": it.rwr(s), "M": it.rwr(s, H=G6, a=0.9)}
        maps["Mmap"] = sum(mmt(it.rwr(s, H=H6[m], a=0.9)) for m in U)       # average of maps instead of graphs
        for k, m in maps.items():
            add(k, m)
        del H1, H6
        for gname, G in (("A1", G1.mean(0)), ("A6", G6.mean(0))):
            A = (G + G.T) / 2
            for k in ("V0", "M"):
                for lam in (0.0, 0.5, 2.0):
                    add(f"{k} sweep {gname} λ{lam}", maps[k], sweep(maps[k], A, lam))
                add(f"{k} sweep {gname} narrow", maps[k], sweep(maps[k], A, 0.0, 0.45, 0.65))
        del it, G1, G6
show(B, list(B.r))
