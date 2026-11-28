"""Run 60 lab 02 (development, in-sample): lab 01's generated-image variants on the real development photos of run 59
(dev + conf + conf2, 240 photos), so a fix for generated images is checked against D1's real-photo gain."""
import sys; sys.path.insert(0, "scripts")
import numpy as np, torch
from lab59_lib import *
X = load_dev(); B = Board(X); REF = "D1"

def power(G, s, k):
    x = s.reshape(1, -1).float().T[None].expand(G.shape[0], -1, -1).contiguous()
    for _ in range(k): x = torch.bmm(G, x)
    return x.mean(0).T[0]

with torch.no_grad():
    for i, x in enumerate(X):
        it = item(x); s = it.seed(); add = lambda k, m: B.add(k, x["id"], it.counts(m)); sm = mmt(s)
        G = graph(it); r = walk(G, s); add(REF, r); add("V0", it.V0(s))
        for a in (0.5, 0.7, 0.95): add(f"D1 a{a}", walk(G, s, a, 200 if a >= .95 else 60))
        add("D1 then G^2", power(G, r, 2))
        add("D1 seed^0.5", walk(G, sm.sqrt())); add("D1 seed clip 0.5", walk(G, (sm / .5).clamp(max=1)))
        add("D1 seed clip 0.3", walk(G, (sm / .3).clamp(max=1)))
        for k in (2, 4, 8, 16): add(f"G06^{k}", power(G, s, k))
        del G; G = graph(it, tau=1.0); add("D1 tau1", walk(G, s)); add("G1^2 (3 layers)", power(G, s, 2)); add("G1^4", power(G, s, 4))
        del G, it; torch.cuda.empty_cache()
        if i % 100 == 0: print(i, flush=True)
print(f"\n{len(X)} items, {len(B.photos)} photos")
for k in B.r: print(B.line(k, REF))
