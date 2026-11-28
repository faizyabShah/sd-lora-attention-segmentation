"""Lab 01 (development, in-sample): D1 diagnosis; graph normalisations (symmetric, Sinkhorn, transpose walk with hub
correction), query-query graphs, head-mean graph, a post-walk gate, and an all-64 graph."""
import sys, math; sys.path.insert(0, "scripts")
import numpy as np, torch
from lab59_lib import *
X = load_dev(); B = Board(X); REF = "D1"
first = True


def sinkhorn(G, n=5):
    for _ in range(n):
        G = G / G.sum(1, keepdim=True).clamp_min(1e-12); G = G / G.sum(2, keepdim=True).clamp_min(1e-12)
    return G


with torch.no_grad():
    for i, x in enumerate(X):
        it = item(x); s = it.seed(); add = lambda k, m: B.add(k, x["id"], it.counts(m))
        if first:
            print("pair modules:", {m: tuple(v[0].shape) for m, v in it.d["pair"].items()}, flush=True); first = False
        G = graph(it); r = walk(G, s); add(REF, r); add("V0", it.V0(s)); add("RWR (run 52)", it.rwr(s))
        # graph normalisations
        A = (G + G.transpose(1, 2)) / 2; A = A / A.sum(2, keepdim=True); add("sym", walk(A, s)); del A
        add("sinkhorn", walk(sinkhorn(G), s))
        one = torch.ones_like(s); mT = walk(G, torch.stack([s, one]), T=True)
        add("transpose walk", mT[0]); add("transpose / hub", mT[0] / mT[1].clamp_min(1e-9))
        add("D1 / hub", r / mT[1].clamp_min(1e-9) ** 0.5)
        # other graphs
        add("qq graph", walk(graph(it, kind="qq"), s)); add("kk graph", walk(graph(it, kind="kk"), s))
        Gm = G.mean(0, keepdim=True); add("head-mean graph", walk(Gm, s)); del Gm
        m64 = [m for m, v in it.d["pair"].items() if v[0].shape[1] == 4096]
        add("all-64 graph", walk(graph(it, mods=m64), s))
        # post-walk gate (the MK4-LR gate at 64 x 64) and seed support
        g = up64(it.d["ga"][it.order[0]].float()).reshape(-1)
        for gm in (0.5, 1.0):
            add(f"D1 x gate^{gm}", mmt(r) * g ** gm)
        add("D1 x seed^0.25", mmt(r) * s.clamp_min(0) ** 0.25)
        del G, it; torch.cuda.empty_cache()
        if i % 100 == 0:
            print(i, flush=True)
print(f"\n{len(X)} items, {len(B.photos)} photos")
for k in B.r:
    print(B.line(k, REF))
print("\nprecision / recall / FP share on other classes:")
for k in (REF, "V0"):
    for c in COLS:
        for nm, f in (("small", lambda x: x["area"] < SMALL), ("large", lambda x: x["area"] >= SMALL)):
            p, rc, o = pr(B, k, lambda x, c=c, f=f: x["col"] == c and f(x))
            print(f"{k:4s} {c:8s} {nm:5s} P {p:.2f} R {rc:.2f} other {o:.2f}")
