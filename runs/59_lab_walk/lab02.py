"""Lab 02 (development, in-sample): (a) the gate exponent and module subsets of the seed under D1; (b) a query-feature
prototype read-out (cosine of each pixel to the walk-weighted mean query); (c) a graph from cross-attention token
profiles mixed into D1's graph; (d) a mix with the 16 x 16 graphs lifted to 64 x 64."""
import sys, math; sys.path.insert(0, "scripts")
import numpy as np, torch, torch.nn.functional as F
from lab59_lib import *
X = load_dev(); B = Board(X); REF = "D1"


def seed_g(it, gm=1.0, mods=None):
    s = 0
    for m in (mods or it.order):
        s = s + up64(it.ca(m) * it.d["ga"][m].float() ** gm)
    return mmt(s)


def proto(it, r, top=0.2):
    """cosine of each pixel's query to the mean query of the walk's top fraction, per layer and head, mean."""
    out = 0; k = int(4096 * top); idx = torch.topk(r, k).indices
    for m in UP:
        q = F.normalize(it.d["pair"][m][0].float(), dim=-1)          # [8, 4096, d]
        p = F.normalize(q[:, idx].mean(1, keepdim=True), dim=-1)
        out = out + (q * p).sum(-1).mean(0)
    return out / len(UP)


def ca_graph(it, tau=0.1):
    P = 0
    for m in it.order:
        a = it.d["ca77"][m].float()                                   # [N, 77]
        n = math.isqrt(a.shape[0])
        P = P + F.interpolate(a.T.reshape(1, 77, n, n), size=(64, 64), mode="bilinear", align_corners=False).reshape(77, -1).T
    P = F.normalize(P[:, 1:], dim=-1)                                 # drop the start token
    return torch.softmax(P @ P.T / tau, -1)[None]


def lift16(it, tau=1.0):
    m16 = [m for m, v in it.d["pair"].items() if v[0].shape[1] == 256]
    G = sum(att(it, m, tau) for m in m16) / len(m16)                  # [8, 256, 256]
    idx = (torch.arange(64, device=G.device)[:, None] // 4 * 16 + torch.arange(64, device=G.device)[None] // 4).reshape(-1)
    return G[:, idx][:, :, idx] / 16


with torch.no_grad():
    for i, x in enumerate(X):
        it = item(x); s = it.seed(); add = lambda k, m: B.add(k, x["id"], it.counts(m))
        G = graph(it); r = walk(G, s); add(REF, r); add("V0", it.V0(s))
        for gm in (0.5, 1.5, 2.0):
            add(f"gate^{gm} seed", walk(G, seed_g(it, gm)))
        lo = [m for m in it.order if it.d["ca77"][m].shape[0] < 4096]; hi = [m for m in it.order if it.d["ca77"][m].shape[0] == 4096]
        add("seed low-res CA only", walk(G, seed_g(it, 1.0, lo)))
        if hi:
            add("seed 64 CA only", walk(G, seed_g(it, 1.0, hi)))
        pz = proto(it, r)
        add("proto alone", pz); add("D1 x proto", mmt(r) * mmt(pz)); add("D1 + proto", mmt(r) + mmt(pz))
        K = ca_graph(it)
        for w in (0.2, 0.5):
            add(f"D1 graph + CA graph w{w}", walk((1 - w) * G + w * K, s))
        L16 = lift16(it)
        for w in (0.2, 0.4):
            add(f"D1 graph + lifted16 w{w}", walk((1 - w) * G + w * L16, s))
        del G, K, L16, it; torch.cuda.empty_cache()
        if i % 100 == 0:
            print(i, flush=True)
print(f"\n{len(X)} items, {len(B.photos)} photos")
for k in B.r:
    print(B.line(k, REF))
