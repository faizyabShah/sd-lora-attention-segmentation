"""Lab 02 (dev): region voting. Over-segment the photo by k-means on self-attention features; score each region by the
propagated map's mean; output the region score (or a blend). Also Otsu read-out. In-sample."""
import sys; sys.path.insert(0, "scripts")
import numpy as np, torch, torch.nn.functional as F
from lab54_lib import *

def kmeans(Z, K, it=25, seed=0):
    g = torch.Generator(device=Z.device).manual_seed(seed); n = Z.shape[0]
    C = Z[torch.randint(0, n, (1,), generator=g, device=Z.device)]
    for _ in range(K - 1):        # k-means++
        d = (1 - Z @ C.T).clamp_min(0).min(1).values
        C = torch.cat([C, Z[torch.multinomial(d + 1e-9, 1, generator=g)]])
    for _ in range(it):
        a = (Z @ C.T).argmax(1); C = F.normalize(torch.zeros_like(C).index_add_(0, a, Z), dim=1)
    return (Z @ C.T).argmax(1)

def feats(it, kind):
    if kind == "q64":
        q, _ = it.qk(64); return F.normalize(q.permute(1, 0, 2).reshape(4096, -1), dim=1)
    if kind == "k64":
        _, k = it.qk(64); return F.normalize(k.permute(1, 0, 2).reshape(4096, -1), dim=1)
    if kind == "H":     # rows of the head-mean attention (affinity profile), sqrt for Hellinger
        return F.normalize(it.H(64).mean(0).sqrt(), dim=1)
    if kind == "q32":
        q, _ = it.qk(32); z = q.permute(0, 2, 1).reshape(1, -1, 32, 32)
        z = F.interpolate(z, size=(64, 64), mode="bilinear", align_corners=False)[0].reshape(z.shape[1], -1).T
        return F.normalize(z, dim=1)

def vote(m, lab, K):
    s = torch.zeros(K, device=m.device).index_add_(0, lab, m); c = torch.bincount(lab, minlength=K).float()
    return (s / c.clamp_min(1))[lab]

def otsu(m, n=64):
    m = mmt(m); h = torch.histc(m, n, 0, 1); p = h / h.sum(); w = torch.cumsum(p, 0); c = torch.arange(n, device=m.device) / n
    mu = torch.cumsum(p * c, 0); mt = mu[-1]; sb = (mt * w - mu) ** 2 / (w * (1 - w)).clamp_min(1e-9)
    return float(c[sb.argmax()])

X = load_set("dev"); FN = {}
FN["V0"] = lambda it, C: C["V0"]; FN["RWR"] = lambda it, C: C["RWR"]
for kind in ("q64", "H", "q32"):
    for K in (8, 16, 32):
        FN[f"vote {kind} K{K} V0"] = (lambda kind, K: lambda it, C: vote(mmt(C["V0"]), C[(kind, K)], K))(kind, K)
for K in (8, 16, 32):
    FN[f"vote H K{K} RWR"] = (lambda K: lambda it, C: vote(mmt(C["RWR"]), C[("H", K)], K))(K)
    FN[f"½V0+½vote H K{K}"] = (lambda K: lambda it, C: mmt(C["V0"]) / 2 + mmt(vote(mmt(C["V0"]), C[("H", K)], K)) / 2)(K)
FN["vote H K8+16+32 V0"] = lambda it, C: sum(vote(mmt(C["V0"]), C[("H", K)], K) for K in (8, 16, 32))
B = Board(X); BO = Board(X)
with torch.no_grad():
    for x in X:
        it = Item(x, "dev"); s = it.seed(); C = {"V0": it.V0(s), "RWR": it.rwr(s)}
        for kind in ("q64", "H", "q32"):
            Z = feats(it, kind)
            for K in (8, 16, 32):
                C[(kind, K)] = kmeans(Z, K)
        for k, f in FN.items():
            B.add(k, x["id"], it.counts(f(it, C)))
        for k in ("V0", "RWR"):
            BO.add(k + " otsu", x["id"], it.counts(C[k], otsu(C[k])))
        BO.add("V0", x["id"], it.counts(C["V0"]))
        del it
show(B, list(FN)); print(); show(BO, ["V0 otsu", "RWR otsu"])
