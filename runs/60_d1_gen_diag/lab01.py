"""Run 60 lab 01 (exploratory, in-sample on the lab subset of run 43's H1): propagation variants on generated images.
Hypothesis from diag 01-02: D1's restart keeps the map near the seed's peak (cat face, bottle neck), so extent is lost."""
import math, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
W = Path("/home/shafa/sg_comp/jc_eval43/d160"); DEV = "cuda"
NC = 11  # calls per layer; pairs ordered layer0 calls, layer1 calls, layer2 calls


def att(q, k, tau):
    q, k = q.to(DEV).float(), k.to(DEV).float()
    return torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (tau * math.sqrt(q.shape[-1])), -1)


def graph(z, idx, tau):
    G = 0
    for i in idx:
        G = G + att(torch.from_numpy(z["q"][i]), torch.from_numpy(z["k"][i]), tau)
    return G / len(idx)


def walk(G, S, a=0.9, nit=60, start=1):
    x = S.T[None].expand(G.shape[0], -1, -1).contiguous(); r = torch.zeros_like(x)
    for n in range(1, nit + 1):
        x = torch.bmm(G, x)
        if n >= start: r += (a ** n) * x
    return r.mean(0).T


def power(G, S, k):
    x = S.T[None].expand(G.shape[0], -1, -1).contiguous()
    for _ in range(k): x = torch.bmm(G, x)
    return x.mean(0).T


def mmt(x):
    lo, hi = x.min(-1, keepdim=True).values, x.max(-1, keepdim=True).values
    return (x - lo) / (hi - lo).clamp_min(1e-12)


ALL = list(range(33)); LAST = [10, 21, 32]; L2 = list(range(22, 33))
res = {}
for ds in ("voc", "coco"):
    fs = sorted(f for f in (W / ds).glob("*.npz") if ".tmp" not in f.name)
    for f in fs:
        z = np.load(f); s = torch.from_numpy(z["seeds"][1]).float().reshape(1, -1).to(DEV); sm = mmt(s)
        V = {}
        G = graph(z, ALL, 0.6)
        V["D1"] = walk(G, s)
        V["D1 recheck vs saved"] = torch.from_numpy(z["D1"][1]).reshape(1, -1).to(DEV)
        for a in (0.5, 0.7, 0.95, 0.99): V[f"D1 a{a}"] = walk(G, s, a, 200 if a >= .95 else 60)
        V["D1 skip n=1"] = walk(G, s, start=2)
        V["D1 then G^2"] = power(G, V["D1"], 2)
        V["D1 seed^0.5"] = walk(G, sm.sqrt())
        V["D1 seed clip 0.5"] = walk(G, (sm / 0.5).clamp(max=1))
        V["D1 seed clip 0.3"] = walk(G, (sm / 0.3).clamp(max=1))
        for k in (2, 4, 8, 16): V[f"G06^{k}"] = power(G, s, k)
        del G
        G = graph(z, ALL, 1.0)
        V["D1 tau1"] = walk(G, s); V["G1^2 (3 layers)"] = power(G, s, 2); V["G1^4"] = power(G, s, 4)
        del G
        G = graph(z, LAST, 0.6); V["D1 last call only"] = walk(G, s); del G
        G = graph(z, L2, 0.6); V["D1 layer2 only"] = walk(G, s); del G
        G = graph(z, L2, 1.0); V["layer2 tau1 ^2 (≈V0)"] = power(G, s, 2); V["layer2 tau1 walk"] = walk(G, s); del G
        V["V0"] = torch.from_numpy(z["V0"][1]).reshape(1, -1).to(DEV)
        t = torch.from_numpy(z["truth"]).to(DEV); cls = str(z["cls"])
        for nm, x in V.items():
            m = F.interpolate(mmt(x.float()).reshape(1, 1, 64, 64), size=t.shape, mode="bilinear", align_corners=False)[0, 0] >= 0.55
            I, U = (m & t).sum().item(), (m | t).sum().item()
            res.setdefault(nm, []).append((ds, cls, I, U, f.stem))
        torch.cuda.empty_cache()
    print(ds, len(fs), "images", flush=True)

rng = np.random.default_rng(0)
def miou(rows, ds):
    rows = [r for r in rows if r[0] == ds]; C = sorted({r[1] for r in rows})
    return np.mean([sum(r[2] for r in rows if r[1] == c) / max(sum(r[3] for r in rows if r[1] == c), 1) for c in C])
def boot(a, b, ds, B=1000):
    A = [r for r in res[a] if r[0] == ds]; Bv = [r for r in res[b] if r[0] == ds]; n = len(A); d = []
    for _ in range(B):
        i = rng.integers(0, n, n); d.append(miou([A[j] for j in i], ds) - miou([Bv[j] for j in i], ds))
    return np.percentile(d, [2.5, 97.5])
print(f"{'variant':28s}  voc    Δ D1   Δ V0  |  coco   Δ D1   Δ V0")
for nm in res:
    o = [f"{nm:28s}"]
    for ds in ("voc", "coco"):
        x = miou(res[nm], ds); o.append(f"{x:.3f} {x - miou(res['D1'], ds):+.3f} {x - miou(res['V0'], ds):+.3f} |")
    print("  ".join(o), flush=True)
for nm in ("D1", "D1 then G^2", "G06^4", "D1 seed clip 0.3", "D1 a0.5"):
    print(nm, "- V0 CI:", "voc", boot(nm, "V0", "voc").round(3), "coco", boot(nm, "V0", "coco").round(3))
