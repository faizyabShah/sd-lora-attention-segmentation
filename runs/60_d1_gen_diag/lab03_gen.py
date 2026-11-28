"""Run 60 lab 03 (exploratory): temperature grid for D1 on the generated lab subset, with each graph's normalised row
entropy saved, so a per-image temperature matched to a real-photo entropy target can be read out afterwards (lab 05)."""
import sys, json, math
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
W = Path("/home/shafa/sg_comp/jc_eval43/d160"); DEV = "cuda"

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


TAUS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2)
out = []
with torch.no_grad():
    for ds in ("voc", "coco"):
        for f in sorted(f for f in (W / ds).glob("*.npz") if ".tmp" not in f.name):
            z = np.load(f); s = torch.from_numpy(z["seeds"][1]).float().reshape(1, -1).to(DEV); t = torch.from_numpy(z["truth"]).to(DEV)
            r = {"ds": ds, "cls": str(z["cls"]), "id": f.stem, "I": {}, "U": {}, "H": {}}
            for tau in TAUS:
                G = graph(z, list(range(33)), tau)
                r["H"][tau] = float(-(G * (G + 1e-12).log()).sum(-1).mean() / math.log(4096))
                m = F.interpolate(mmt(walk(G, s)).reshape(1, 1, 64, 64), size=t.shape, mode="bilinear", align_corners=False)[0, 0] >= .55
                r["I"][tau], r["U"][tau] = int((m & t).sum()), int((m | t).sum()); del G
            out.append(r); torch.cuda.empty_cache()
        print(ds, flush=True)
Path("/home/shafa/sg_comp/tmp/r60/lab03_gen.json").write_text(json.dumps(out))
