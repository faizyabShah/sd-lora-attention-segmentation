"""Run 69 lab 26 (exploratory, BOTH domains: real dev 240 photos + generated H1 lab 140 images): general fixes aimed at
the diagnosis (word maps share a word-independent 'salient foreground' component; the walk spreads seeds into it).
Each fix is read out through the plain one-step walk (D1 tail: no re-seeding, no filter) and through paper 2's full
tail (R2g), so a fix must stand without the domain-specific parts.
  SK     graph made doubly stochastic per head (Sinkhorn, 3 rounds): no pixel can be a hub that every pixel walks into
  SYM    symmetrised graph (G + G^T) / 2, rows renormalised
  IND b  seed divided by the graph's in-degree^b (how strongly each pixel is attended), b = 0.5, 1
  SOT    word attention renormalised without the start token: c_w / (1 - c_sot), per module, before the gate
  chk    seed rebuilt from the stored attention (sanity: = the stored seed on real)"""
import sys; sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/runs/65_both_explore")
import torch
from lib65 import run, walk, reseed, full, mmt, up64
from lab13 import gf


def sinkhorn(G, n=3):
    G = G.clone()
    for _ in range(n):
        G /= G.sum(1, keepdim=True).clamp_min(1e-12); G /= G.sum(2, keepdim=True).clamp_min(1e-12)
    return G


def fn(o):
    sh = o.t.shape
    D1 = lambda G, s: full(walk(G, mmt(s)), sh)
    RG = lambda G, s: gf(full(reseed(G, mmt(s)), sh), o.img, 0.02, 1e-3)
    gate = {m: o.gates[m].float().clamp(0, 1) for m in o.gates}
    cw = {m: o.CA[m].float()[:, o.tg].mean(-1) for m in o.gates}
    chk = mmt(sum(up64(cw[m] * gate[m]) for m in o.gates))
    sot = mmt(sum(up64(cw[m] / (o.CA[m].float().sum(-1) - o.CA[m].float()[:, 0]).clamp_min(1e-6) * o.CA[m].float().sum(-1) * gate[m]) for m in o.gates))
    SK = sinkhorn(o.G); SY = (o.G + o.G.transpose(1, 2)) / 2; SY /= SY.sum(2, keepdim=True)
    ind = o.G.mean(0).sum(0); ind = ind / ind.mean()
    out = {"R2g": RG(o.G, o.s), "chk D1": D1(o.G, chk), "chk R2g": RG(o.G, chk),
           "SK D1": D1(SK, o.s), "SK R2g": RG(SK, o.s), "SYM D1": D1(SY, o.s), "SYM R2g": RG(SY, o.s),
           "SOT D1": D1(o.G, sot), "SOT R2g": RG(o.G, sot)}
    for b in (0.5, 1.0):
        s = o.s / ind.pow(b); out[f"IND{b} D1"] = D1(o.G, s); out[f"IND{b} R2g"] = RG(o.G, s)
    return out


if __name__ == "__main__":
    run("lab26", fn, sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 0)
