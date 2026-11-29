"""Run 65 lab 12: refinements of the re-seeding walk itself (D1 graph unless noted).
 R conv          rounds until the mask changes by < 1% of the image (max 6)
 R gated-mask q  re-seed mask restricted to pixels whose gate > q (the absent-class profile vetoes other objects)
 R seed*gate     restart from max(s, mask * g) (soft gate on the added region)
 R add-only      final map = max(round-0 map, last map): never removes seed pixels
 R mean rounds   mean of the round-0, 1, 2 maps"""
import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0])
import torch
from lib65 import run, walk, reseed, full, mmt


def rounds(G, s, K=2, thr=0.55, gate=None, q=None, soft=False, conv=False):
    s = mmt(s); r = mmt(walk(G, s)); maps = [r]
    for k in range(6 if conv else K):
        m = (r >= thr).float()
        if gate is not None and q is not None: m = m * (gate > q).float()
        if soft: m = m * gate
        prev = r >= thr; r = mmt(walk(G, torch.maximum(s, m))); maps.append(r)
        if conv and float(((r >= thr) ^ prev).float().mean()) < 0.01: break
    return maps


def fn(o):
    sh = o.t.shape; out = {}
    out["R conv"] = full(rounds(o.G, o.s, conv=True)[-1], sh)
    for q in (0.1, 0.3):
        out[f"R gated-mask {q}"] = full(rounds(o.G, o.s, gate=o.g, q=q)[-1], sh)
    out["R seed*gate"] = full(rounds(o.G, o.s, gate=o.g, soft=True)[-1], sh)
    ms = rounds(o.G, o.s)
    out["R add-only"] = full(torch.maximum(ms[0], ms[-1]), sh); out["R mean rounds"] = full(sum(ms) / 3, sh)
    return out


if __name__ == "__main__":
    run("lab12", fn, sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 0)
