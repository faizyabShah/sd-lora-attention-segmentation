"""Run 69 lab 27 (exploratory, BOTH domains): segment-level read-out from the model's own self-attention graph, as one
general replacement for re-seeding (extent) and the guided filter (edges). Spectral segments: eigenvectors 2..k+1 of
the normalised symmetric graph D^-1/2 A D^-1/2 (A = head-mean (G + G^T)/2), rows unit-normalised, k-means (K segments,
fixed init). The walk map r (one walk, D1) is then averaged inside each segment.
  SEGK      map = segment mean of r                  (K = 8, 16, 32)
  SEGK mix  map = (r + segment mean of r) / 2
  SEGK R2   same on the re-seeded map (no filter)"""
import sys; sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/runs/65_both_explore")
import torch
from lib65 import run, walk, reseed, full, mmt
from lab13 import gf


def segments(G, K, k=20, it=30):
    A = G.mean(0); A = (A + A.T) / 2; d = A.sum(1).rsqrt(); L = d[:, None] * A * d[None]
    ev = torch.linalg.eigh(L.double())[1][:, -(k + 1):-1].float().flip(1); X = ev / ev.norm(dim=1, keepdim=True).clamp_min(1e-12)
    g = torch.Generator(device=X.device).manual_seed(0); c = [X[torch.randint(0, X.shape[0], (1,), generator=g, device=X.device)].squeeze(0)]
    for _ in range(K - 1):                                     # k-means++ (deterministic generator)
        dm = torch.cdist(X, torch.stack(c)).amin(1) ** 2; c.append(X[torch.multinomial(dm / dm.sum(), 1, generator=g)].squeeze(0))
    C = torch.stack(c)
    for _ in range(it):
        a = torch.cdist(X, C).argmin(1)
        C = torch.stack([X[a == j].mean(0) if (a == j).any() else C[j] for j in range(K)])
    return torch.cdist(X, C).argmin(1)


def segmean(r, a, K):
    s = torch.zeros(K, device=r.device).index_add_(0, a, r); n = torch.zeros(K, device=r.device).index_add_(0, a, torch.ones_like(r))
    return (s / n.clamp_min(1))[a]


def fn(o):
    sh = o.t.shape; r = mmt(walk(o.G, o.s)); r2 = reseed(o.G, o.s); out = {"R2g": gf(full(r2, sh), o.img, 0.02, 1e-3)}
    for K in (8, 16, 32):
        a = segments(o.G, K); m = mmt(segmean(r, a, K))
        out[f"SEG{K}"] = full(m, sh); out[f"SEG{K} mix"] = full((r + m) / 2, sh); out[f"SEG{K} R2"] = full(mmt(segmean(r2, a, K)), sh)
    return out


if __name__ == "__main__":
    run("lab27", fn, sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 0)
