"""Run 62 lab 08: spectral low-pass read-outs. The symmetrised head-mean graph's top-k eigenvectors span smooth,
segment-like functions; projecting the seed onto them fills a segment whatever its size (no distance decay).
 P  k in {4, 8, 16, 32, 64}, tau 0.6 and 1.0
 PW walk on the projected seed (projection then D1), k 16, 32"""
import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0])
import torch
from lib62 import run, walk, mmt
KS = (4, 8, 16, 32, 64)
_cache = {}


def eig(G):
    if _cache.get("G") is not G:                                      # holds G, so identity is not reused
        _cache.clear(); A = G.mean(0); A = (A + A.T) / 2
        d = A.sum(1).rsqrt(); L = d[:, None] * A * d[None]          # normalised affinity D^-1/2 A D^-1/2
        w, U = torch.linalg.eigh(L.double()); _cache.update(G=G, v=(U[:, -max(KS):].flip(1).float(), d))
    return _cache["v"]


def proj(G, s, k):
    U, d = eig(G); x = s / d                                           # project in the normalised domain
    return (U[:, :k] @ (U[:, :k].T @ x)) * d


M = {}
for tau in (0.6, 1.0):
    for k in KS:
        M[f"P k{k} tau{tau}"] = lambda Gs, s, k=k, tau=tau: proj(Gs[tau], s, k)
for k in (16, 32):
    M[f"PW k{k}"] = lambda Gs, s, k=k: walk(Gs[0.6], mmt(proj(Gs[0.6], s, k)).clamp_min(0))
if __name__ == "__main__":
    run("lab08", M, (0.6, 1.0), sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
