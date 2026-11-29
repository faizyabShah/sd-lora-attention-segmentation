"""Run 62 lab 07: rules that set the extent by the graph, not by distance from the seed's peak.
 H  harmonic / random-walker read-out: probability that a walk from each pixel hits the seed's confident core before
    its confident background (fg = mm(s) >= f, bg = mm(s) <= b, clamped every step; 300 steps, head-wise, head mean)
 C  competing walks: walk(s) / (walk(s) + lam * walk(bg)) with bg = 1 - mm(s) (soft) or mm(s) <= 0.1 (hard), masses equalised
 R  re-seeding: walk again from max(mm(s), w * [mm(D1) >= 0.55]) (one or two rounds)
 M  graph mixture: walk on (G_0.6 + G_1.0) / 2; single temperatures 0.7, 0.8 for reference"""
import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0])
import torch
from lib62 import run, walk, mmt


def harmonic(G, s, f, b, nit=300):
    m = mmt(s); fg, bg = m >= f, m <= b
    x = fg.float().reshape(-1, 1)[None].expand(G.shape[0], -1, -1).contiguous()
    for _ in range(nit):
        x = torch.bmm(G, x); x[:, fg] = 1.0; x[:, bg] = 0.0
    return x.mean(0)[:, 0]


def compete(G, s, lam, hard):
    m = mmt(s); bg = (m <= 0.1).float() if hard else 1 - m
    rf, rb = walk(G, m / m.sum()), walk(G, bg / bg.sum().clamp_min(1e-9))
    return rf / (rf + lam * rb).clamp_min(1e-12)


def reseed(G, s, w, rounds):
    m = mmt(s); r = mmt(walk(G, s))
    for _ in range(rounds):
        r = mmt(walk(G, torch.maximum(m, w * (r >= 0.55).float())))
    return r


M = {}
for f in (0.5, 0.7):
    for b in (0.05, 0.1, 0.2):
        M[f"H f{f} b{b}"] = lambda Gs, s, f=f, b=b: harmonic(Gs[0.6], s, f, b)
M["H f0.5 b0.1 tau1"] = lambda Gs, s: harmonic(Gs[1.0], s, 0.5, 0.1)
for lam in (0.5, 1.0, 2.0):
    for hard in (False, True):
        M[f"C lam{lam} {'hard' if hard else 'soft'}"] = lambda Gs, s, lam=lam, hard=hard: compete(Gs[0.6], s, lam, hard)
for w in (0.5, 1.0):
    for k in (1, 2):
        M[f"R w{w} x{k}"] = lambda Gs, s, w=w, k=k: reseed(Gs[0.6], s, w, k)
M["M mix 0.6+1.0"] = lambda Gs, s: walk((Gs[0.6] + Gs[1.0]) / 2, s)
M["tau 1.0"] = lambda Gs, s: walk(Gs[1.0], s)
M["tau 0.8"] = lambda Gs, s: walk(Gs[0.8], s)
M["tau 0.7"] = lambda Gs, s: walk(Gs[0.7], s)
if __name__ == "__main__":
    run("lab07", M, (0.6, 0.7, 0.8, 1.0), sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
