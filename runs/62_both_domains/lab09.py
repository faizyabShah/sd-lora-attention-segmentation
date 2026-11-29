"""Run 62 lab 09: refine lab 07's lead, re-seeding (walk -> mask -> walk again from max(seed, mask)).
 rounds 1..6 (does it converge?), re-seed threshold 0.45 / 0.65, mask-only restart, soft re-seed (max(seed, map)),
 later rounds on the tau-1.0 graph, and the mask as the restart with restart strength 0.95."""
import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0])
import torch
from lib62 import run, walk, mmt, items, OUT
import json


def rounds(G, s, K, t=0.55, mode="hard", G2=None, a=0.9):
    m = mmt(s); r = mmt(walk(G, s)); out = []
    for k in range(K):
        if mode == "hard": nxt = torch.maximum(m, (r >= t).float())
        elif mode == "mask": nxt = (r >= t).float()
        else: nxt = torch.maximum(m, r)
        r = mmt(walk(G2 if G2 is not None else G, nxt, a=a)); out.append(r)
    return out


class Multi(dict):
    pass


def methods():
    M = {}
    cache = {}
    def get(Gs, s, key, fn):
        if cache.get("s") is not s: cache.clear(); cache["s"] = s
        if key not in cache: cache[key] = fn()
        return cache[key]
    for k in range(1, 7):
        M[f"R x{k}"] = lambda Gs, s, k=k: get(Gs, s, "base", lambda: rounds(Gs[0.6], s, 6))[k - 1]
    for t in (0.45, 0.65):
        for k in (2, 4):
            M[f"R t{t} x{k}"] = lambda Gs, s, t=t, k=k: get(Gs, s, f"t{t}", lambda: rounds(Gs[0.6], s, 4, t=t))[k - 1]
    for k in (1, 2):
        M[f"R mask-only x{k}"] = lambda Gs, s, k=k: get(Gs, s, "mask", lambda: rounds(Gs[0.6], s, 2, mode="mask"))[k - 1]
        M[f"R soft x{k}"] = lambda Gs, s, k=k: get(Gs, s, "soft", lambda: rounds(Gs[0.6], s, 2, mode="soft"))[k - 1]
        M[f"R later tau1 x{k}"] = lambda Gs, s, k=k: get(Gs, s, "t1", lambda: rounds(Gs[0.6], s, 2, G2=Gs[1.0]))[k - 1]
        M[f"R a0.95 x{k}"] = lambda Gs, s, k=k: get(Gs, s, "a95", lambda: rounds(Gs[0.6], s, 2, a=0.95))[k - 1]
    return M


if __name__ == "__main__":
    run("lab09", methods(), (0.6, 1.0), sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
