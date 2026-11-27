#!/usr/bin/env python3
"""Run 52 confirmation (runs/52_lab/FREEZE.md): the frozen candidates on the conf set, scored once.

Candidates (frozen on the dev set; settings at the centre of the dev ridge, not its maximum):
  C1  SR+    seed: per module, target cross-attention / (1 - start-token attention)^0.5, x MK4-LR gate; mean of the
             11 modules at 64 x 64 (= our seed with the start-token normalisation); propagation: random walk with
             restart on the 64 x 64 self-attention sharpened to temperature 0.55, r = sum_{n=1..60} 0.9^n H^n s,
             head-wise, head mean
  C2  R      our seed (unchanged) + random walk with restart, temperature 0.6, restart 0.95
References: T|UL|V0 (ours, frozen) and F|UL|V0. Descriptive only: avg(V0, ERS), the C1 seed with V0, C1 without gate.
Primary: Δ vs T|UL|V0 >= +0.02, Holm (2 tests, one-sided alpha 0.025 on the photo bootstrap) and not-small Δ >= -0.01.
"""
import math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, torch
from lab52_lib import Item, Board, load_set, mmt, up64, SMALL

SET = sys.argv[1] if len(sys.argv) > 1 else "conf"
CANDS = {"C1": dict(b=0.5, tau=0.55, a=0.9), "C2": dict(b=0.0, tau=0.6, a=0.95)}
REF = "T|UL|V0"


def seed(it, b, gated=True, P="T"):
    p = it.d[P]; tg = p["sel"][it.x["cls"]]; s = 0
    for m in p["order"]:
        ca = p["ca"][m].float(); t = ca[:, tg].mean(-1) / (1 - ca[:, 0]).clamp_min(1e-6) ** b
        if gated and p["ga"] is not None:
            t = t * p["ga"][m].float()
        s = s + up64(t)
    return mmt(s)


def Htau(it, P, tau):
    q, k = it.d[P]["qk"][64]; q, k = q.float(), k.float()
    return torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (tau * math.sqrt(q.shape[-1])), dim=-1)


def rwr(H, s, a, nit=60):
    x0 = s[None].expand(H.shape[0], -1).contiguous(); y = x0; r = torch.zeros_like(x0)
    for n in range(1, nit + 1):
        y = torch.bmm(H, y.unsqueeze(-1)).squeeze(-1); r += (a ** n) * y
    return mmt(r.mean(0))


def v0(H, s):
    return mmt(torch.bmm(H, torch.bmm(H, s[None].expand(8, -1).unsqueeze(-1))).squeeze(-1).mean(0))


def main():
    X = load_set(SET); B = Board(X)
    with torch.no_grad():
        for x in X:
            it = Item(x, SET); H = it.H("T")
            s0 = seed(it, 0.0); B.add(REF, x["id"], it.score(v0(H, s0)))
            B.add("F|UL|V0", x["id"], it.score(v0(it.H("F"), seed(it, 0.0, P="F"))))
            B.add("avg(V0,ERS)", x["id"], it.score((v0(H, s0) + mmt(it.ers("T", s0))) / 2))
            for c, k in CANDS.items():
                s = seed(it, k["b"]); B.add(c, x["id"], it.score(rwr(Htau(it, "T", k["tau"]), s, k["a"])))
            s1 = seed(it, 0.5); B.add("C1 seed + V0", x["id"], it.score(v0(H, s1)))
            B.add("C1 without gate", x["id"], it.score(rwr(Htau(it, "T", 0.55), seed(it, 0.5, False), 0.9)))
            del it, H; torch.cuda.empty_cache()
    # Holm over the 2 candidates: one-sided bootstrap p = share of bootstrap deltas <= 0
    def boot(a, b, sub=None):
        Ta, Ua = B.mats(a, sub); Tb, Ub = B.mats(b, sub)
        f = lambda T, U: np.nanmean(np.where(B.Wb @ U > 0, (B.Wb @ T) / np.maximum(B.Wb @ U, 1e-9), np.nan), 1)
        return f(Ta, Ua) - f(Tb, Ub)
    ns = lambda x: x["area"] >= SMALL
    P = {c: float((boot(c, REF) <= 0).mean()) for c in CANDS}; order = sorted(P, key=P.get); ok = True; verdict = {}
    for i, c in enumerate(order):
        lvl = 0.025 / (len(order) - i); ok = ok and P[c] < lvl
        d = B.delta(c, REF)[0]; dn = B.delta(c, REF, ns)[0]
        verdict[c] = ok and d >= 0.02 and dn >= -0.01
        print(f"{c}: Δ {d:+.3f}, one-sided p {P[c]:.4f} (Holm level {lvl:.4f}), not-small Δ {dn:+.3f} -> "
              f"{'CONFIRMED' if verdict[c] else 'not confirmed'}")
    print(f"\n{SET}: {len(X)} items, {len(B.photos)} photos, {sum(x['area'] < SMALL for x in X)} small")
    for k in [REF, "F|UL|V0", "C1", "C2", "avg(V0,ERS)", "C1 seed + V0", "C1 without gate"]:
        print(B.line(k, REF))
    print("\nvs F|UL|V0:")
    for k in ("C1", "C2"):
        print(B.line(k, "F|UL|V0"))


if __name__ == "__main__":
    main()
