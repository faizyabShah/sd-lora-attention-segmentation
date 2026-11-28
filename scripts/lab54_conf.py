#!/usr/bin/env python3
"""Run 54 confirmation (runs/54_lab/FREEZE.md): D1 and D2 vs uL|V0 on the conf set, scored once.
  D1  walk with restart on G = mean of the 3 decoder 64 x 64 attn1 attentions at temperature 0.6, alpha 0.9, 60 steps
  D2  V0 (two head-wise steps) on the same mean graph at temperature 1
Descriptive: run 52's RWR (single layer, t 0.6, a 0.95); D1 without the gate."""
import math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, torch
from lab54_lib import Item, Board, load_set, mmt, SMALL, COLS

SET = sys.argv[1] if len(sys.argv) > 1 else "conf"
U = [f"up_blocks.3.attentions.{i}.transformer_blocks.0.attn1" for i in range(3)]
REF = "uL|V0"
CANDS = tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else ("D1", "D2")   # run 56: D1 alone


def graph(it, tau):
    out = 0
    for m in U:
        q, k = (t.float() for t in it.d["pair"][m])
        out = out + torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (tau * math.sqrt(q.shape[-1])), -1)
    return out / 3


def steps(H, s, n=2):
    y = s.reshape(1, -1, 1).expand(H.shape[0], -1, 1)
    for _ in range(n):
        y = torch.bmm(H, y)
    return y.squeeze(-1).mean(0)


def main():
    X = load_set(SET); B = Board(X)
    with torch.no_grad():
        for x in X:
            it = Item(x, SET); s = it.seed(); G6, G1 = graph(it, 0.6), graph(it, 1.0)
            B.add(REF, x["id"], it.counts(it.V0(s)))
            B.add("D1", x["id"], it.counts(it.rwr(s, H=G6, a=0.9)))
            B.add("D2", x["id"], it.counts(steps(G1, s)))
            B.add("RWR (run 52)", x["id"], it.counts(it.rwr(s)))
            B.add("D1 without gate", x["id"], it.counts(it.rwr(it.seed(None), H=G6, a=0.9)))
            B.add("V0 without gate", x["id"], it.counts(it.V0(it.seed(None))))
            del it, G6, G1; torch.cuda.empty_cache()
    def boot(a, b):
        Ta, Ua = B.mats(a); Tb, Ub = B.mats(b)
        f = lambda T, U: np.nanmean(np.where(B.Wb @ U > 0, (B.Wb @ T) / np.maximum(B.Wb @ U, 1e-9), np.nan), 1)
        return f(Ta, Ua) - f(Tb, Ub)
    ns = lambda x: x["area"] >= SMALL
    P = {c: float((boot(c, REF) <= 0).mean()) for c in CANDS}; order = sorted(P, key=P.get); ok = True
    for i, c in enumerate(order):
        lvl = 0.025 / (len(order) - i); ok = ok and P[c] < lvl
        d = B.delta(c, REF)[0]; dn = B.delta(c, REF, ns)[0]
        dc = {k: B.delta(c, REF, lambda x, k=k: x["col"] == k)[0] for k in COLS}
        v = ok and d >= 0.02 and min(dc.values()) >= 0 and dn >= -0.005
        print(f"{c}: Δ {d:+.3f}, one-sided p {P[c]:.4f} (Holm level {lvl:.4f}), columns "
              + ", ".join(f"{k} {dc[k]:+.3f}" for k in COLS) + f", not-small {dn:+.3f} -> {'CONFIRMED' if v else 'not confirmed'}")
    print(f"\n{SET}: {len(X)} items, {len(B.photos)} photos, {sum(x['area'] < SMALL for x in X)} small")
    for k in [REF, "D1", "D2", "RWR (run 52)", "D1 without gate", "V0 without gate"]:
        print(B.line(k, REF))
    print("\nper column mIoU:")
    for k in [REF, "D1", "D2"]:
        print(f"{k:16s} " + "  ".join(f"{c} {B.miou(k, lambda x, c=c: x['col'] == c):.3f}" for c in COLS))


if __name__ == "__main__":
    main()
