"""Lab 06 (dev): RWR on sharpened self-attention, T vs F prompt; what errors remain."""
import math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import numpy as np, torch
from lab52_lib import Item, Board, load_set, mmt, SMALL

X = load_set("dev"); B = Board(X); diag = {}
GRID = [(t, a) for t in (0.55, 0.6, 0.65) for a in (0.9, 0.95, 0.97)]


def Htau(it, P, tau):
    q, k = it.d[P]["qk"][64]; q, k = q.float(), k.float()
    return torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (tau * math.sqrt(q.shape[-1])), dim=-1)


def rwr(H, s, a, nit=60):
    x0 = s[None].expand(H.shape[0], -1).contiguous(); y = x0; r = torch.zeros_like(x0)
    for n in range(1, nit + 1):
        y = torch.bmm(H, y.unsqueeze(-1)).squeeze(-1); r += (a ** n) * y
    return mmt(r.mean(0))


with torch.no_grad():
    for x in X:
        it = Item(x, "dev")
        for P in ("T", "F"):
            s = it.seed(P, True); H = it.H(P)
            v0 = mmt(torch.bmm(H, torch.bmm(H, s[None].expand(8, -1).unsqueeze(-1))).squeeze(-1).mean(0))
            B.add(f"{P}|V0", x["id"], it.score(v0))
            for tau in sorted({t for t, _ in GRID}):
                Ht = Htau(it, P, tau)
                for a in sorted({a for t, a in GRID if t == tau}):
                    m = rwr(Ht, s, a); c = it.score(m); B.add(f"{P}|rwr t{tau} a{a}", x["id"], c)
                    if (tau, a) == (0.6, 0.95):
                        diag[(P, x["id"])] = c
                del Ht
            if P == "T":
                diag[("V0", x["id"])] = it.score(v0)
        del it; torch.cuda.empty_cache()

for k in sorted(B.r, key=lambda k: -B.miou(k)):
    print(B.line(k, "T|V0"))
print("\nitem means (tp, fp, fn, fp on other objects):")
for nm, f in (("small", lambda x: x["area"] < SMALL), ("not small", lambda x: x["area"] >= SMALL)):
    for P in ("V0", "T", "F"):
        R = np.array([diag[(P, x["id"])] for x in X if f(x)], float)
        tp, fp, fn, fo = R.T
        print(f"  {nm:9s} {P:3s}: IoU {np.mean(tp / np.maximum(tp + fp + fn, 1)):.3f} rec {np.mean(tp / np.maximum(tp + fn, 1)):.2f} "
              f"prec {np.mean(tp / np.maximum(tp + fp, 1)):.2f} FP share on other objects {np.mean(fo / np.maximum(fp, 1)):.2f} "
              f"IoU<0.1: {np.mean(tp / np.maximum(tp + fp + fn, 1) < 0.1):.2f}")
