"""Lab 05 (dev): random walk with restart on sharpened self-attention; stop-when-stable propagation."""
import math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import torch
from lab52_lib import Item, Board, load_set, mmt

X = load_set("dev"); B = Board(X)
TAUS, ALPHAS, NIT = (0.5, 0.6, 0.7, 1.0), (0.7, 0.8, 0.9, 0.95), 40


def Htau(it, P, tau):
    q, k = it.d[P]["qk"][64]; q, k = q.float(), k.float()
    return torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (tau * math.sqrt(q.shape[-1])), dim=-1)


def step(H, y):
    return torch.bmm(H, y.unsqueeze(-1)).squeeze(-1)


with torch.no_grad():
    for x in X:
        it = Item(x, "dev")
        for P in ("T",):
            s = it.seed(P, True); x0 = s[None].expand(8, -1).contiguous()
            v0 = mmt(step(it.H(P), step(it.H(P), x0)).mean(0)); B.add(f"{P}|V0", x["id"], it.score(v0))
            for tau in TAUS:
                Ht = Htau(it, P, tau)
                # RWR: r = (1 - a) sum_n a^n H^n s (n >= 1 so the raw seed is not copied)
                for a in ALPHAS:
                    y = x0; r = torch.zeros_like(x0)
                    for n in range(1, NIT + 1):
                        y = step(Ht, y); r += (a ** n) * y
                    B.add(f"{P}|rwr t{tau} a{a}", x["id"], it.score(mmt(r.mean(0))))
                # stop when the 0.55 mask changes < 1% of its area between steps (from step 2, max 30)
                y = step(Ht, x0); prev = mmt(y.mean(0)) >= 0.55; n_st = 30
                for n in range(2, 31):
                    y = step(Ht, y); cur = mmt(y.mean(0)) >= 0.55
                    if (cur ^ prev).sum() < 0.01 * max(int(cur.sum()), 1):
                        n_st = n; break
                    prev = cur
                B.add(f"{P}|stable t{tau}", x["id"], it.score(mmt(y.mean(0))))
                del Ht
        del it; torch.cuda.empty_cache()

for k in sorted(B.r, key=lambda k: -B.miou(k)):
    print(B.line(k, "T|V0"))
