"""Lab 04 (dev): temperature x steps map for sharpened self-attention propagation, alone and averaged with V0."""
import math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import torch
from lab52_lib import Item, Board, load_set, mmt

X = load_set("dev"); B = Board(X)
TAUS, STEPS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8), (2, 3, 5, 8, 12)


def Htau(it, P, tau):
    q, k = it.d[P]["qk"][64]; q, k = q.float(), k.float()
    return torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (tau * math.sqrt(q.shape[-1])), dim=-1)


with torch.no_grad():
    for x in X:
        it = Item(x, "dev")
        for P in ("T", "F"):
            s = it.seed(P, True); H = it.H(P); x0 = s[None].expand(8, -1).contiguous()
            y = x0
            for n in range(2):
                y = torch.bmm(H, y.unsqueeze(-1)).squeeze(-1)
            v0 = mmt(y.mean(0)); B.add(f"{P}|V0", x["id"], it.score(v0)); ens = {}
            for tau in TAUS:
                Ht = Htau(it, P, tau); y = x0
                for n in range(1, max(STEPS) + 1):
                    y = torch.bmm(Ht, y.unsqueeze(-1)).squeeze(-1)
                    if n in STEPS:
                        v = mmt(y.mean(0)); ens[(tau, n)] = v
                        B.add(f"{P}|t{tau}s{n}", x["id"], it.score(v))
                        B.add(f"{P}|avg(V0,t{tau}s{n})", x["id"], it.score((v0 + v) / 2))
                del Ht
            B.add(f"{P}|ens(V0,t.5s5,t.7s5)", x["id"], it.score((v0 + ens[(0.5, 5)] + ens[(0.7, 5)]) / 3))
            B.add(f"{P}|ens(t.5..t.8 s5)", x["id"], it.score(sum(ens[(t, 5)] for t in (0.5, 0.6, 0.7, 0.8)) / 4))
        del it; torch.cuda.empty_cache()

print("rows: tau; columns: steps. Δ vs T|V0 overall / small / not-small")
for P in ("T", "F"):
    for pre in ("", "avg(V0,"):
        print(f"\n{P} {pre or 'alone'}")
        for tau in TAUS:
            cells = []
            for n in STEPS:
                k = f"{P}|{pre}t{tau}s{n}{')' if pre else ''}"
                d = B.delta(k, "T|V0"); ds = B.delta(k, "T|V0", lambda x: x['area'] < 0.05)
                dn = B.delta(k, "T|V0", lambda x: x['area'] >= 0.05)
                cells.append(f"{d[0]:+.3f}/{ds[0]:+.3f}/{dn[0]:+.3f}{'*' if d[1] > 0 else ' '}")
            print(f"  t{tau}: " + "  ".join(cells))
print()
for k in sorted(B.r, key=lambda k: -B.miou(k))[:12]:
    print(B.line(k, "T|V0"))
