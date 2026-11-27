"""Lab 02 (dev): tighten the extent around the peak without shrinking large objects."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import torch
from lab52_lib import Item, Board, load_set, mmt

X = load_set("dev"); B = Board(X)


def variants(it, P):
    s = it.seed(P, True); H = it.H(P); Hm = H.mean(0); v0 = mmt(it.V0(P, s)); out = {"V0": v0}
    for g in (2, 4):
        out[f"pow{g}>V0"] = mmt(it.V0(P, s ** g))
    out["ERS"] = mmt(it.ers(P, s)); out["avg(V0,ERS)"] = (v0 + out["ERS"]) / 2
    out["V0*seed^.5"] = v0 * s.sqrt()
    # transposed propagation: pixels the high-scoring pixels attend to
    for g in (1, 4):
        w = v0 ** g; w = w / w.sum(); out[f"HT(V0^{g})"] = mmt(Hm.T @ w)
    # peak affinity: where the peak pixel attends (2 steps), times V0
    pk = int(v0.argmax()); a = Hm[pk]; a2 = mmt(Hm.T @ a)
    out["V0*peakaff"] = v0 * mmt(a); out["V0*peakaff2"] = v0 * a2
    # V0 on 4 steps instead of 2 (more spread) and 1 step
    out["V1"] = mmt(it.V0(P, s, 1)); out["V4"] = mmt(it.V0(P, s, 4))
    if it.d[P]["g64"] is not None:
        out["V0*g64"] = v0 * mmt(it.d[P]["g64"].float().reshape(-1))
    return out


with torch.no_grad():
    for x in X:
        it = Item(x, "dev")
        for P in ("T", "F"):
            for k, m in variants(it, P).items():
                B.add(f"{P}|{k}", x["id"], it.score(m))
        del it; torch.cuda.empty_cache()
for k in sorted(B.r, key=lambda k: -B.miou(k)):
    print(B.line(k, "T|V0"))
