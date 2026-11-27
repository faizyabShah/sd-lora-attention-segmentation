"""Lab 01 (dev): reference cells and where our maps go wrong."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import numpy as np, torch, torch.nn.functional as F
from lab52_lib import Item, Board, load_set, mmt, SMALL

X = load_set(sys.argv[1] if len(sys.argv) > 1 else "dev"); B = Board(X); diag = []
with torch.no_grad():
    for x in X:
        it = Item(x, "dev")
        M = {}
        for P in ("T", "F"):
            for gn, gated in (("U-", False), ("UL", True)):
                s = it.seed(P, gated); M[f"{P}|{gn}|seed"] = s; M[f"{P}|{gn}|V0"] = it.V0(P, s); M[f"{P}|{gn}|ERS"] = it.ers(P, s)
        for k, m in M.items():
            B.add(k, x["id"], it.score(m))
        # where does the seed / final map put its mass? (64 x 64, truth area-downsampled)
        t64 = F.adaptive_avg_pool2d(torch.from_numpy(it.t.astype(np.float32))[None, None], 64)[0, 0].reshape(-1).to(m.device)
        o64 = F.adaptive_avg_pool2d(torch.from_numpy(it.other.astype(np.float32))[None, None], 64)[0, 0].reshape(-1).to(m.device)
        row = {"id": x["id"], "cls": x["cls"], "area": x["area"]}
        for k in ("T|UL|seed", "T|UL|V0", "F|UL|V0"):
            v = mmt(M[k]); w = v / v.sum()
            row[k] = dict(on=float((w * t64).sum()), oth=float((w * o64).sum()), peak_on=float(t64[v.argmax()]),
                          peak_oth=float(o64[v.argmax()]))
        tp, fp, fn, fo = it.score(M["T|UL|V0"]); row["fp_other"] = fo / max(fp, 1); row["iou"] = tp / max(tp + fp + fn, 1)
        row["rec"] = tp / max(tp + fn, 1); row["prec"] = tp / max(tp + fp, 1); diag.append(row)
        del it; torch.cuda.empty_cache()

ref = "T|UL|V0"
print(f"dev: {len(X)} items, {len(B.photos)} photos, {sum(x['area'] < SMALL for x in X)} small")
for k in sorted(B.r):
    print(B.line(k, ref))
import json
json.dump(diag, open("/home/shafa/sg_comp/tmp/r52/diag01.json", "w"))
sm = [r for r in diag if r["area"] < SMALL]; ns = [r for r in diag if r["area"] >= SMALL]
for nm, R in (("small", sm), ("not small", ns)):
    f = lambda k, s: np.mean([r[k][s] for r in R])
    print(f"{nm:9s} n={len(R)} T|UL|V0 IoU {np.mean([r['iou'] for r in R]):.3f} rec {np.mean([r['rec'] for r in R]):.2f} "
          f"prec {np.mean([r['prec'] for r in R]):.2f} FP share on other objects {np.mean([r['fp_other'] for r in R]):.2f}")
    for k in ("T|UL|seed", "T|UL|V0", "F|UL|V0"):
        print(f"   {k:10s} mass on target {f(k, 'on'):.2f} on other objects {f(k, 'oth'):.2f}  "
              f"peak on target {f(k, 'peak_on'):.2f} peak on other {f(k, 'peak_oth'):.2f}")
