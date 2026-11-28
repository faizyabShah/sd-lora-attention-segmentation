"""Run 60 lab 05 (analysis of labs 03-04): fixed temperatures vs a per-image temperature whose graph entropy matches a
target taken from the real development photos (median entropy at tau 0.6). Label-free; the target uses no labels."""
import sys, json; sys.path.insert(0, "scripts")
import numpy as np
from lab59_lib import load_dev, Board
G = json.load(open("/home/shafa/sg_comp/tmp/r60/lab03_gen.json")); Rl = json.load(open("/home/shafa/sg_comp/tmp/r60/lab04_real.json"))
TAUS = [k for k in Rl[0]["H"]]
Hr = np.array([[r["H"][t] for t in TAUS] for r in Rl]); Hg = np.array([[r["H"][t] for t in TAUS] for r in G])
print("tau:", TAUS)
print("graph entropy median  real:", Hr.mean(0).round(3) if False else np.median(Hr, 0).round(3))
for ds in ("voc", "coco"):
    k = np.array([r["ds"] == ds for r in G]); print(f"                      {ds:4s}:", np.median(Hg[k], 0).round(3))
i06 = TAUS.index("0.6"); targets = {"real median @0.6": np.median(Hr[:, i06])}
targets["real p25 @0.6"] = np.percentile(Hr[:, i06], 25); targets["real p75 @0.6"] = np.percentile(Hr[:, i06], 75)
def pick(H, h):  # per-image tau index whose entropy is closest to the target
    return np.abs(H - h).argmin(1)
def gmiou(sel, ds):
    rows = [(r, j) for r, j in zip(G, sel) if r["ds"] == ds]; C = sorted({r["cls"] for r, _ in rows})
    return np.mean([sum(r["I"][TAUS[j]] for r, j in rows if r["cls"] == c) / sum(r["U"][TAUS[j]] for r, j in rows if r["cls"] == c) for c in C])
print("\nGENERATED lab subset (class-macro mIoU at 0.55; D1 = tau 0.6)")
ref = {ds: gmiou([i06] * len(G), ds) for ds in ("voc", "coco")}
for j, t in enumerate(TAUS):
    print(f"  tau {t:4s}            voc {gmiou([j]*len(G),'voc'):.3f} ({gmiou([j]*len(G),'voc')-ref['voc']:+.3f})  coco {gmiou([j]*len(G),'coco'):.3f} ({gmiou([j]*len(G),'coco')-ref['coco']:+.3f})")
for nm, h in targets.items():
    s = pick(Hg, h); print(f"  entropy-matched, {nm} (H*={h:.3f}): voc {gmiou(s,'voc')-ref['voc']:+.3f}  coco {gmiou(s,'coco')-ref['coco']:+.3f}  "
                           f"mean tau gen {np.mean([float(TAUS[j]) for j in s]):.2f}")
print("\nREAL development photos (Board deltas vs D1)")
X = load_dev(); B = Board(X); ids = [r["id"] for r in Rl]; assert ids == [x["id"] for x in X]
for j, t in enumerate(TAUS):
    for r in Rl: B.add(f"tau {t}", r["id"], tuple(r["C"][t]))
for nm, h in targets.items():
    s = pick(Hr, h); print(f"  {nm}: mean tau real {np.mean([float(TAUS[j]) for j in s]):.2f}")
    for r, j in zip(Rl, s): B.add(f"ent-match {nm}", r["id"], tuple(r["C"][TAUS[j]]))
for k in B.r: print(B.line(k, "tau 0.6"))
