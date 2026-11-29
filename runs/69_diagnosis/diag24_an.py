"""Run 69 diag 24 analysis: wrong-object seeds in multi-object real dev photos (descriptive)."""
import sys, json, glob, collections; sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/scripts")
import numpy as np, torch
from lab59_lib import load_dev
OUT = "/home/shafa/sg_comp/tmp/r69"
D = {}
for f in sorted(glob.glob(f"{OUT}/diag24_*.pt")): D.update(torch.load(f))
X = {x["id"]: x for x in load_dev()}; PH = collections.defaultdict(list)
for i in D: PH[X[i]["img"]].append(i)
C20 = {}
for f in glob.glob(f"{OUT}/diag20_real_*.json"): C20.update(json.load(open(f)))
iou = lambda c: c["tp"] / max(c["tp"] + c["fp"] + c["fn"], 1)
dens = lambda M, w: float((M * w).sum() / w.sum().clamp_min(1e-6))
corr = lambda a, b: float(np.corrcoef(a.numpy(), b.numpy())[0, 1])
rows = []
for p, ids in PH.items():
    if len(ids) < 2: continue
    area = {i: float(D[i]["t"].sum()) for i in ids}; big = max(ids, key=area.get)
    anyobj = torch.stack([D[i]["t"] for i in ids]).amax(0)
    for i in ids:
        d = D[i]; oth = [j for j in ids if j != i]; r = {"id": i, "cls": X[i]["name"], "small": area[i] / 4096 < 0.02,
             "iou": iou(C20[i]), "fail": iou(C20[i]) < 0.5}
        bgm = d["valid"] * (1 - d["other"]).clamp(0) * (1 - d["t"])
        for M in ("raw", "s", "R", "eos", "sot"):
            own = dens(d[M], d["t"]); od = {j: dens(d[M], D[j]["t"]) for j in oth}; w = max(od, key=od.get)
            r[M] = {"own": own, "oth": od[w], "bg": dens(d[M], bgm), "wrong": od[w] > own, "win": w, "winbig": w == big}
        r["c_raw_eos"] = corr(d["raw"], d["eos"]); r["c_raw_sot"] = corr(d["raw"], d["sot"])
        r["c_raw_others"] = float(np.mean([corr(d["raw"], D[j]["raw"]) for j in oth]))
        r["c_t_others"] = float(np.mean([corr(d["t"], D[j]["t"]) for j in oth]))
        r["c_eos_others"] = float(np.mean([corr(d["eos"], D[j]["eos"]) for j in oth]))
        # does another word's raw map fit my object better than my own? (the words are not discriminative)
        r["swap"] = max(dens(D[j]["raw"], d["t"]) for j in oth) > dens(d["raw"], d["t"])
        rows.append(r)
print(f"{len(rows)} items in {sum(len(v) > 1 for v in PH.values())} multi-object photos")
def show(name, R):
    if not R: return
    m = lambda f: np.mean([f(r) for r in R])
    print(f"{name:12s} n={len(R):4d} IoU {m(lambda r: r['iou']):.3f} | wrong raw {m(lambda r: r['raw']['wrong']):.2f} seed {m(lambda r: r['s']['wrong']):.2f} "
          f"R2 {m(lambda r: r['R']['wrong']):.2f} eos {m(lambda r: r['eos']['wrong']):.2f} | winner=largest {m(lambda r: r['raw']['winbig']):.2f} | "
          f"corr raw~other words {m(lambda r: r['c_raw_others']):.2f} (masks {m(lambda r: r['c_t_others']):.2f}) raw~eos {m(lambda r: r['c_raw_eos']):.2f} raw~sot {m(lambda r: r['c_raw_sot']):.2f} | "
          f"other word fits me better {m(lambda r: r['swap']):.2f}")
    print(f"{'':12s} density own/other/bg  raw {m(lambda r: r['raw']['own']):.2f}/{m(lambda r: r['raw']['oth']):.2f}/{m(lambda r: r['raw']['bg']):.2f}"
          f"  seed {m(lambda r: r['s']['own']):.2f}/{m(lambda r: r['s']['oth']):.2f}/{m(lambda r: r['s']['bg']):.2f}"
          f"  R2 {m(lambda r: r['R']['own']):.2f}/{m(lambda r: r['R']['oth']):.2f}/{m(lambda r: r['R']['bg']):.2f}")
show("all", rows); show("good", [r for r in rows if not r["fail"]]); show("fail", [r for r in rows if r["fail"]])
show("small", [r for r in rows if r["small"]]); show("not small", [r for r in rows if not r["small"]])
wr = [r for r in rows if r["s"]["wrong"]]
show("seed wrong", wr)
# within wrong seeds: the attractor - is it the same object that attracts every word in the photo?
same = []
for r in wr:
    ids = PH[X[r["id"]]["img"]]; wins = [x["s"]["win"] for x in rows if x["id"] in ids and x["id"] != r["s"]["win"] and x["s"]["wrong"]]
    same.append(len(ids) > 2 and len(set(wins)) == 1 and len(wins) > 1)
print(f"wrong seeds where >1 word in the photo is pulled to one same object: {np.mean(same):.2f} (photos with >2 objects)")
pairs = collections.Counter((r["cls"], X[r["s"]["win"]]["name"]) for r in wr)
print("most common (target -> attractor):", pairs.most_common(25))
att = collections.Counter(X[r["s"]["win"]]["name"] for r in wr); print("attractor classes:", att.most_common(15))
tg = collections.Counter(r["cls"] for r in wr); al = collections.Counter(r["cls"] for r in rows)
print("targets most often wrong (rate):", sorted(((round(tg[c] / al[c], 2), c, al[c]) for c in al if al[c] >= 5), reverse=True)[:15])
