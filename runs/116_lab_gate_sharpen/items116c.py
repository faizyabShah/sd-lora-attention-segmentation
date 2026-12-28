# fresh confirmation items for lab 116 (COCO train; VOC/Context train from lab113vtall/lab113ct, image-disjoint from dev94)
import sys, json, random
sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/scripts")
from collections import defaultdict
from pathlib import Path
import jc_sd94 as S4, jc_sd93 as S93, jc_sd92 as S92, jc_lab54 as L, jc_ov42 as O
W = Path("/home/shafa/sg_comp/lab116c"); md = W / "masks"; md.mkdir(parents=True, exist_ok=True)
D30, H30 = S93.split30(); ex = L.excluded(); taken = set()
for p in ("dev", "conf", "conf2", "conf3", "conf4"):
    taken |= {x["img"].split(":", 1)[1] for x in json.loads((L.W / p / "items.json").read_text())}
for f in ("/home/shafa/sg_comp/jc_lab76/dev76/items.json", "/home/shafa/sg_comp/jc_sd92/dev92/items.json", "/home/shafa/sg_comp/jc_sd93/dev93/items.json",
          "/home/shafa/sg_comp/jc_sd94/dev94/items.json", "/home/shafa/sg_comp/lab113vtall/items.json", "/home/shafa/sg_comp/lab113ct/items.json"):
    taken |= {x["img"].split(":", 1)[1] for x in json.loads(Path(f).read_text())}
prof = {int(x["img"]) for x in json.loads((S92.W90 / "jobs.json").read_text())}
d = json.loads((O.COCO / "annotations/instances_train2017.json").read_text())
cat = {c["id"]: O.C2V.get(c["name"], c["name"]) for c in d["categories"]}; imgs = {i["id"]: i for i in d["images"]}
by = defaultdict(list)
for an in d["annotations"]:
    by[an["image_id"]].append((cat[an["category_id"]], an))
keep = {"coco": lambda nm: nm in O.SEEN, "coco60d": lambda nm: nm in D30}
NPH = {"coco": 150, "coco60d": 250}
pool = sorted(by); random.Random(116).shuffle(pool); n = {"coco": 0, "coco60d": 0}; k = 0; X = []
while n["coco"] < NPH["coco"] or n["coco60d"] < NPH["coco60d"]:
    i = pool[k]; k += 1
    if i in ex["coco"] or i in prof or str(i) in taken:
        continue
    names = {c for c, _ in by[i]}
    col = "coco60d" if (names & set(D30)) and n["coco60d"] < NPH["coco60d"] else "coco"
    if col == "coco" and n["coco"] >= NPH["coco"]:
        continue
    Lx = [dict(x, col=col) for x in L.coco_items(i, imgs[i], by[i], md, O.C40, O.C2V, O.CLS80) if keep[col](x["name"])]
    if Lx:
        X += Lx; n[col] += 1; taken.add(str(i))
assert not any(x["name"] in H30 for x in X)
# VOC / Context train from lab113 sets (masks already there; copy paths)
for w in ("lab113vtall", "lab113ct"):
    for x in json.loads(Path(f"/home/shafa/sg_comp/{w}/items.json").read_text()):
        if x["col"] == "context" and x["name"] in H30: continue
        X.append(dict(x, maskdir=f"/home/shafa/sg_comp/{w}/masks"))
(W / "items.json").write_text(json.dumps(X, indent=0))
from collections import Counter
print(Counter(x["col"] for x in X), "pool scanned", k)
