"""COCO dev sets from train2017 (val untouched): seed-2026 shuffle of train images with annotations, excluding every
reference / fit photo (run 117 reference photos, run 135 confuser photos). GT label map: classes painted in annotation
order (as run 131's scorer), crowd-only pixels ignored. primary = area >= 1%. coco_dev = 200, coco_conf = next 200, coco_conf2 = next 200; run 141 adds coco_conf3 = next 200 (replays the earlier sets' order, writes only the new set)."""
import json, random, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation"); sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/scripts")
import jc_ov42 as O, jc_coco40 as C40
D = Path("/home/shafa/sg_comp/tmp/cs/ctxdev"); (D / "coco").mkdir(exist_ok=True)
CL = json.load(open("/home/shafa/sg_comp/jc_real44/items.json"))["classes"]["coco"]
d = json.loads((O.COCO / "annotations/instances_train2017.json").read_text())
cat = {c["id"]: O.C2V.get(c["name"], c["name"]) for c in d["categories"]}; imgs = {i["id"]: i for i in d["images"]}
by = defaultdict(list)
for an in d["annotations"]:
    by[an["image_id"]].append(an)
excl = {int(x["img"]) for x in json.loads(Path("/home/shafa/sg_comp/jc_ref117/jobs.json").read_text())}
excl |= {int(p["img"]) for w in json.loads((Path("/home/shafa/sg_comp/tmp/cs/cf/pick.json")).read_text()).values() for p in w["photos"]}
ids = sorted(i for i in by if i not in excl); random.Random(2026).shuffle(ids)
sets = {"coco_dev": [], "coco_conf": [], "coco_conf2": [], "coco_conf3": []}; it = iter(ids)
for nm in sets:
    while len(sets[nm]) < 200:
        i = next(it); im = imgs[i]; h, w = im["height"], im["width"]
        g = np.zeros((h, w), np.int64); crowd = np.zeros((h, w), bool); obj = np.zeros((h, w), bool)
        for an in by[i]:
            m = C40.rasterize(an["segmentation"], h, w)
            if an["iscrowd"]:
                crowd |= m
            else:
                g[m] = CL.index(cat[an["category_id"]]) + 1; obj |= m
        cls = [CL[k - 1] for k in range(1, 81) if (g == k).mean() >= 0.01]
        if not cls:
            continue
        if nm == "coco_conf3":
            np.savez_compressed(D / "coco" / f"{i:012d}.npz", g=g, valid=~(crowd & ~obj))
        sets[nm].append({"img": f"{i:012d}", "path": f"datasets/coco2017/train2017/{im['file_name']}", "cls": cls})
    print(nm, len(sets[nm]), "mean classes", round(np.mean([len(x["cls"]) for x in sets[nm]]), 2), flush=True)
S = json.load(open(D / "sets.json"))
for k in ("coco_dev", "coco_conf", "coco_conf2"):
    assert [x["img"] for x in S[k]] == [x["img"] for x in sets[k]], k               # replay matches the earlier sets
assert "coco_conf3" not in S; S["coco_conf3"] = sets["coco_conf3"]; json.dump(S, open(D / "sets.json", "w"), indent=0)
