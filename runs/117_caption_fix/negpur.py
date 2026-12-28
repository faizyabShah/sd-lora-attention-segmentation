# negatives (caption says absent) that actually contain the object, by label; current rule (>=1 caption = present) vs >=2
import sys, json, random
sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/scripts")
from collections import defaultdict
import numpy as np
import jc_ov42 as O
CLS80 = O.CLS80; fit40 = {int(r["img"]) for r in json.loads((O.C40.WORK / "items_train.json").read_text())}
caps = defaultdict(list)
for x in json.loads((O.COCO / "annotations/captions_train2017.json").read_text())["annotations"]:
    caps[x["image_id"]].append(x["caption"])
ins = json.loads((O.COCO / "annotations/instances_train2017.json").read_text()); cat = {c["id"]: O.C2V.get(c["name"], c["name"]) for c in ins["categories"]}
lab = defaultdict(set); area = defaultdict(float)
for a in ins["annotations"]:
    lab[a["image_id"]].add(cat[a["category_id"]])
cnt = {i: [sum(O.mentions(s, c) for s in cs) for c in CLS80] for i, cs in sorted(caps.items()) if i not in fit40}
for k_min in (1, 2):
    rng = random.Random(42); used = set(); pos = {}
    pools = {c: sorted(i for i, m in cnt.items() if m[k] >= k_min) for k, c in enumerate(CLS80)}
    for c in sorted(CLS80, key=lambda c: (len(pools[c]), c)):
        pool = [i for i in pools[c] if i not in used]; rng.shuffle(pool); pos[c] = pool[:20]; used.update(pos[c])
    pool = sorted({i for c in CLS80 for i in pos[c]})
    con = {}
    for k, c in enumerate(CLS80):
        cand = [i for i in pool if cnt[i][k] == 0]
        pick = random.Random(42 + k).sample(cand, min(480, len(cand))); con[c] = np.mean([c in lab[i] for i in pick])
    w = sorted(CLS80, key=lambda c: -con[c])[:10]
    print(f"positives >= {k_min}: negatives containing the object: mean {100*np.mean(list(con.values())):.1f}%; worst " + ", ".join(f"{c} {100*con[c]:.0f}%" for c in w), flush=True)
