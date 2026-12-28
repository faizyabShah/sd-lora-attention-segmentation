# reference-photo purity under label-free caption rules (labels used only to measure purity)
import sys, json, random
sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/scripts")
from collections import defaultdict
import numpy as np
import jc_ov42 as O, jc_sd93 as S93; C40 = O.C40
CLS80 = O.CLS80; D30, H30 = S93.split30()
fit40 = {int(r["img"]) for r in json.loads((C40.WORK / "items_train.json").read_text())}
caps = defaultdict(list)
for x in json.loads((O.COCO / "annotations/captions_train2017.json").read_text())["annotations"]:
    caps[x["image_id"]].append(x["caption"])
ins = json.loads((O.COCO / "annotations/instances_train2017.json").read_text()); cat = {c["id"]: O.C2V.get(c["name"], c["name"]) for c in ins["categories"]}
lab = defaultdict(set)
for a in ins["annotations"]:
    lab[a["image_id"]].add(cat[a["category_id"]])
cnt = {i: [sum(O.mentions(s, c) for s in cs) for c in CLS80] for i, cs in sorted(caps.items()) if i not in fit40}
grp = lambda c: "held" if c in H30 else ("dev30" if c in D30 else "voc")
for k_min in (1, 2, 3):
    rng = random.Random(42); used = set(); pos = {}
    pools = {c: sorted(i for i, m in cnt.items() if m[k] >= k_min) for k, c in enumerate(CLS80)}
    for c in sorted(CLS80, key=lambda c: (len(pools[c]), c)):
        pool = [i for i in pools[c] if i not in used]; rng.shuffle(pool); pos[c] = pool[:20]; used.update(pos[c])
    pur = {c: np.mean([c in lab[i] for i in pos[c]]) for c in CLS80}
    bad = sorted(CLS80, key=lambda c: pur[c])[:10]
    print(f">= {k_min} captions: mean purity {np.mean(list(pur.values())):.3f}; by group " +
          " ".join(f"{g} {np.mean([pur[c] for c in CLS80 if grp(c) == g]):.3f}" for g in ("voc", "dev30", "held")) +
          f"; words <0.75: {sum(v < 0.75 for v in pur.values())}; min pool {min(len(pools[c]) for c in CLS80)}; worst: " +
          ", ".join(f"{c} {pur[c]:.2f}" for c in bad), flush=True)
