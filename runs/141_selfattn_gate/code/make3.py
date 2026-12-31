"""Context dev sets from Pascal Context TRAIN images (val untouched): seed-2026 shuffle; primary = class area >= 1% (run 44 rule).
dev = [0:200], conf = [200:400], conf2 = [400:600]; run 141 adds conf3 = [600:800] (new key only)."""
import json, random, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/scripts")
from jc_real44 import CTX59
ROOT = Path("/home/shafa/sd-lora-attention-segmentation"); SEG = ROOT / "datasets/pascal_context/SegmentationClass"
val = {x["img"] for x in json.load(open("/home/shafa/sg_comp/jc_real44/items.json"))["context"]}
ids = sorted(p.stem for p in SEG.glob("*.png") if p.stem not in val); random.Random(2026).shuffle(ids)
out = {}
for nm, sl in (("conf3", ids[600:800]),):
    L = []
    for i in sl:
        g = np.asarray(Image.open(SEG / f"{i}.png")); n = g.size
        cls = [CTX59[k - 1] for k in range(1, 60) if (g == k).sum() / n >= 0.01]
        if cls and (ROOT / f"datasets/voc2012/VOCdevkit/VOC2012/JPEGImages/{i}.jpg").exists():
            L.append({"img": i, "path": f"datasets/voc2012/VOCdevkit/VOC2012/JPEGImages/{i}.jpg", "cls": cls})
    out[nm] = L; print(nm, len(L), "images, mean classes", round(np.mean([len(x["cls"]) for x in L]), 2))
print("train pool", len(ids))
S = json.load(open("/home/shafa/sg_comp/tmp/cs/ctxdev/sets.json")); assert "conf3" not in S; S.update(out)
json.dump(S, open("/home/shafa/sg_comp/tmp/cs/ctxdev/sets.json", "w"), indent=0)
