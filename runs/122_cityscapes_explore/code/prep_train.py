"""1000 Cityscapes train frames, top 80 % of the frame (drops the ego-car bonnet), centre square, 512 px; Florence-2 captions."""
import json, os
from pathlib import Path
import numpy as np
from PIL import Image
ROOT = Path("/home/shafa/sd-lora-attention-segmentation"); out = Path("/home/shafa/sg_comp/tmp/cs/cs_train"); (out / "images").mkdir(parents=True, exist_ok=True)
M = [json.loads(l) for l in open(ROOT / "datasets/cityscapes_cropped/metadata.jsonl")]
M = [m for m in M if "/train/" in m["original_file"]]
rng = np.random.default_rng(0); sel = [M[i] for i in rng.permutation(len(M))[:1000]]
with open(out / "metadata.jsonl", "w") as f:
    for k, m in enumerate(sel):
        im = Image.open(ROOT / "datasets" / m["original_file"].lstrip("./")).convert("RGB"); W, H = im.size
        h = int(0.8 * H); x0 = (W - h) // 2
        im.crop((x0, 0, x0 + h, h)).resize((512, 512), Image.BICUBIC).save(out / "images" / f"{k:04d}.jpg", quality=95)
        f.write(json.dumps({"file_name": f"images/{k:04d}.jpg", "text": m["text"]}) + "\n")
print(len(sel), "images")
