"""image | SegFormer | NEGATE before (prompt words, keep all) | NEGATE + presence check (all 18 words); first image per prompt, seeds 300/301"""
import sys, json
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, "/home/shafa/sg_comp/tmp/cs")
import pres
from pres import load, scores, truth, WORDS, IDX
from seg import PAL, CSW
d = Path("/home/shafa/sg_comp/tmp/cs/s_lconf"); src = Path(json.loads((d / "src.json").read_text())["images"]); R, C = load(d)
P = np.zeros((256, 3), np.uint8)
for w in WORDS: P[IDX[w]] = PAL[CSW[w][0]]
def maps(img, mode, rule):
    stem = img[:-4]; z = np.load(d / f"{stem}_ours.npz"); ws = [str(w) for w in z["words"]]; M = z["maps"].astype(np.float32)
    sel = [i for i, w in enumerate(ws) if mode == "all" or R[(img, w)].get("listed")]
    if rule == "base": pres.MERGE = "things"; keep = sel
    else: pres.MERGE = "stuffarea"; sc = scores(R, C, img, [ws[i] for i in sel], "fill+patch"); keep = [i for i in sel if sc[ws[i]] >= 0.2]
    return pres.merge(M, ws, keep)
items = [f"-home-shafa-sg_comp-tmp-cs-lora_light_final_0.7__p{i}__s{s}.png" for s, ps in ((300, range(1, 9)), (301, (1, 5, 6, 7))) for i in ps]
try: F = ImageFont.truetype("DejaVuSans.ttf", 22); Fs = ImageFont.truetype("DejaVuSans.ttf", 17)
except Exception: F = Fs = ImageFont.load_default()
t = 320; head = 50; cols = ["Generated image", "Pseudo ground truth (SegFormer)", "Ours before (prompt words)", "Ours + presence check (all 18)"]
names = ["road","sidewalk","building","wall","fence","pole","traffic light","traffic sign","vegetation","terrain","sky","person","rider","car","truck","bus","train","motorcycle","bicycle"]
def page(its, out):
    W = Image.new("RGB", (4 * t + 30, head + len(its) * (t + 6) + 150), "white"); dr = ImageDraw.Draw(W)
    for c, n in enumerate(cols):
        w = dr.textlength(n, font=F); dr.text((c * (t + 10) + (t - w) / 2, 12), n, fill="black", font=F)
    for r, img in enumerate(its):
        im = np.asarray(Image.open(src / img).convert("RGB")); lab = np.load(d / f"{img[:-4]}_sf.npz")["lab"]
        tiles = [im, PAL[lab], P[maps(img, "listed", "base")], P[maps(img, "all", "check")]]
        for c, x in enumerate(tiles): W.paste(Image.fromarray(x).resize((t, t)), (c * (t + 10), head + r * (t + 6)))
    x = 0; y = head + len(its) * (t + 6) + 10
    for i, n in enumerate(names + ["no label"]):
        if x + 200 > 4 * t + 30: x = 0; y += 30
        col = tuple(int(v) for v in PAL[i]) if i < 19 else (0, 0, 0)
        dr.rectangle((x, y, x + 22, y + 22), fill=col, outline="gray"); dr.text((x + 28, y), n, fill="black", font=Fs); x += 205
    W.save(out, quality=88)
o = "/home/shafa/sd-lora-attention-segmentation/runs/122_cityscapes_explore/fig/"
page(items[:6], o + "presence_check_1.jpg"); page(items[6:], o + "presence_check_2.jpg"); print("ok")
