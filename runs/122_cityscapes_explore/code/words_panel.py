import sys, json, numpy as np
from pathlib import Path
from PIL import Image, ImageDraw
d, stem = Path(sys.argv[1]), sys.argv[2]
src = json.loads((d / "src.json").read_text())["images"]; img = np.asarray(Image.open(f"{src}/{stem}.png").convert("RGB"))
z = np.load(d / f"{stem}_ours.npz"); ws = [str(w) for w in z["words"]]; M = z["maps"].astype(np.float32)
rows = {r["word"]: r for r in json.loads((d / "rows.json").read_text()) if r["img"] == stem + ".png" and r["arm"] == "ours"}
tiles = []
for i, w in enumerate(ws):
    t = img.copy().astype(np.float32); m = M[i] >= 0.55; t[m] = 0.4 * t[m] + 0.6 * np.array([255, 0, 0]); t = Image.fromarray(t.astype(np.uint8)).resize((256, 256))
    r = rows[w]; ImageDraw.Draw(t).text((4, 4), f"{w} gt{100*r['area']:.0f}% iou{100*r['iou']:.0f} ret{r['gmean']/r['nmean']:.2f}", fill=(255, 255, 0))
    tiles.append(t)
c = 6; W = Image.new("RGB", (c * 256, ((len(tiles) + c - 1) // c) * 256))
for i, t in enumerate(tiles): W.paste(t, ((i % c) * 256, (i // c) * 256))
W.save(d / f"{stem}_words.jpg", quality=85)
