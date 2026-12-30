import sys
from PIL import Image
out, ims = sys.argv[1], [Image.open(x).convert("RGB") for x in sys.argv[2:]]
n = len(ims); c = 2 if n > 1 else 1; r = (n + c - 1) // c; w, h = ims[0].size
W = Image.new("RGB", (c * w, r * h), "white")
for i, im in enumerate(ims): W.paste(im.resize((w, h)), ((i % c) * w, (i // c) * h))
W.save(out, quality=90)
