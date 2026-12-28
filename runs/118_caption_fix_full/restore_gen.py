import numpy as np, os
from pathlib import Path
for s in ("voc", "coco"):
    src = Path(f"/home/shafa/sg_comp/jc_d114/cap_gen_{s}"); dst = Path(f"/home/shafa/sg_comp/jc_d166/cap_gen_{s}"); dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in sorted(src.glob("*.npz")):
        if ".tmp" in f.name: continue
        z = np.load(f); o = dst / f.name
        if not o.exists():
            np.savez(dst / (f.stem + ".tmp.npz"), cls=z["cls"], image=z["image"], truth=z["truth"], half=z["half"], wi=z["wi"]); os.replace(dst / (f.stem + ".tmp.npz"), o)
        n += 1
    print(s, n, z["image"].shape, z["image"].dtype, z["truth"].shape)
