"""voc100: raw (pre min-max) cross-attention seeds per class, ungated and gated, from the method's own compute (same pass).
-> <dir>/<id>_raw.npz: n [20, 64, 64], g [20, 64, 64] float32."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path("/home/shafa/sd-lora-attention-segmentation"); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
VOC = ROOT / "datasets/voc2012/VOCdevkit/VOC2012"
def main(d, shard):
    d = Path(d); i, n = map(int, shard.split("/"))
    import jc_d118 as D18
    D, S93 = D18.D, D18.S93; S92 = D.S92
    from PIL import Image
    cls = json.loads((d / "classes.json").read_text()); C20, KW = cls["classes"], cls["keys"]
    pipe, rec = S93.backbone(D.BB); fits = D.Fits114(); REC = []; _mm = S92.mm
    def mm_rec(x):
        REC.append(x.detach().float().cpu().numpy().copy()); return _mm(x)
    S92.mm = mm_rec
    for k_, f in enumerate(sorted(d.glob("*_ours.npz"))):
        iid = f.name[:-9]; o = d / f"{iid}_raw.npz"
        if k_ % n != i or o.exists():
            continue
        img = np.asarray(Image.open(VOC / f"JPEGImages/{iid}.jpg").convert("RGB")); N, G = [], []
        for c in C20:
            key, word = KW[c]; REC.clear(); D.compute(pipe, rec, fits, img, key, word, ("n", "ours"))
            N.append(REC[0].reshape(64, 64)); G.append(REC[1].reshape(64, 64))
        np.savez_compressed(o, n=np.stack(N), g=np.stack(G)); print(iid, flush=True)
if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
