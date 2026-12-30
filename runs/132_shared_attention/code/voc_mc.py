"""VOC train dev (100 random images, seed 2026): NEGATE (run 118 method, run 117 reference photos) map for ALL 20 VOC classes per
photo, gated ('ours') and ungated ('n'). Saves <out>/<id>_<arm>.npz (maps [20, H, W] fp16, words) and <id>_gt.npz.
Ground truth is saved for scoring only; the method never reads it."""
import argparse, json, random, sys, time
from pathlib import Path
import numpy as np
ROOT = Path("/home/shafa/sd-lora-attention-segmentation"); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
VOC = ROOT / "datasets/voc2012/VOCdevkit/VOC2012"


def ids100(which=None):
    """dev: first 100 of the seed-2026 shuffle; conf: the next 100 (disjoint)."""
    import os
    which = which or os.environ.get("VOCSET", "dev")
    ids = (VOC / "ImageSets/Segmentation/train.txt").read_text().split(); random.Random(2026).shuffle(ids)
    return sorted({"dev": ids[:100], "conf": ids[100:200], "conf2": ids[200:300], "dev200": ids[:200], "conf3": ids[300:400], "pool": ids[100:400], "dev3": ids[400:600], "conf4": ids[600:700], "conf5": ids[700:900]}[which])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--shard", default="0/1"); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); i, n = map(int, a.shard.split("/"))
    import torch
    import jc_d118 as D18
    D, S93 = D18.D, D18.S93
    import jc_realvoc as R, jc_ours44 as O44, jc_score44 as S44
    from jc_real44 import VOC20
    from jc_d166 import guided
    from PIL import Image
    pipe, rec = S93.backbone(D.BB); fits = D.Fits114(); Wm = R.word_map(); st = S44.st
    KW = {c: O44.keyword("voc", c, Wm) for c in VOC20}
    (out / "classes.json").write_text(json.dumps({"classes": VOC20, "keys": KW}))
    for k, iid in enumerate(ids100()):
        if k % n != i or (out / f"{iid}_ours.npz").exists():
            continue
        t0 = time.perf_counter(); img = np.asarray(Image.open(VOC / f"JPEGImages/{iid}.jpg").convert("RGB")); H, W = img.shape[:2]
        gt = np.asarray(Image.open(VOC / f"SegmentationClass/{iid}.png")); np.savez_compressed(out / f"{iid}_gt.npz", gt=gt)
        maps = {"n": [], "ours": []}
        for c in VOC20:
            key, word = KW[c]; res = D.compute(pipe, rec, fits, img, key, word, ("n", "ours"))
            for arm in maps:
                v = st.up(st.mm(res[arm]["R2"].float().cpu().numpy().reshape(64, 64)), (H, W)); maps[arm].append(guided(v, img))
        for arm, v in maps.items():
            np.savez_compressed(out / f"{iid}_{arm}.npz", maps=np.stack(v).astype(np.float16), words=np.array(VOC20))
        print(iid, f"{time.perf_counter() - t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
