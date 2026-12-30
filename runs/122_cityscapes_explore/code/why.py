"""Why Cityscapes merged mIoU is low. On a seg dir (all 18 words queried):
A ladder: paper metric (class given, present >= 1%, binary, class-macro) -> merged maps with oracle presence -> CLIP check -> keep all
B resolution ceiling: SegFormer truth block-majority at 64/32/16 then upsampled, merged mIoU vs truth
C size: binary IoU by area bin; per-class area and instance counts
D pseudo-truth confidence per class
E VOC val: item area distribution and classes per image (for comparison)"""
import json, sys, collections
from pathlib import Path
import numpy as np
from scipy import ndimage
sys.path.insert(0, "/home/shafa/sg_comp/tmp/cs")
import pres
from pres import load, scores, truth, WORDS, IDX, Acc

THINGS = set(pres.THINGS) | {"pole"}


def ladder(d):
    R, C = load(d); d = Path(d); rows = [r for r in R.values()]
    by = collections.defaultdict(list)
    for r in rows:
        if r["area"] >= 0.01:
            by[r["word"]].append(r["iou"])
    pc = {w: 100 * np.mean(v) for w, v in by.items()}
    print(f"A1 paper metric (class given & present, binary): class-macro {np.mean(list(pc.values())):.1f} over {len(pc)} classes | " + " ".join(f"{w}:{v:.0f}" for w, v in sorted(pc.items(), key=lambda x: -x[1])))
    big = [w for w in pc if w in ("road", "building", "tree", "sky", "car", "person", "bus", "truck", "train")]
    print(f"   same, VOC/COCO-type classes only ({','.join(big)}): {np.mean([pc[w] for w in big]):.1f}")
    for nm, rule in (("A2 merged, oracle presence", "oracle"), ("A3 merged, CLIP check", "check"), ("A4 merged, keep all", "all")):
        A = Acc()
        for f in sorted(x for x in d.glob("*_ours.npz") if not x.name.startswith("clip")):
            stem = f.name[:-9]; img = stem + ".png"; z = np.load(f); ws = [str(w) for w in z["words"]]; M = z["maps"].astype(np.float32)
            if rule == "oracle":
                keep = [i for i, w in enumerate(ws) if R[(img, w)]["area"] >= 0.01]; pres.MERGE = "stuffarea"
            elif rule == "check":
                sc = scores(R, C, img, ws, "fill+patch"); keep = [i for i, w in enumerate(ws) if sc[w] >= 0.2]; pres.MERGE = "stuffarea"
            else:
                keep = list(range(len(ws))); pres.MERGE = "things"
            A.add(pres.merge(M, ws, keep), truth(np.load(d / f"{stem}_sf.npz")["lab"]))
        m, pcm = A.res(); print(f"{nm}: {m:.1f} | " + " ".join(f"{w}:{100 * v:.0f}" for w, v in pcm.items()))


def ceiling(d):
    d = Path(d); T = [truth(np.load(f)["lab"]) for f in sorted(d.glob("*_sf.npz"))]
    for s in (64, 32, 16):
        A = Acc()
        for t in T:
            H = t.shape[0]; b = H // s; blk = t[:s * b, :s * b].reshape(s, b, s, b).transpose(0, 2, 1, 3).reshape(s, s, -1)
            lab = np.apply_along_axis(lambda v: np.bincount(v, minlength=256).argmax(), 2, blk).astype(np.uint8)
            A.add(np.kron(lab, np.ones((b, b), np.uint8)), t)
        m, pc = A.res(); print(f"B ceiling at {s}x{s}: {m:.1f} | " + " ".join(f"{w}:{100 * v:.0f}" for w, v in pc.items()))


def sizes(d):
    R, _ = load(d); d = Path(d); bins = [(0.01, 0.02), (0.02, 0.05), (0.05, 0.2), (0.2, 1.01)]; iou = collections.defaultdict(list)
    for r in R.values():
        for lo, hi in bins:
            if lo <= r["area"] < hi:
                iou[(lo, hi)].append(r["iou"])
    print("C binary IoU by class area: " + " | ".join(f"{lo:.0%}-{hi:.0%}: {100 * np.mean(v):.0f} (n={len(v)})" for (lo, hi), v in iou.items()))
    area = collections.defaultdict(list); inst = collections.defaultdict(list); ncls = []; conf = collections.defaultdict(list)
    for f in sorted(d.glob("*_sf.npz")):
        z = np.load(f); t = truth(z["lab"]); cf = z["conf"].astype(np.float32); present = 0
        for k, w in enumerate(WORDS):
            m = t == k; a = m.mean()
            if a >= 0.01:
                present += 1; area[w].append(a); conf[w].append(cf[m].mean())
                if w in THINGS:
                    lab, n = ndimage.label(m); sz = np.bincount(lab.ravel())[1:] / m.size; inst[w].append(((sz >= 0.001).sum(), np.median(sz[sz >= 0.001]) if (sz >= 0.001).any() else 0))
        ncls.append(present)
    print(f"C classes present (>=1%) per image: mean {np.mean(ncls):.1f}")
    for w in WORDS:
        if area[w]:
            s = f"   {w:14s} images {len(area[w]):3d} median area {100 * np.median(area[w]):5.1f}%  SegFormer conf {np.mean(conf[w]):.2f}"
            if inst[w]:
                s += f"  instances/img {np.mean([i[0] for i in inst[w]]):.1f} median instance {100 * np.median([i[1] for i in inst[w]]):.2f}%"
            print(s)
    allv = [a for v in area.values() for a in v]
    print(f"C item areas: median {100 * np.median(allv):.1f}%, share of items < 5%: {np.mean(np.array(allv) < 0.05):.0%}")


def voc():
    from PIL import Image
    root = Path("/home/shafa/sd-lora-attention-segmentation/datasets/voc2012/VOCdevkit/VOC2012")
    ids = (root / "ImageSets/Segmentation/val.txt").read_text().split(); allv = []; ncls = []; inst = []
    for i in ids:
        g = np.asarray(Image.open(root / f"SegmentationClass/{i}.png")); n = 0
        for k in range(1, 21):
            m = g == k; a = m.mean()
            if a >= 0.01:
                allv.append(a); n += 1; lab, c = ndimage.label(m); sz = np.bincount(lab.ravel())[1:] / m.size; inst.append((sz >= 0.001).sum())
        ncls.append(n)
    print(f"E VOC val: {len(ids)} images, classes per image {np.mean(ncls):.1f}, item median area {100 * np.median(allv):.1f}%, share < 5%: {np.mean(np.array(allv) < 0.05):.0%}, instances/item {np.mean(inst):.1f}")


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print(f"===== {d}")
        ladder(d); ceiling(d); sizes(d)
    voc()
