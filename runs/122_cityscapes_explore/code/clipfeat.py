"""Presence features for each (image, queried word): CLIP (image-text only, no mask/box supervision) logits over the 18
Cityscapes class names for crops of the word's gated mask. Writes clip.npz in the seg dir. Label-free; SegFormer not used."""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/shafa/sg_comp/tmp/cs")
from seg import CSW

NAMES = {"road": "road", "sidewalk": "sidewalk", "building": "building", "wall": "wall", "fence": "fence", "traffic light": "traffic light",
         "sign": "traffic sign", "tree": "tree", "grass": "grass", "sky": "sky", "person": "person", "car": "car", "truck": "truck",
         "bus": "bus", "train": "train", "motorbike": "motorcycle", "bicycle": "bicycle", "pole": "pole"}
WORDS = list(CSW)
TEMPL = ["a photo of a {}.", "a cropped photo of a {}.", "a photo of a {} in a city street."]


def crops(img, m):
    """mask crop (outside mask grey) and plain box crop, padded square around the mask's bounding box"""
    ys, xs = np.nonzero(m); H, W = m.shape
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    s = int(max(y1 - y0, x1 - x0) * 1.1) + 8; cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    Y0, X0 = max(cy - s // 2, 0), max(cx - s // 2, 0); Y1, X1 = min(Y0 + s, H), min(X0 + s, W)
    box = img[Y0:Y1, X0:X1]; mk = img.copy(); mk[~m] = 128; mk = mk[Y0:Y1, X0:X1]
    return mk, box


def fill_crop(img, m):
    """bbox crop with outside-mask pixels set to the mask's mean colour (no silhouette)"""
    mk, _ = crops(img, m); ys, xs = np.nonzero(m); H, W = m.shape
    full = img.copy(); full[~m] = img[m].mean(0).astype(np.uint8)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    s = int(max(y1 - y0, x1 - x0) * 1.1) + 8; cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    Y0, X0 = max(cy - s // 2, 0), max(cx - s // 2, 0); Y1, X1 = min(Y0 + s, H), min(X0 + s, W)
    return full[Y0:Y1, X0:X1]


def patches(img, m, k=4, rng=None):
    """up to k square patches (side 96 or 64 px) with >= 90% of pixels inside the mask"""
    from scipy import ndimage
    rng = rng or np.random.default_rng(0); out = []
    for s in (96, 64):
        frac = ndimage.uniform_filter(m.astype(np.float32), s)
        ys, xs = np.nonzero(frac >= 0.9)
        ok = (ys >= s // 2) & (ys < m.shape[0] - s // 2) & (xs >= s // 2) & (xs < m.shape[1] - s // 2); ys, xs = ys[ok], xs[ok]
        if len(ys):
            for j in rng.choice(len(ys), min(k, len(ys)), replace=False):
                y, x = ys[j], xs[j]; out.append(img[y - s // 2:y + s // 2, x - s // 2:x + s // 2])
            return out
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--thr", type=float, default=0.55)
    ap.add_argument("--model", default="openai/clip-vit-large-patch14"); ap.add_argument("--arm", default="ours"); a = ap.parse_args(); d = Path(a.dir)
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    M = CLIPModel.from_pretrained(a.model).to(dev).eval(); P = CLIPProcessor.from_pretrained(a.model)
    with torch.no_grad():
        T = []
        for w in WORDS:
            t = P(text=[tp.format(NAMES[w]) for tp in TEMPL], return_tensors="pt", padding=True).to(dev)
            e = M.get_text_features(**t); e = e / e.norm(dim=-1, keepdim=True); e = e.mean(0); T.append(e / e.norm())
        T = torch.stack(T)
    def enc(ims):
        with torch.no_grad():
            x = P(images=[Image.fromarray(i) for i in ims], return_tensors="pt").to(dev)
            e = M.get_image_features(**x); e = e / e.norm(dim=-1, keepdim=True)
            return (100 * e @ T.T).cpu().numpy()
    src = Path(json.loads((d / "src.json").read_text())["images"]); out = {}
    for f in sorted(d.glob(f"*_{a.arm}.npz")):
        stem = f.name[:-len(f"_{a.arm}.npz")]; z = np.load(f); ws = [str(w) for w in z["words"]]; Mp = z["maps"].astype(np.float32)
        img = np.asarray(Image.open(src / f"{stem}.png").convert("RGB"))
        ims, keys = [img], [("__image__", "full")]
        for i, w in enumerate(ws):
            m = Mp[i] >= a.thr
            if m.sum() < 16:
                continue
            mk, box = crops(img, m); ims += [mk, box, fill_crop(img, m)]; keys += [(w, "mask"), (w, "box"), (w, "fill")]
            for j, pt in enumerate(patches(img, m)):
                ims.append(pt); keys.append((w, f"patch{j}"))
        L = enc(ims)
        pl = {}
        for (w, kind), l in zip(keys, L):
            if kind.startswith("patch"):
                pl.setdefault(w, []).append(l)
            else:
                out[f"{stem}.png|{w}|{kind}"] = l
        for w, v in pl.items():
            out[f"{stem}.png|{w}|patch"] = np.mean(v, 0)
        print(stem, len(ws), flush=True)
    np.savez_compressed(d / ("clip.npz" if a.arm == "ours" else f"clip_{a.arm}.npz"), keys=np.array(list(out)), logits=np.stack(list(out.values())).astype(np.float32), words=np.array(WORDS))

if __name__ == "__main__":
    main()
