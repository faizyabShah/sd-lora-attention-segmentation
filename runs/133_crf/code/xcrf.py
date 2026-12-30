"""Run 133 (exploratory): multi-class DenseCRF on the final maps (background class + listed classes).
usage (env iseg): python xcrf.py <dir> <variant> [cfgs]  -> 21-class mIoU without / with CRF settings."""
import sys, random
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
import pydensecrf.densecrf as dcrf
from pydensecrf.utils import unary_from_softmax
VOC = Path("/home/shafa/sd-lora-attention-segmentation/datasets/voc2012/VOCdevkit/VOC2012")
DIR, VAR = Path(sys.argv[1]), sys.argv[2]
CFGS = {"none": None, "c1": (1.0, 3, 3, 60, 10, 5), "c2": (1.0, 3, 3, 80, 13, 10), "c3": (0.5, 3, 3, 60, 10, 5),
        "c4": (2.0, 3, 3, 60, 10, 5), "c5": (1.0, 3, 3, 40, 8, 4)}          # (temperature, gauss sxy, gauss w, bilat sxy, srgb, bilat w)


def mm(x):
    return (x - x.min()) / max(x.max() - x.min(), 1e-12)


def one(f):
    z = np.load(f); cls = z["cls"]; gt = np.asarray(Image.open(VOC / f"SegmentationClass/{f.stem}.png")); H, W = gt.shape; v = gt != 255
    img = np.array(np.asarray(Image.open(VOC / f"JPEGImages/{f.stem}.jpg").convert("RGB")))
    up = lambda m: mm(cv2.resize(mm(m.astype(np.float32).reshape(64, 64)), (W, H), interpolation=cv2.INTER_LINEAR))
    M = np.stack([up(z["_bg_" + VAR][0])] + [up(m) for m in z[VAR]]); idx = np.concatenate([[0], cls + 1]); out = {}
    for name, cfg in CFGS.items():
        if cfg is None:
            lab = M.argmax(0)
        else:
            T, gs, gw, bs, br, bw = cfg
            e = np.exp((M - M.max(0, keepdims=True)) / (0.1 * T)); P = e / e.sum(0, keepdims=True)
            d = dcrf.DenseCRF2D(W, H, len(M)); d.setUnaryEnergy(unary_from_softmax(P.astype(np.float32)))
            d.addPairwiseGaussian(sxy=gs, compat=gw); d.addPairwiseBilateral(sxy=bs, srgb=br, rgbim=img, compat=bw)
            lab = np.argmax(np.array(d.inference(10)).reshape(len(M), H, W), 0)
        L = idx[lab]; I = np.zeros(21); U = np.zeros(21)
        for c in range(21):
            p = (L == c) & v; t = gt == c; I[c] = (p & t).sum(); U[c] = (p | t).sum()
        out[name] = (I, U)
    return out


if __name__ == "__main__":
    files = sorted(DIR.glob("*.npz"))
    with Pool(32) as p:
        R = p.map(one, files, chunksize=4)
    for k in R[0]:
        I = sum(r[k][0] for r in R); U = sum(r[k][1] for r in R)
        print(f"{DIR.name} {VAR} crf={k:5s} mIoU {100 * np.mean(I / np.maximum(U, 1)):5.1f}", flush=True)
    if len(sys.argv) > 3:                                               # paired bootstrap of the named cfg vs none
        k = sys.argv[3]; rng = np.random.default_rng(0); n = len(files)
        IA = np.stack([r[k][0] for r in R]); UA = np.stack([r[k][1] for r in R]); IB = np.stack([r["none"][0] for r in R]); UB = np.stack([r["none"][1] for r in R])
        m = lambda I, U: 100 * np.mean(I / np.maximum(U, 1)); bs = []
        for _ in range(2000):
            j = rng.integers(0, n, n); bs.append(m(IA[j].sum(0), UA[j].sum(0)) - m(IB[j].sum(0), UB[j].sum(0)))
        print(f"  {k} − none: {m(IA.sum(0), UA.sum(0)) - m(IB.sum(0), UB.sum(0)):+.1f} [{np.percentile(bs, 2.5):+.1f}, {np.percentile(bs, 97.5):+.1f}]")
