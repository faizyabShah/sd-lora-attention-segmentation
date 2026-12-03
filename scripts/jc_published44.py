#!/usr/bin/env python3
"""Sanity check (env trdp, CPU): run 44's saved label maps scored with the papers' own metric, multi-class mIoU including
background (VOC21, Context60, COCO-Object 81), over the photos run 44 ran (photos with >= 1 primary item). Compared with
each paper's published number. Descriptive only; nothing in run 44 or the paper changes.

COCO-Object ground truth is assembled from run 42's per-(photo, class) instance masks (all classes on the photo; crowd
regions ignored; overlaps: the last class written wins), an approximation of the standard conversion.
"""
from __future__ import annotations

import json, sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import jc_score44 as S44  # noqa: E402
from jc_real44 import WORK, VOC20, CTX59  # noqa: E402
from jc_names44 import to_canon, canon_sets  # noqa: E402
import jc_ov42 as O  # noqa: E402

PUB = {"sclip": (59.1, 30.4, 30.5), "clearclip": (51.8, 32.6, 33.0), "naclip": (64.1, 35.0, 36.2), "proxyclip": (61.3, 35.3, 37.5),
       "nerve": (69.7, 37.7, 43.3), "ovdiff": (66.3, 29.7, 34.6), "iseg": (68.2, 30.9, 38.4)}
SETS = ("voc", "context", "coco")
CAN = {"voc": list(VOC20), "context": list(CTX59), "coco": list(O.CLS80)}


def lut(lines, s):
    """Method label -> ground-truth index (0 = background); lines are foreground lines, method label i+1 = lines[i]."""
    c = canon_sets()[s]; L = np.zeros(256, np.int64)
    for i, l in enumerate(lines):
        k = to_canon(l, s, c); assert k is not None, (s, l); L[i + 1] = CAN[s].index(k) + 1
    return L


def gt(s, img, items):
    from PIL import Image
    if s in ("voc", "context"):
        return np.asarray(Image.open((S44.VOC_SEG if s == "voc" else S44.CTX_SEG) / f"{img}.png")).astype(np.int64)
    g = None
    for x in items:
        z = np.load(O.WORK / "masks" / f"{x['id'][len('coco_'):]}.npz")
        if g is None:
            g = np.zeros(z["truth"].shape, np.int64); ign = np.zeros(z["truth"].shape, bool)
        g[z["truth"]] = CAN["coco"].index(x["cls"]) + 1; ign |= z["ignore"]
    g[ign & (g == 0)] = 255
    return g


def pred(m, s, img, hw, ovi):
    import torch
    key12 = f"{int(img):012d}" if s == "coco" else img
    if m in ("sclip", "clearclip", "naclip", "proxyclip"):
        return np.load(WORK / f"clip_{m}" / s / f"{img}.npz")["pred"]
    if m == "nerve":
        return np.load(WORK / "nerve" / s / f"{img}.npz")["label"]
    if m == "iseg":
        return np.load(WORK / "iseg" / s / f"{key12}.npz")["label"]
    p = torch.load(WORK / "ovdiff" / "pred" / f"{s}44" / f"{ovi:0>5d}.pt", map_location="cpu")["preds"].numpy()
    if p.shape != tuple(hw):
        p = p[(np.arange(hw[0]) * p.shape[0]) // hw[0]][:, (np.arange(hw[1]) * p.shape[1]) // hw[1]]
    return p


def one(job):
    s, img, items, L, ovi = job; n = len(CAN[s]) + 1
    g = gt(s, img, items); v = g != 255; out = {}
    for m, lu in L.items():
        if m == "ovdiff" and ovi is None:
            continue
        try:
            p = pred(m, s, img, g.shape, ovi)
        except FileNotFoundError:
            continue
        p = lu[p.astype(np.int64)]
        out[m] = np.bincount(n * g[v] + p[v], minlength=n * n).reshape(n, n)
    return s, out


def main():
    X = json.loads((WORK / "items.json").read_text()); jobs = []
    for s in SETS:
        T = S44.names_tables(s); L = {m: lut(T[m], s) for m in PUB if m in T}
        ovi = {str(i): k for k, i in enumerate(json.loads((WORK / "ovdiff" / f"ids_{s}44.json").read_text()))}
        ph = {}
        for x in X[s]:
            ph.setdefault(str(x["img"]), []).append(x)
        prim = sorted(k for k, v in ph.items() if any(x["primary"] for x in v))
        jobs += [(s, k, ph[k], L, ovi.get(k)) for k in prim]
    C = {}; N = {}
    with get_context("fork").Pool(32) as pool:
        for s, out in pool.imap_unordered(one, jobs, chunksize=16):
            for m, c in out.items():
                C[(s, m)] = C.get((s, m), 0) + c; N[(s, m)] = N.get((s, m), 0) + 1
    print("| Method | " + " | ".join(f"{s}: ours (photos) / published" for s in SETS) + " |")
    for m in PUB:
        cells = []
        for i, s in enumerate(SETS):
            if (s, m) not in C:
                cells.append(f"— / {PUB[m][i]}"); continue
            c = C[(s, m)]; tp = np.diag(c); un = c.sum(0) + c.sum(1) - tp
            iou = tp[un > 0] / un[un > 0]
            cells.append(f"{100 * iou.mean():.1f} ({N[(s, m)]}) / {PUB[m][i]}")
        print(f"| {m} | " + " | ".join(cells) + " |", flush=True)


if __name__ == "__main__":
    main()
