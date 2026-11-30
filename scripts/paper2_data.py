#!/usr/bin/env python3
"""Paper 2 supplementary numbers and figure data from existing scores and captures (CPU, env trdp; no new capture).

tables     per-class IoU (VOC val, COCO val2017), threshold curves, per-class gate gains -> <OUT>/tables.json
candidates per-item IoU at 0.55 for example selection                                   -> <OUT>/cand_<set>.json
examples   photo, ground truth, maps and masks for chosen item ids                       -> <OUT>/ex/<id>.npz

Sources (all already scored; ground truth is used for scoring and display only):
  runs/73 capture and scores (VOC val, COCO val2017): no gate (u-), per-module gate (each), ours, R2 + filter
  runs/74 scores (COCO val2017): consensus gate with 5 / 20 / 100 reference photos
  runs/44 scores and label maps: NERVE, iSeg (as released)
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
OUT = Path("/home/shafa/sg_comp/paper2fig")
D73, D74 = Path("/home/shafa/sg_comp/jc_d173"), Path("/home/shafa/sg_comp/jc_d174")
VOC20 = ["aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow", "dining table", "dog", "horse",
         "motorbike", "person", "potted plant", "sheep", "sofa", "train", "tv"]


def load(d, keys):
    out = {}
    for f in sorted(Path(d).glob("*.npz")):
        if ".tmp" in f.name:
            continue
        z = np.load(f); out[f.stem] = {"cls": str(z["cls"]), "img": str(z["img"]), **{k: z[k] for k in keys if k in z.files}}
    return out


def per_class(rows, key, T):
    I, U = {}, {}
    for r in rows.values():
        if key not in r:
            continue
        v = r[key]; v = v[T] if v.ndim == 2 else v
        I[r["cls"]] = I.get(r["cls"], 0) + float(v[0]); U[r["cls"]] = U.get(r["cls"], 0) + float(v[:3].sum())
    return {c: I[c] / U[c] for c in I if U[c] > 0}


def macro(pc, classes):
    v = [pc[c] for c in classes if c in pc]; return float(np.mean(v)) if v else float("nan")


def tables(a):
    import jc_score44 as S44
    T55, THR = S44.T55, S44.THR
    K73 = ["u-|R2|g", "each|R2|g", "ours|R2|g", "none|R2|g", "ctx|R2|g", "u-|seed|raw", "ours|seed|raw"]
    K44 = ["nerve|own", "iseg|own", "diffseg|0.5"]
    res = {"thr": [float(t) for t in THR]}
    for s in ("voc", "coco"):
        A = load(D73 / f"scores_real_{s}", K73); B = load(Path("/home/shafa/sg_comp/jc_real44") / f"scores_{s}", K44)
        B = {k: v for k, v in B.items() if k in A}
        classes = VOC20 if s == "voc" else sorted({r["cls"] for r in A.values()})
        pc = {k: per_class(A, k, T55) for k in K73}
        pc.update({k: per_class(B, k, T55) for k in K44})
        n = {c: sum(1 for r in A.values() if r["cls"] == c) for c in classes}
        res[f"perclass_{s}"] = {"classes": classes, "n": n, **{k: {c: pc[k].get(c) for c in classes} for k in pc}}
        groups = [("all", classes)] if s == "voc" else [("voc", [c for c in classes if c in VOC20]), ("other", [c for c in classes if c not in VOC20])]
        for g, cl in groups:
            res[f"curve_{s}_{g}"] = {k: [macro(per_class(A, k, t), cl) for t in range(len(THR))] for k in ("u-|R2|g", "ours|R2|g")}
            res[f"macro_{s}_{g}"] = {k: macro(pc[k], cl) for k in pc}
    C = load(D74 / "scores_real_coco", ["u-|R2|g", "M20|R2|g", "L5|R2|g", "L20|R2|g", "L100|R2|g"])
    res["gain74"] = {k: per_class(C, k, T55) for k in ("u-|R2|g", "M20|R2|g", "L5|R2|g", "L20|R2|g", "L100|R2|g")}
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "tables.json").write_text(json.dumps(res, indent=1))
    for s in ("voc", "coco"):
        print(s, json.dumps({k: res[k] for k in res if k.startswith(f"macro_{s}")}), flush=True)


def candidates(a):
    import jc_score44 as S44
    from jc_real44 import WORK as W44
    T55 = S44.T55; X = {x["id"]: x for s in ("voc", "coco") for x in json.loads((W44 / "items.json").read_text())[s]}
    iou = lambda v: float(v[0] / max(v[:3].sum(), 1)) if v is not None else None
    for s in ("voc", "coco"):
        A = load(D73 / f"scores_real_{s}", ["u-|R2|g", "ours|R2|g", "u-|seed|raw", "ours|seed|raw"])
        B = load(Path("/home/shafa/sg_comp/jc_real44") / f"scores_{s}", ["nerve|own", "iseg|own"])
        rows = []
        for k, r in A.items():
            b = B.get(k, {}); at = lambda v: v[T55] if v.ndim == 2 else v
            rows.append({"id": k, "cls": r["cls"], "img": r["img"], "area": X[k]["area"],
                         **{m: iou(at(r[m])) for m in ("u-|R2|g", "ours|R2|g", "u-|seed|raw", "ours|seed|raw")},
                         "nerve": iou(b["nerve|own"]) if "nerve|own" in b else None, "iseg": iou(b["iseg|own"]) if "iseg|own" in b else None})
        (OUT / f"cand_{s}.json").write_text(json.dumps(rows)); print(s, len(rows), flush=True)


def examples(a):
    import jc_score44 as S44, jc_d166 as D66
    from PIL import Image
    from jc_real44 import WORK as W44
    st = S44.st; X = {x["id"]: (s, x) for s in ("voc", "coco") for x in json.loads((W44 / "items.json").read_text())[s]}
    (OUT / "ex").mkdir(parents=True, exist_ok=True)
    for k in a.ids.split(","):
        s, x = X[k]; truth, valid, _ = S44.truth_of(s, x)
        p = ROOT / "datasets/coco2017" / x["path"] if s == "coco" else ROOT / x["path"]
        rgb = np.asarray(Image.open(p).convert("RGB"), np.uint8); hw = truth.shape
        z = np.load(D73 / f"cap_real_{s}" / f"{k}.npz"); names = [str(n) for n in z["names"]]
        mp = lambda nm: st.up(st.mm(z["maps"][names.index(nm)].astype(np.float32)), hw)
        out = {"rgb": rgb, "truth": truth, "valid": valid, "cls": x["cls"], "set": s}
        for nm in ("u-|seed", "ours|seed", "u-|R2", "ours|R2"):
            out[nm.replace("|", "_")] = mp(nm).astype(np.float16)
        for nm in ("u-|R2", "ours|R2"):
            out[nm.replace("|", "_") + "_mask"] = D66.guided(mp(nm), rgb) >= 0.55
        tabs = S44.names_tables(s); key = str(x["img"]); key12 = f"{int(x['img']):012d}" if s == "coco" else key
        f = W44 / "nerve" / s / f"{key}.npz"
        if f.exists():
            out["nerve_mask"] = np.load(f)["label"] == S44.label_of(tabs["nerve"], s, x["cls"])
        f = W44 / "iseg" / s / f"{key12}.npz"
        if f.exists():
            out["iseg_mask"] = np.load(f)["label"] == S44.label_of(tabs["iseg"], s, x["cls"])
        np.savez_compressed(OUT / "ex" / f"{k}.npz", **out); print("example", k, x["cls"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("tables"); sp.add_parser("candidates"); p = sp.add_parser("examples"); p.add_argument("--ids", required=True)
    a = ap.parse_args(); {"tables": tables, "candidates": candidates, "examples": examples}[a.cmd](a)
