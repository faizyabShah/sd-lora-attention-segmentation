#!/usr/bin/env python3
"""Run 52: an iterative lab on 50 development photos, then one confirmation on 50 fresh photos
(runs/52_lab/PREREG.md).

The capture saves the raw attention of each pass once (SD 1.5, t = 100, our pass code as runs 50-51), so any new
read-out can be tried on CPU without running the model again:
  ca     {module: [n, 77]} head-mean cross-attention probabilities (the 11 frozen modules)
  q      {module: [heads, n, d]} cross-attention queries (gate profiles, regions)
  ga     {module: [n]} the MK4-LR gate of this pass (None if the class has no profile); g64 [64, 64]
  qk     {16, 32, 64: (q, k)} self-attention queries / keys of the hierarchy modules (configs/sg25.json)
  ers    (q, k) of iSeg's ERS self-attention module
  sel    {class: token positions}, prompt text
Prompts: T ("A photograph of a {word}") and F (run 50's fixed competitor list in iSeg's format).

Sets (run 49's development pool and permutation; no photo shared with runs 49-51, profiles or fits):
  dev   pool positions from 5,000: the first 50 photos with >= 1 primary item (area >= 1%)
  conf  pool positions from 6,000: the first 50 photos with >= 1 primary item

items   --set dev|conf   (CPU)
capture --set dev|conf   (GPU; resumable per item)
"""
from __future__ import annotations

import argparse, json, math, os, random, sys, time
from collections import defaultdict
from functools import reduce
from operator import add
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import jc_iseg50 as J  # noqa: E402

D, S, CACHE = J.D, J.S, J.CACHE
W = Path(os.environ.get("LAB52_WORK", str(CACHE / "jc_lab52")))
N_PHOTO, MIN_AREA, SMALL = 50, 0.01, 0.05
START = {"dev": 5000, "conf": 6000}
PROMPTS = ("T", "F")


def sdir(s):
    return W / s


def items(a):
    import jc_ov42 as O
    C40 = O.C40
    excl = {int(x["img"]) for x in json.loads((CACHE / "jc_ov42/items_prof.json").read_text())["items"]}
    excl |= {int(x["img"]) for x in json.loads((CACHE / "jc_real44/ours/items_prof44.json").read_text())["jobs"]}
    excl |= set(json.loads((D.SHIP / "fit40_photos.json").read_text()))
    used = set()
    for f in (CACHE / "jc_gate51/r0/items.json", CACHE / "jc_iseg50/r0/items.json"):
        if f.exists():
            used |= {int(x["img"]) for x in json.loads(f.read_text())}
    d = json.loads((J.COCO / "annotations/instances_train2017.json").read_text())
    cat = {c["id"]: O.C2V.get(c["name"], c["name"]) for c in d["categories"]}; imgs = {i["id"]: i for i in d["images"]}
    by = defaultdict(list)
    for an in d["annotations"]:
        by[an["image_id"]].append((cat[an["category_id"]], an))
    pool = sorted(i for i in by if i not in excl); random.Random(D.PERM_SEED).shuffle(pool)
    md = sdir(a.set) / "masks"; md.mkdir(parents=True, exist_ok=True)
    X, P, k = [], [], START[a.set]
    while len(P) < N_PHOTO:
        i = pool[k]; k += 1; im = imgs[i]; h, w = im["height"], im["width"]; truth, crowd, inst = {}, {}, {}
        for nm, an in by[i]:
            m = C40.rasterize(an["segmentation"], h, w)
            if an["iscrowd"]:
                crowd[nm] = crowd.get(nm, np.zeros((h, w), bool)) | m
            else:
                truth[nm] = truth.get(nm, np.zeros((h, w), bool)) | m; inst.setdefault(nm, []).append(m)
        prim = sorted(c for c, t in truth.items() if t.mean() >= MIN_AREA)
        if not prim:
            continue
        assert i not in used, f"photo {i} was used by run 50 or 51"
        allobj = np.zeros((h, w), bool)
        for t in truth.values():
            allobj |= t
        for c in prim:
            t = truth[c]; ign = crowd.get(c, np.zeros((h, w), bool)) & ~t; lab = np.zeros((h, w), np.int16)
            for j, m in enumerate(inst[c]):
                lab[m & (lab == 0)] = j + 1
            iid = f"d{i:012d}_{O.CLS80.index(c) + 1:02d}"
            np.savez_compressed(md / f"{iid}.npz", truth=t, ignore=ign, other=allobj & ~t & ~ign, inst=lab,
                                others=np.array(sorted(truth)))
            X.append({"id": iid, "img": int(i), "path": f"train2017/{im['file_name']}", "cls": c, "area": float(t.mean()),
                      "ninst": len(inst[c]), "set": a.set, "present": sorted(truth)})
        P.append(int(i))
    (sdir(a.set) / "items.json").write_text(json.dumps(X, indent=0))
    print(f"run 52 {a.set}: {len(P)} photos, {len(X)} primary items ({sum(x['area'] < SMALL for x in X)} small < 5%), "
          f"{len({x['cls'] for x in X})} classes; pool positions {START[a.set]}-{k - 1}", flush=True)


def half(t):
    if isinstance(t, (tuple, list)):
        return type(t)(half(v) for v in t)
    if isinstance(t, dict):
        return {k: half(v) for k, v in t.items()}
    return t.detach().half().cpu() if hasattr(t, "detach") else t


class R52(J.R50):
    def dump(self, x, img):
        from src.segmentation.attention_aggregation import find_token_subsequence
        tok = self.pipe.tokenizer; out = {}
        key, word = self.U.keyword("coco", x["cls"], self.Wm)
        for P in PROMPTS:
            if P == "T":
                prompt = f"A photograph of a {word}"
                ids = tok(prompt, padding="max_length", max_length=77, truncation=True)["input_ids"]
                sel = {x["cls"]: find_token_subsequence(ids, tok(word, add_special_tokens=False)["input_ids"])}
            else:
                cls = [x["cls"]] + [c for c in J.FIXED if c != x["cls"]][:4]
                prompt, sel = J.multi(cls, bg=True); J.check_sel(tok, prompt, sel)
            enh = reduce(add, sel.values()) if P == "F" else []
            self.run_pass(img, prompt, sel[x["cls"]], enh)
            g64, Q, B = self.gate64(key); ga = self.O.R37.powered(B["L"], Q, 1.0) if B else None
            if P == "T":
                self.check_seed(sel[x["cls"]], ga)
            rec = self.rec
            out[P] = {"ca": half({m: rec.ca_all[m] for m in rec.ca_order}), "order": list(rec.ca_order),
                      "q": half({m: rec.q[m] for m in rec.ca_order}), "ga": half(ga) if ga else None,
                      "g64": half(g64) if g64 is not None else None, "qk": half(dict(rec.grid_qk)),
                      "ers": half(rec.pair_qk[S.ERS_SA]), "sel": {c: list(v) for c, v in sel.items()}, "prompt": prompt,
                      "key": key, "word": word}
            rec.clear()
        return out


def capture(a):
    import torch
    from PIL import Image
    X = json.loads((sdir(a.set) / "items.json").read_text())
    if a.limit:
        keep = set(sorted({x["img"] for x in X})[:a.limit]); X = [x for x in X if x["img"] in keep]
    rn = R52("15"); od = sdir(a.set) / "dump"; od.mkdir(parents=True, exist_ok=True); t_all = time.perf_counter(); n = 0
    with torch.no_grad():
        for img_id, xs in D.by_photo(X):
            img = None
            for x in xs:
                o = od / f"{x['id']}.pt"
                if o.exists():
                    continue
                if img is None:
                    img = np.asarray(Image.open(J.COCO / x["path"]).convert("RGB"))
                t0 = time.perf_counter(); d = rn.dump(x, img); tmp = o.with_suffix(".tmp")
                torch.save(d, tmp); os.replace(tmp, o); n += 1
                print(f"[lab52:{a.set}] {x['id']} {x['cls']}: {time.perf_counter() - t0:.1f}s", flush=True)
            torch.cuda.empty_cache()
    print(f"[lab52:{a.set}] done: {n} items in {(time.perf_counter() - t_all) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["items", "capture"])
    ap.add_argument("--set", choices=["dev", "conf"], required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    {"items": items, "capture": capture}[a.cmd](a)
