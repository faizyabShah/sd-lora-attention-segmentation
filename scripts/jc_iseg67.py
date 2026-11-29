#!/usr/bin/env python3
"""Run 67 (exploratory): iSeg as released (jc_iseg44's transcription, SD 2.1-base, per-column released settings) on the
real development photos (run 59 dev+conf+conf2, 240 photos, 643 items). Modes:
  given   all classes of the photo's development items in one prompt (= run 44's 'class given' oracle row)
  single  only the queried class (one pass per item): iSeg's attention machinery with no competing class words
Output: <WORK>/iseg67/<mode>/<item id>.npz  bool mask of the queried class, at photo size.
Env `iseg`. Labels are used only as the class words, exactly as run 44's given row."""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jc_iseg44 as I44
ROOT = I44.ROOT; OUT = I44.WORK.parent / "iseg67"


def dev():
    X = []
    for s in ("dev", "conf", "conf2"):
        X += json.loads((I44.WORK.parent / "jc_lab54" / s / "items.json").read_text())
    return X


def main(a):
    import numpy as np, torch, cv2, imageio
    import torch.nn.functional as F
    from functools import reduce
    from operator import add
    if a.gen:                                                     # run 43 H1 lab subset (jc_eval43/d162), VOC settings
        X = [{"id": f.stem, "img": f.stem, "path": str(f), "cls": "voc:" + str(np.load(f)["cls"]).replace("_", " ")}
             for ds in ("voc", "coco") for f in sorted((I44.WORK.parent / "jc_eval43/d162" / ds).glob("*.npz")) if ".tmp" not in f.name]
    else:
        X = [x for x in dev() if x["col"] == a.col]
    by = {}
    for x in X: by.setdefault(x["img"], []).append(x)
    A, cfg = I44.config(a.col)
    sys.path.append(str(I44.REPO / "base"))
    from wsss.iSeg import iSeg
    from util.cam import cam_to_label
    model = iSeg(cfg).cuda().eval(); model.on_test_start(); names = model.class_name
    from jc_names44 import method_index
    od = OUT / (a.mode + ("_gen" if a.gen else "")); od.mkdir(parents=True, exist_ok=True)
    jobs = [(xs, xs) for xs in by.values()] if a.mode == "given" else [([x], [x]) for x in X]
    jobs = jobs[a.shard::a.num_shards]
    for q, xs in jobs:
        t0 = time.time(); path = ROOT / xs[0]["path"]
        img = np.load(path)["image"] if a.gen else np.asarray(imageio.imread(path))
        if img.ndim == 2: img = np.stack([img] * 3, 2)
        H, W = img.shape[:2]
        x = cv2.resize(img[..., :3].astype(np.float32) / 255.0, dsize=(cfg.test_mask_size, cfg.test_mask_size))
        image = torch.from_numpy(x.transpose(2, 0, 1))[None].cuda().half()
        cid = {xx["id"]: method_index("iseg", a.col, names, xx["cls"].split(":", 1)[1]) for xx in q}
        ids = sorted(set(cid.values()))
        model.cls_label = torch.tensor(ids, device="cuda", dtype=torch.int64)
        # --- as jc_iseg44.seg (diff_for_openvocabulary.py test_step) ---
        model.token_start_ids = []; model.token_sel_ids = []
        img_label = [model.class_name[i] for i in model.cls_label]
        text = "a photograph of "; last_cls = None
        for idx, cls in enumerate(img_label):
            text += cls + " and "
            model.token_start_ids.append(model.token_start_ids[idx - 1] + 1 + model.all_tokens[last_cls][0] if idx > 0 else 4)
            model.token_sel_ids.append([model.token_start_ids[-1] + sel_id for sel_id in model.all_tokens[cls][1]])
            last_cls = cls
        text = text[:-5] + " and other object and background" + model.bg_context
        with torch.no_grad():
            model.test_t_embedding = model.get_text_embedding(text)
            meaning_index = reduce(add, model.token_sel_ids)
            model.test_t_embedding[:, meaning_index] *= cfg.enhanced if cfg.no_use_cross_enh else 1
            split_mask, fam = model.get_masks(image, cfg.test_mask_size)
            fam = F.interpolate(fam[None], size=(H, W), mode="bilinear", align_corners=False)[0]
            cls_label = F.one_hot(model.cls_label, model.num_parts).sum(0)
            _, pred = cam_to_label(fam[None], cls_label=cls_label[None], bkg_thre=cfg.cam_bg_thr)
        model.stable_diffusion.feature_maps = {}; model.stable_diffusion.toq_maps = {}; model.stable_diffusion.attention_maps = {}
        lab = pred[0].cpu().numpy()
        for xx in q:
            np.savez_compressed(od / f"{xx['id']}.npz", mask=(lab == cid[xx["id"]] + 1), text=text)
        print(f"[{a.mode}:{a.col}] {xs[0]['img']} {img_label} -> {np.unique(lab).tolist()[:8]} {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", choices=["given", "single"], required=True)
    ap.add_argument("--col", choices=["voc", "context", "coco"], required=True)
    ap.add_argument("--gen", action="store_true")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--num-shards", type=int, default=1)
    main(ap.parse_args())
