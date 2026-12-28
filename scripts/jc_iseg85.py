#!/usr/bin/env python3
"""Run 85: iSeg as in run 44 (scripts/jc_iseg44.py `seg`, released settings, run 44's TagCLIP labels) with the SD 1.5
consensus gate of run 82 applied to iSeg's own cross-attention column of the queried class, before its entropy-reduced
self-attention iterations (env `iseg`).

Per photo: one SD pass (model.stable_diffusion.train_step, as get_masks); from the same attention maps
  ungated  get_att_map as released -> final map -> bilinear to photo size -> cam_to_label (= run 44's label map)
  gated    for each primary item whose class is among the photo's labels: the class's column of process_cross_att's
           output (4096 x n_labels) multiplied by the item's gate G (64 x 64, flattened row-major), then the same
           iterations, normalisation, resize and cam_to_label; item mask = pixels labelled with the class.
           Items whose class is not among the TagCLIP labels: the gate cannot act; gated = ungated (both empty), flagged.
Saved per photo -> <W85>/iseg/<set>/<name>.npz: label (ungated), ids, gmask (packed bits per item), present, exact44.
"""
from __future__ import annotations

import argparse, json, os, sys, time
from functools import reduce
from operator import add
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import jc_iseg44 as I44  # noqa: E402

W85 = Path(os.environ.get("LAB85_WORK", "/home/shafa/sg_comp/jc_base85"))
W82 = Path(os.environ.get("LAB85_GATE", "/home/shafa/sg_comp/jc_clip82"))


def items_by_photo(s):
    it = json.loads((I44.WORK / "items.json").read_text())[s]; P = {}
    for x in it:
        if x["primary"]:
            name = f"{int(x['img']):012d}" if s == "coco" else str(x["img"])
            P.setdefault(name, []).append(x)
    return P


def seg(a):
    import numpy as np, torch, imageio, cv2
    import torch.nn.functional as F
    A, cfg = I44.config(a.set)
    sys.path.append(str(I44.REPO / "base"))
    from wsss.iSeg import iSeg
    from util.cam import cam_to_label
    from jc_names44 import method_index
    model = iSeg(cfg).cuda().eval(); model.on_test_start(); names = model.class_name
    out = W85 / "iseg" / a.set; out.mkdir(parents=True, exist_ok=True)
    IT = items_by_photo(a.set)
    P = I44.photos(a.set)[a.shard::a.num_shards]
    P = P[:a.limit] if a.limit else P
    orig_pca = model.process_cross_att
    for name, (path, qcls) in P:
        o = out / f"{name}.npz"
        if o.exists():
            continue
        t0 = time.time()
        img = np.asarray(imageio.imread(path))
        if img.ndim == 2:
            img = np.stack([img] * 3, 2)
        H, W = img.shape[:2]
        x = cv2.resize(img[..., :3].astype(np.float32) / 255.0, dsize=(cfg.test_mask_size, cfg.test_mask_size))
        image = torch.from_numpy(x.transpose(2, 0, 1))[None].cuda().half()
        ids = sorted(int(i) for i in np.atleast_1d(np.load(Path(cfg.classified_result_dir) / f"{name}.npy")))
        model.cls_label = torch.tensor(ids, device="cuda", dtype=torch.int64)
        # --- as jc_iseg44.seg: diff_for_openvocabulary.py test_step prompt bookkeeping ---
        model.token_start_ids = []; model.token_sel_ids = []
        img_label = [model.class_name[i] for i in model.cls_label]
        text = "a photograph of "; last_cls = None
        for idx, cls in enumerate(img_label):
            text += cls + " and "
            model.token_start_ids.append(model.token_start_ids[idx - 1] + 1 + model.all_tokens[last_cls][0] if idx > 0 else 4)
            model.token_sel_ids.append([model.token_start_ids[-1] + sel_id for sel_id in model.all_tokens[cls][1]])
            last_cls = cls
        text = text[:-5] + " and other object and background" + model.bg_context
        cls_label = F.one_hot(model.cls_label, model.num_parts).sum(0)

        def finish(att_map):
            fam = torch.zeros(model.num_parts, cfg.test_mask_size, cfg.test_mask_size, device="cuda")
            fam[model.cls_label] += att_map
            fam = F.interpolate(fam[None], size=(H, W), mode="bilinear", align_corners=False)[0]
            _, pred = cam_to_label(fam[None], cls_label=cls_label[None], bkg_thre=cfg.cam_bg_thr)
            return pred[0]

        with torch.no_grad():
            model.test_t_embedding = model.get_text_embedding(text)
            meaning_index = reduce(add, model.token_sel_ids)
            model.test_t_embedding[:, meaning_index] *= cfg.enhanced if cfg.no_use_cross_enh else 1
            # get_masks, split so that the same attention maps serve the ungated and the gated read-outs
            ca, sa = model.stable_diffusion.train_step(model.test_t_embedding, image, t=torch.tensor(model.config.test_t), generate_new_noise=True)
            base_c = orig_pca(ca)                     # computed once (its clustering step may be stochastic) and shared by all read-outs
            model.process_cross_att = lambda cam: base_c
            att, _ = model.get_att_map(ca, sa); lab = finish(att)
            masks, present, iids = [], [], []
            for it in IT[name]:
                ci = method_index("iseg", a.set, names, it["cls"]); iids.append(it["id"])
                if ci not in ids:
                    present.append(False); masks.append(np.packbits((lab == ci + 1).cpu().numpy().reshape(-1))); continue
                j = ids.index(ci); G = torch.from_numpy(np.load(W82 / "gate" / a.set / f"{it['id']}.npz")["g"].astype(np.float32)).cuda().reshape(-1)

                def pca(cam, j=j, G=G):
                    c = base_c.clone(); c[0, :, j] = c[0, :, j] * G.to(c.dtype); return c
                model.process_cross_att = pca
                attg, _ = model.get_att_map(ca, sa); model.process_cross_att = lambda cam: base_c
                present.append(True); masks.append(np.packbits((finish(attg) == ci + 1).cpu().numpy().reshape(-1)))
        model.process_cross_att = orig_pca
        model.stable_diffusion.feature_maps = {}; model.stable_diffusion.toq_maps = {}; model.stable_diffusion.attention_maps = {}
        lab = lab.cpu().numpy().astype(np.uint8)
        f44 = I44.WORK / "iseg" / a.set / f"{name}.npz"
        exact = float((np.load(f44)["label"] == lab).mean()) if f44.exists() else -1.0
        tmp = o.with_name(o.stem + ".tmp.npz")
        np.savez_compressed(tmp, label=lab, ids=np.array(iids), gmask=np.stack(masks), present=np.array(present), exact44=exact,
                            cls_ids=np.array(ids), sec=time.time() - t0)
        os.replace(tmp, o)
        print(f"[iseg85:{a.set}] {name} items {len(iids)} present {sum(present)} same-as-run-44 {exact:.4f} {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["voc", "context", "coco"]); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1); ap.add_argument("--limit", type=int, default=0)
    seg(ap.parse_args())
