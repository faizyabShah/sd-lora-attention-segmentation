#!/usr/bin/env python3
"""Run 82 CLIP stage (env clipseg): SCLIP / ClearCLIP / NACLIP / ProxyCLIP as released (run 44's jc_clip44 set-up), plus
our gate on the queried class only (runs/82_clip_released_gate/PLAN.md).

The released `postprocess_result` is wrapped: it runs unchanged and gives the released prediction. From the same logits the
per-class probabilities are recomputed (softmax of logit_scale x logits, max over each class's synonym queries); the released
remainder (SCLIP: area_thd; all: argmax, prob_thd -> 0) is re-applied (a) unchanged, which must equal the released
prediction pixel for pixel (else the run stops), and (b) per primary item with class c's probability multiplied by the item's
gate G (64 x 64, bilinear to the photo size). Saved per photo -> <W>/clip_<repo>/<set>/<img>.npz:
pred (released, uint8), ids, gmask (packed bits of each item's gated mask == c), exact.
"""
from __future__ import annotations

import argparse, importlib, json, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
W = Path(os.environ.get("LAB82_WORK", "/home/shafa/sg_comp/jc_clip82"))
REPOS = {"sclip": "clip_segmentor", "clearclip": "clearclip_segmentor", "naclip": "naclip", "proxyclip": "proxyclip_segmentor"}
CFG = {"voc": "cfg_voc21.py", "context": "cfg_context60.py", "coco": "cfg_coco_object.py"}
OVERRIDE = {"clearclip": {"model_type": "ClearCLIP"}}          # as run 44 (reproduces the published 51.8 VOC21)


def run(a):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    repo = ROOT / "other repositories" / a.repo
    os.chdir(repo); sys.path.insert(0, str(repo))
    from mmengine.config import Config
    from mmengine.dataset import Compose
    from mmseg.registry import MODELS
    from mmengine.registry import init_default_scope
    init_default_scope("mmseg")
    importlib.import_module(REPOS[a.repo]); importlib.import_module("custom_datasets")
    cfg = Config.fromfile(str(repo / "configs" / CFG[a.set]))
    for k, v in OVERRIDE.get(a.repo, {}).items():
        cfg.model[k] = v
    model = MODELS.build(cfg.model).cuda(); model.eval()
    area_thd = getattr(model, "area_thd", None) if a.repo == "sclip" else None
    state = {}
    _pp = model.postprocess_result

    def released(seg_logits, data_samples):             # run 44's wrapper: OOM on GPU -> the same postprocess on the CPU
        try:
            state["cpu"] = False; return _pp(seg_logits, data_samples)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); qi = model.query_idx; model.query_idx = qi.cpu(); state["cpu"] = True
            print("  postprocess OOM on GPU -> CPU", flush=True)
            try:
                x = seg_logits.detach().cpu()
                return _pp(x.float() if x.dtype == torch.half else x, data_samples)
            finally:
                model.query_idx = qi

    def wrapped(seg_logits, data_samples):
        out = released(seg_logits, data_samples)
        x = seg_logits.detach()
        if state["cpu"]:
            x = x.cpu(); x = x.float() if x.dtype == torch.half else x
        state["logits"] = x; return out
    model.postprocess_result = wrapped

    def probs(x):
        qi = model.query_idx.to(x.device); p = (x[0] * model.logit_scale).softmax(0)
        nc, nq = int(max(model.query_idx)) + 1, len(model.query_idx)
        if nc != nq:
            p = torch.stack([p[qi == k].max(0)[0] for k in range(nc)])
        return p

    def finish(p):
        p = p.clone()
        if area_thd is not None:
            nc = p.shape[0]
            pr = nn.functional.one_hot(p.argmax(0), nc).to(p.dtype)
            ar = pr[:, :, 1:].sum((0, 1), keepdim=True)
            ar = (ar > area_thd * ar.sum()).to(p.dtype)
            p[1:] *= ar.transpose(0, -1)
        pred = p.argmax(0, keepdim=True)
        pred[p.max(0, keepdim=True)[0] < model.prob_thd] = 0
        return pred[0]

    pipe = Compose([t for t in cfg.test_pipeline if t["type"] != "LoadAnnotations"])
    names = [l.strip() for l in open(cfg.model.name_path) if l.strip()]
    out = W / f"clip_{a.repo}" / a.set; out.mkdir(parents=True, exist_ok=True)
    (out.parent / f"names_{a.set}.json").write_text(json.dumps({"names": names, "config": cfg.filename}, indent=1))
    Ph = json.loads((W / f"items_{a.set}.json").read_text())[a.shard::a.num_shards]
    for ph in Ph:
        o = out / f"{ph['img']}.npz"
        if o.exists():
            continue
        t0 = time.time(); d = pipe(dict(img_path=ph["path"]))
        with torch.no_grad():
            r = model.test_step(dict(inputs=[d["inputs"]], data_samples=[d["data_samples"]]))[0]
            pred = r.pred_sem_seg.data[0]
            p = probs(state.pop("logits"))
            mine = finish(p)
            if not torch.equal(mine.to(pred.device).to(pred.dtype), pred):
                raise SystemExit(f"{a.repo} {a.set} {ph['img']}: recomputed ungated prediction != released "
                                 f"({int((mine.to(pred.device) != pred).sum())} pixels)")
            H, Wd = p.shape[-2:]; masks = []
            for x in ph["items"]:
                c = x["label"][a.repo]; G = np.load(W / "gate" / a.set / f"{x['id']}.npz")["g"].astype(np.float32)
                Gu = F.interpolate(torch.from_numpy(G)[None, None].to(p.device), size=(H, Wd), mode="bilinear", align_corners=False)[0, 0].to(p.dtype)
                q = p.clone(); q[c] = q[c] * Gu
                masks.append(np.packbits((finish(q) == c).cpu().numpy().reshape(-1)))
        torch.cuda.empty_cache()
        pr = pred.cpu().numpy().astype(np.uint8)
        assert pr.shape == (H, Wd), (pr.shape, H, Wd)
        tmp = o.with_name(o.stem + ".tmp.npz")
        np.savez_compressed(tmp, pred=pr, ids=np.array([x["id"] for x in ph["items"]]), gmask=np.stack(masks), exact=True, sec=time.time() - t0)
        os.replace(tmp, o)
        print(f"[clip82:{a.repo}:{a.set}] {ph['img']} items {len(ph['items'])} {time.time() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, choices=list(REPOS)); ap.add_argument("--set", required=True, choices=list(CFG))
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--num-shards", type=int, default=1)
    run(ap.parse_args())
