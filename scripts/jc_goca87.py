#!/usr/bin/env python3
"""Run 87 GoCA rows (env /home/sidna/miniconda3/envs/goca): GoCA under the class-word protocol on SD 1.5, SD 2.1-base and
SDXL, on run 87's items (real VOC val / COCO val2017 photos; run 66's generated VOC-Sim / COCO-Cap images).

Uses the side-N canonical adapter unchanged (comparisons/goca/goca_classword.py = n_side/scripts/goca_classword.py:
prompt "<word>, background", GoCA's head + layer aggregation, sum-1 rescaling + per-token renorm+, affinity order 2) and
repeats goca_full.py's per-item pipeline (warm-up, layer check, seed 0 right before each extract). Configs:
config_model_15.py, n_side config_model_21.py (with --model-path to the sd2-community snapshot), config_model_xl.py.
The word is NEGATE's prompt word for the item (jc_bb87 goca-items). Ground truth is never read here.
Saved per item (run 66 capture format, so run 66's scorer scores it): maps [post, pre] = the queried class's 64 x 64 soft
map after / before the affinity post-process; names goca|post, goca|pre; real: cls, area; generated: cls, truth, image,
half, wi copied from run 66's file (for scoring only).              -> <W>/goca_<bb>/cap_{real|gen}_<set>/<id>.npz
"""
from __future__ import annotations

import argparse, copy, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "comparisons/goca"))
import goca_classword as gc  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

W = Path(os.environ.get("BB87_WORK", "/home/shafa/sg_comp/jc_bb87"))
CFG = {"sd15": gc.GOCA / "configs/config-model/config_model_15.py",
       "sd21": Path("/home/sidna/TRDP/external/n_side/configs/config_model_21.py"),
       "sdxl": gc.GOCA / "configs/config-model/config_model_xl.py"}
MODEL_PATH = {"sd21": "/home/sidna/.cache/huggingface/hub/models--sd2-community--stable-diffusion-2-1-base/snapshots/4e63672c03103b6c636b8fb4119ba982469b2955"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bb", required=True, choices=list(CFG)); ap.add_argument("--src", required=True, choices=["voc", "coco", "gvoc", "gcoco"])
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--num-shards", type=int, default=1); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    X = json.loads((W / f"goca_items_{a.src}.json").read_text())[a.shard::a.num_shards]
    X = X[:a.limit] if a.limit else X
    dom = "real" if a.src in ("voc", "coco") else "gen"; s = a.src if dom == "real" else a.src[1:]
    out = W / f"goca_{a.bb}" / f"cap_{dom}_{s}"; out.mkdir(parents=True, exist_ok=True)
    todo = [x for x in X if not (out / f"{x['id']}.npz").exists()]
    print(f"[goca87:{a.bb}:{a.src}] {len(X)} items, {len(todo)} to run", flush=True)
    if not todo:
        return
    cfg = gc.load_model_config(CFG[a.bb])
    # --- identical to goca_full.main ---
    cross_setting = copy.deepcopy(cfg.cross_attn_setting); cross_setting.setdefault("keep_all_objects", None)
    space_setting = copy.deepcopy(cfg.space_attn_setting); post_setting = copy.deepcopy(cfg.postprocess_setting)
    layer, attention = set(), set()
    gc.cross_attn_prepare(cross_setting["task"], attention, layer, cross_setting)
    gc.space_attn_prepare(space_setting["task"], attention, layer, space_setting)
    for task in post_setting:
        if "dense_feat_id" in task:
            layer.add(task["dense_feat_id"])
    fe = gc.FeatureExtractor(layer={l: True for l in layer}, version=cfg.version, device="cuda", img_size=cfg.img_size,
                             offline_lora=MODEL_PATH.get(a.bb))
    sch = copy.deepcopy(fe.scheduler_backup); sch.set_timesteps(1000, device="cuda"); fe.pipe.scheduler = sch
    ts, _ = fe.pipe.get_timesteps(1000, cfg.t / 1000, "cuda")

    def run_one(img, classname):
        caption, objects, resc, bg_objs, tokens = gc.classword_prompt(fe.pipe.tokenizer, classname)
        torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
        cs = dict(cross_setting)
        cs.update({"feature_extractor": fe, "img": img, "size": cfg.feat_size, "t": cfg.t, "prompt": caption,
                   "rescaling_token_id": resc, "objects": objects, "background_objects": bg_objs})
        cross_feat, features = gc.cross_attn(cs["task"], cs)
        ss = dict(space_setting); ss.update({"features": features, "size": cfg.feat_size})
        space_feat = gc.space_attn(ss["task"], ss)
        pre = cross_feat.clone()
        for step in post_setting:
            st = dict(step)
            st.update({"cross_feat": cross_feat, "space_feat": space_feat, "image_path": None, "features": features,
                       "img_size": 512, "label": None, "class_count": 2, "image": img})
            cross_feat = gc.postprocess(st["task"], st)
        del features, space_feat
        return pre, cross_feat, caption

    def image(x):
        if "path" in x:
            return Image.open(x["path"]).convert("RGB")
        return Image.fromarray(np.load(x["gen"])["image"])

    meta = {"bb": a.bb, "config": str(CFG[a.bb]), "t_config": cfg.t, "t_actual_scheduler": int(ts[0]), "scheduler": type(fe.pipe.scheduler).__name__,
            "gpu": torch.cuda.get_device_name(0), "node": os.uname().nodename, "slurm_job": os.environ.get("SLURM_JOB_ID")}
    print(json.dumps(meta), flush=True); (out.parent / f"meta_{a.src}_{a.shard}of{a.num_shards}.json").write_text(json.dumps(meta, indent=1))
    seen = {}; extract = fe.extract
    def extract_check(*aa, **k):
        o = extract(*aa, **k); seen.setdefault("keys", set(o)); return o
    fe.extract = extract_check
    with torch.no_grad():
        run_one(image(todo[0]), todo[0]["word"])
    fe.extract = extract
    missing = sorted(set(layer) - seen["keys"])
    print(json.dumps({"layer_check": {"requested": len(layer), "returned": len(seen["keys"])}, "missing": missing[:5]}), flush=True)
    if missing:
        raise SystemExit(f"extractor did not return {len(missing)} requested layers")
    for x in todo:
        o = out / f"{x['id']}.npz"; t0 = time.time()
        with torch.no_grad():
            pre, post, caption = run_one(image(x), x["word"])
        arr = np.stack([post[0].float().cpu().numpy(), pre[0].float().cpu().numpy()])
        if arr.shape[-2:] != (64, 64):
            raise SystemExit(f"unexpected GoCA map shape {arr.shape}")
        nan = bool(np.isnan(arr).any()); arr = np.nan_to_num(arr)
        extra = {"cls": x["cls"], "nan": nan, "caption": caption, "sec": time.time() - t0}
        if "area" in x:
            extra["area"] = x["area"]
        else:
            z = np.load(x["gen"]); extra.update(truth=z["truth"], image=z["image"], half=z["half"], wi=z["wi"])
        tmp = o.with_name(o.stem + ".tmp.npz")
        np.savez(tmp, maps=arr.astype(np.float16), names=np.array(["goca|post", "goca|pre"]), **extra); os.replace(tmp, o)
        print(f"[goca87:{a.bb}:{a.src}] {x['id']} '{caption}' nan {nan} {time.time() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
