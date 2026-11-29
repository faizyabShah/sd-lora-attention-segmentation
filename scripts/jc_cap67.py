#!/usr/bin/env python3
"""Run 67 (exploratory): extra cross-attention passes on the real development photos (run 59 dev+conf+conf2), same
model, noise, timestep and resolution as the jc_lab54 dumps. Saves the 77-token cross-attention of every CA module.
  joint     one pass per photo, "A photograph of a w1 and a w2 ... and a wn"   (tags given: the photo's dev classes)
  jointbg   the same + " and other object and background"                    (tags given, iSeg's background words)
  singlebg  one pass per item, "A photograph of a w and other object and background"   (label-free)
-> /home/shafa/sg_comp/tmp/r67/cap/<mode>/<key>.pt  {"ca": {module: [N, 77] half}, "pos": {item id: [token positions]},
   "prompt": str}"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = Path("/home/shafa/sg_comp/tmp/r67/cap")


def main(a):
    import torch
    from PIL import Image
    import jc_ours44 as O44
    R, DEV = O44.R, O44.DEV
    pipe, rec = R.load(); Wm = R.word_map(); tok = pipe.tokenizer
    W = Path("/home/shafa/sg_comp/jc_lab54"); X = []
    for s in a.sets.split(","):
        X += json.loads((W / s / "items.json").read_text())
    by = {}
    for x in X: by.setdefault(x["img"], []).append(x)
    groups = list(by.values()) if a.mode.startswith("joint") else [[x] for x in X]
    groups = groups[a.shard::a.num_shards]
    od = Path(a.out) / a.mode; od.mkdir(parents=True, exist_ok=True)
    tail = " and other object and background" if a.mode.endswith("bg") else ""
    with torch.no_grad():
        for g in groups:
            key = (g[0]["img"] if a.mode.startswith("joint") else g[0]["id"]).replace(":", "_"); o = od / f"{key}.pt"
            if o.exists(): continue
            t0 = time.perf_counter(); words = [O44.keyword(x["col"], x["name"], Wm)[1] for x in g]
            text = "A photograph of"; pos = {}
            for i, (x, w) in enumerate(zip(g, words)):
                text += (" and" if i else "") + " a"
                n_pre = len(tok(text)["input_ids"]) - 1; n_w = len(tok(w, add_special_tokens=False)["input_ids"])
                pos[x["id"]] = list(range(n_pre, n_pre + n_w)); text += " " + w
            text += tail
            ids = tok(text, padding="max_length", max_length=77, truncation=True)["input_ids"]
            for x, w in zip(g, words):
                assert tok.decode(ids[pos[x["id"]][0]:pos[x["id"]][-1] + 1]).strip() == w.lower(), (text, w, pos[x["id"]])
            assert max(p[-1] for p in pos.values()) < 76, text
            R.one_pass(pipe, rec, np.asarray(Image.open(Path(__file__).resolve().parents[1] / g[0]["path"]).convert("RGB")), text, words[0])
            pe, _ = pipe.encode_prompt(prompt=text, device=DEV, num_images_per_prompt=1, do_classifier_free_guidance=False)
            ca = {}
            for m in rec.ca_order:
                mod = pipe.unet.get_submodule(m); q = rec.q[m]; hd, nq, dd = q.shape
                k = mod.to_k(pe.float())[0].view(77, hd, dd).transpose(0, 1)
                ca[m] = (q @ k.transpose(-1, -2) * rec.scale[m]).softmax(-1).mean(0).half().cpu()
            tmp = o.with_suffix(".tmp"); torch.save({"ca": ca, "pos": pos, "prompt": text}, tmp); os.replace(tmp, o)
            print(f"[{a.mode}] {key} {text!r} {time.perf_counter() - t0:.1f}s", flush=True); rec.clear(); torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", choices=["joint", "jointbg", "singlebg"], required=True)
    ap.add_argument("--sets", default="dev,conf,conf2")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--num-shards", type=int, default=1); main(ap.parse_args())
