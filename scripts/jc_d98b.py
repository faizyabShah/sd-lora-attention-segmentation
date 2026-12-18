#!/usr/bin/env python3
"""Run 98 follow-up (bug check): why do the post-projection (ap) and hidden-state (hs) read-outs score near zero on dev?

On 60 dev94 photos (seeded sample), r512, sigma 0.4, word + 12 generic concepts, per block 0..22, for ao / ap / hs (k0, both tokens):
  auc      AUC of the raw map vs the object mask (32 x 32); < 0.5 means the map is inverted
  top5     share of |sum_c img_c * vec_c| carried by the 5 largest channels (massive-activation check)
  cnorm    correlation of the map with the image-token norm (map = token norm, not the word)
  auc_c    AUC after dropping the 5 channels with the largest mean |img| (centred dot product, descriptive fix)
  auc_k2   AUC of the k2 softmax map
Exploratory diagnostic; no selection.
"""
from __future__ import annotations

import json, random, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jc_sd98 as M                                                       # noqa: E402
S = M.S


def auc(m, y):
    from scipy.stats import rankdata
    y = y.astype(bool)
    if y.all() or not y.any():
        return np.nan
    r = rankdata(m); n1 = y.sum(); n0 = (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    import torch
    import torch.nn.functional as F
    from PIL import Image
    import jc_ours44 as O44
    import jc_realvoc as R
    X = json.loads((S.W94 / "dev94" / "items.json").read_text()); X = random.Random(98).sample(X, 60)
    pipe, rec = M.load(); Wm = R.word_map(); out = []
    for x in X:
        key, word = O44.keyword({"coco60d": "coco"}.get(x["col"], x["col"]), x["name"], Wm)
        img = np.asarray(Image.open(S.ROOT / x["path"]).convert("RGB")); z = np.load(S.W94 / "dev94" / "masks" / f"{x['id']}.npz")
        y = F.interpolate(torch.from_numpy(z["truth"].astype(np.float32))[None, None], size=(32, 32), mode="area")[0, 0].numpy().reshape(-1) >= 0.5
        if y.sum() < 3 or (~y).sum() < 3:
            continue
        z0 = S.latent(pipe, img, 512); con = M.concepts_for(word)
        rec.mode = "full"; rec.clear(); idx, cr = M.forward(pipe, rec, z0, 0.4, word, con)
        for b in range(23):
            for sp in ("ao", "ap", "hs"):
                if sp == "hs":
                    im, cc = rec.h[b]
                elif sp == "ap":
                    im, cc = rec.d[b]["pi"], rec.d[b]["pc"]
                else:
                    im, cc = rec.d[b]["oi"], rec.d[b]["oc"]
                im = im.float(); v = cc[[r for p in ("clip", "t5") for r in cr[word][p]]].float().mean(0)
                prod = im * v; m = prod.sum(-1)
                top5 = float((prod.abs().topk(5, -1).values.sum(-1) / prod.abs().sum(-1).clamp_min(1e-9)).mean())
                cn = float(np.corrcoef(m.cpu().numpy(), im.norm(dim=-1).cpu().numpy())[0, 1])
                keep = torch.ones(im.shape[1], dtype=torch.bool, device=im.device); keep[im.abs().mean(0).topk(5).indices] = False
                mc = (im[:, keep] - im[:, keep].mean(0)) @ v[keep]
                k2 = M.concept_map(rec, b, sp, "k2", "both", cr, con)
                out.append(dict(id=x["id"], b=b, sp=sp, auc=auc(m.cpu().numpy(), y), top5=top5, cnorm=cn,
                                auc_c=auc(mc.cpu().numpy(), y), auc_k2=auc(k2.cpu().numpy(), y),
                                auc_cos=auc((F.normalize(im, dim=-1) @ F.normalize(v, dim=0)).cpu().numpy(), y)))
        rec.clear(); print(f"[d98b] {x['id']} {word}", flush=True)
    od = S.ROOT / "runs/98_sd35_readout"; (Path("/home/shafa/sg_comp/jc_sd98") / "d98b.json").write_text(json.dumps(out))
    L = ["# Run 98 follow-up: bug check of the ap / hs read-outs (`scripts/jc_d98b.py`, exploratory)\n",
         f"{len({r['id'] for r in out})} dev94 photos, r512, σ 0.4, word tokens (CLIP + T5). Mean over photos. AUC of the map vs the object "
         "mask on the 32 × 32 grid (0.5 = chance, < 0.5 = inverted). top5 = share of the dot product carried by the 5 largest channels; "
         "cnorm = correlation of the map with the image-token norm; auc_c = AUC after dropping the 5 largest-magnitude channels and "
         "centring; auc_cos = cosine instead of dot; auc_k2 = softmax over the 13 concepts.\n",
         "| block | space | auc | auc_c | auc_cos | auc_k2 | top5 | cnorm |", "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for b in range(23):
        for sp in ("ao", "ap", "hs"):
            R_ = [r for r in out if r["b"] == b and r["sp"] == sp]; mu = lambda k: np.nanmean([r[k] for r in R_])
            L.append(f"| {b} | {sp} | {mu('auc'):.3f} | {mu('auc_c'):.3f} | {mu('auc_cos'):.3f} | {mu('auc_k2'):.3f} | {mu('top5'):.3f} | {mu('cnorm'):+.3f} |")
    txt = "\n".join(L) + "\n"; print(txt); (od / "result_bugcheck.md").write_text(txt)


if __name__ == "__main__":
    main()
