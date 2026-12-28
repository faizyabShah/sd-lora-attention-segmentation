#!/usr/bin/env python3
"""Run 85: NERVE as in run 44 (scripts/jc_nerve44.py: released config per column, seed 42 before each photo) with
(1) the SD 1.5 consensus gate of run 82 applied to NERVE's own CLIP map of the queried class, and (2) NERVE's random walk
started from NEGATE's seeds (env /home/sidna/miniconda3/envs/nerve).

Per photo, ungated: exactly Pipeline.forward (CLIP seg -> refinement -> final score) + run 44's read-out -> label map.
Per primary item (class c, NERVE channel k), torch.manual_seed(42) before each call so the SD pass inside the refinement
draws the same noise as the ungated call:
  xG   seg channel k multiplied by G (64 x 64, bilinear to NERVE's patch grid), then Pipeline.forward's remaining steps
       (base score, refinement, final score) and run 44's read-out unchanged; item mask = label k + 1.
  xGp  as xG, with the gated channel rescaled so its maximum equals the ungated channel's maximum (peak-matched).
  NW   NERVE's refinement (its SD 2.1 pass, entropy-weighted fused self-attention, (1 - d)(I - dF)^-1 then F) applied to
       NEGATE's min-maxed seed s from run 66's capture (u- and uL), with the two-column input [s, 1 - s] because
       NERVE's entropy weighting is undefined for one column; output column 0 (64 x 64), scored with NEGATE's read-out.
Saved per photo -> <W85>/nerve/<set>/<img>.npz: label (ungated), ids, gx / gxp (packed bits per item), same44;
NW maps per item -> <W85>/nervewalk/cap_real_<set>/<id>.npz (run 66 format, names nw:u-|R2, nw:uL|R2).
"""
from __future__ import annotations

import argparse, json, os, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import jc_nerve44 as N44  # noqa: E402

W85 = Path(os.environ.get("LAB85_WORK", "/home/shafa/sg_comp/jc_base85"))
W82 = Path(os.environ.get("LAB85_GATE", "/home/shafa/sg_comp/jc_clip82"))   # [run 115] gate dir override
W66 = Path(os.environ.get("LAB85_W66", "/home/shafa/sg_comp/jc_d166"))   # [run 115] seed capture override
SEEDS = os.environ.get("LAB85_SEEDS", "u-,uL").split(",")        # [run 115] (ungated, gated) seed names


def run(a):
    import numpy as np, torch
    import torch.nn.functional as F
    from PIL import Image
    from jc_names44 import method_index
    os.chdir(N44.REPO / "ovs"); sys.path.insert(0, str(N44.REPO))
    from util.tools import load_yaml
    from util.miou import cam_to_label
    from ovs.pipeline_clean_mean_final_run_correct import Pipeline
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    cfg = load_yaml(str(N44.REPO / "scripts/config/vit-l-14" / N44.YAML[a.set]))
    for k, v in N44.ARGS_DEFAULTS.items():
        setattr(cfg, k, v)
    cfg.semantic_templates = [l.strip() for l in open(N44.REPO / "ovs" / cfg.semantic_templates)]
    lines = open(N44.REPO / N44.NAMES[a.set]).read().splitlines()
    bg_words, cats = re.split(r"[\s,]+", lines[0]), lines[1:]
    dev = torch.device("cuda:0"); pipe = Pipeline(cfg, device=dev)
    fg = pipe.nerve.classifier(cats, cfg.semantic_templates).to(dev); bg = pipe.nerve.classifier(bg_words, cfg.semantic_templates).to(dev)
    it = json.loads((N44.WORK / "items.json").read_text())[a.set]; IT = {}
    for x in it:
        if x["primary"]:
            IT.setdefault(str(x["img"]), []).append(x)
    out = W85 / "nerve" / a.set; out.mkdir(parents=True, exist_ok=True)
    onw = W85 / "nervewalk" / f"cap_real_{a.set}"; onw.mkdir(parents=True, exist_ok=True)
    P = N44.photos(a.set)[a.shard::a.num_shards]
    P = P[:a.limit] if a.limit else P

    def forward(ori, img, gate=None):
        """Pipeline.forward with an optional replacement of one seg channel: gate = (k, G [h, w], peak)."""
        r = pipe.nerve(img, fg, bg); seg = r["seg"]
        seg = seg.transpose(0, 1).reshape(-1, pipe.nerve.img_h, pipe.nerve.img_w)
        if gate is not None:
            k, G, peak = gate; seg = seg.clone(); new = seg[k] * G.to(seg.dtype)
            if peak:
                new = new * (seg[k].max() / new.max().clamp_min(1e-12))
            seg[k] = new
        base_score = seg.reshape(seg.shape[0], -1).amax(dim=-1)
        pred_mask = pipe.refinement(ori, seg)
        final_score = pred_mask.amax(dim=(-1, -2)) * 0.5 + base_score * 0.5
        return pred_mask, final_score

    def label(pred, score, H, W):
        pred = F.interpolate(pred[None], size=(H, W), mode="bilinear")[0]
        pm = pred / (pred.amax((-1, -2), keepdim=True) + 1e-5) * score[..., None, None]
        _, arg = cam_to_label(pm[None].clone(), cls_label=score[None], bkg_thre=cfg.bkg_thre, cls_thre=cfg.score_threshold,
                              is_normalize=cfg.is_normalize)
        return arg[0]

    for img_id, (path, qcls) in P:
        o = out / f"{img_id}.npz"
        if o.exists():
            continue
        pil = Image.open(path).convert("RGB"); W, H = pil.size
        ori = (torch.tensor(np.array(pil)).permute(2, 0, 1) / 255.0)[None]
        x = pipe.nerve.preprocess(pil)[None].to(dev); t0 = time.time()
        with torch.no_grad():
            torch.manual_seed(N44.SEED); pred, score = forward(ori, x); lab = label(pred, score, H, W)
            ids, gx, gxp = [], [], []
            for itm in IT[img_id]:
                k = method_index("nerve", a.set, cats, itm["cls"]); ids.append(itm["id"])
                G = torch.from_numpy(np.load(W82 / "gate" / a.set / f"{itm['id']}.npz")["g"].astype(np.float32)).to(dev)
                Gs = F.interpolate(G[None, None], size=(pipe.nerve.img_h, pipe.nerve.img_w), mode="bilinear", align_corners=False)[0, 0]
                for peak, acc in ((False, gx), (True, gxp)):
                    torch.manual_seed(N44.SEED); p2, s2 = forward(ori, x, (k, Gs, peak))
                    acc.append(np.packbits((label(p2, s2, H, W) == k + 1).cpu().numpy().reshape(-1)))
                # NERVE's walk from NEGATE's seeds (run 66 capture)
                onf = onw / f"{itm['id']}.npz"
                if not onf.exists():
                    z = np.load(W66 / f"cap_real_{a.set}" / f"{itm['id']}.npz"); n66 = [str(n) for n in z["names"]]; nw = []
                    for sd in SEEDS:
                        s = torch.from_numpy(z["maps"][n66.index(f"{sd}|seed")].astype(np.float32)).to(dev)
                        s = (s - s.min()) / (s.max() - s.min()).clamp_min(1e-12)
                        torch.manual_seed(N44.SEED); r = pipe.refinement(ori, torch.stack([s, 1 - s]))
                        nw.append(r[0].float().cpu().numpy())
                    arr = np.stack(nw); assert np.isfinite(arr).all()
                    tmp = onf.with_name(onf.stem + ".tmp.npz")
                    np.savez(tmp, maps=arr.astype(np.float16), names=np.array([f"nw:{sd}|R2" for sd in SEEDS]), cls=itm["cls"], area=float(itm["area"]))
                    os.replace(tmp, onf)
        lab = lab.cpu().numpy().astype(np.uint8)
        f44 = N44.WORK / "nerve" / a.set / f"{img_id}.npz"
        same = float((np.load(f44)["label"] == lab).mean()) if f44.exists() else -1.0
        tmp = o.with_name(o.stem + ".tmp.npz")
        np.savez_compressed(tmp, label=lab, ids=np.array(ids), gx=np.stack(gx), gxp=np.stack(gxp), same44=same, sec=time.time() - t0)
        os.replace(tmp, o)
        print(f"[nerve85:{a.set}] {img_id} items {len(ids)} same-as-run-44 {same:.4f} {time.time() - t0:.1f}s", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=list(N44.YAML)); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1); ap.add_argument("--limit", type=int, default=0)
    run(ap.parse_args())
