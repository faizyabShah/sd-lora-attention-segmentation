#!/usr/bin/env python3
"""Run 79 (runs/79_sdxl_seedgate/PLAN.md; env trdp): SDXL on VOC val and COCO val2017 with run 77's gate applied to the
min-maxed seed (run 78's seed-level placement) instead of per block.

capture (GPU) --set voc|coco [--shard k --num-shards n] [--limit n] -> <W>/cap_real_<set>/  (run 75's format)
   u-|seed, u-|R2   : U60 seed, no gate (= run 76/77 'none')
   ours|seed, ours|R2 : U60 seed, gate on the min-maxed seed (PRIMARY)
   h-|..., hg|...   : GoCA head-weighted 60-block seed without / with the same gate (secondary, descriptive)
score: run 66's scorer with D166_WORK=<W> D166_GUIDED=R2 D166_CRF= ; report (CPU) -> runs/79_sdxl_seedgate/result.md
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import jc_lab76 as L76, jc_lab78 as L78  # noqa: E402

W = Path(os.environ.get("LAB79_WORK", "/home/shafa/sg_comp/jc_lab79"))
W77 = L78.W77
OUT = ROOT / "runs/79_sdxl_seedgate"
T, PX, GRAPH = 100, 1024, "first"
NAMES = [f"{s}|{p}" for s in ("u-", "ours", "h-", "hg") for p in ("seed", "R2")]


def capture(a):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    import jc_realvoc as R
    import jc_ours44 as O44, jc_d166 as D66, jc_d175 as D
    from jc_real44 import WORK as W44
    from src.segmentation.attention_aggregation import find_token_subsequence
    R37, M = O44.R37, O44.M
    pipe, rec, graphs = L76.load("sdxl"); Wm = R.word_map(); tok = pipe.tokenizer
    st = L78.St(); pipe.unet.set_attn_processor({n: L78.Proc(n.removesuffix(".processor"), st) for n in pipe.unet.attn_processors})
    P = M.to_dev({k: dict(v) for k, v in torch.load(W77 / "ov42" / "fit.pt", weights_only=False)["fit"]["20"].items()})
    arm = json.loads((W77 / "choice.json").read_text())["arm"]; gset = json.loads((W77 / "sets.json").read_text())[arm]
    X = [x for x in json.loads((W44 / "items.json").read_text())[a.set] if x["primary"]][a.shard::a.num_shards]
    X = X[:a.limit] if a.limit else X
    out = W / f"cap_real_{a.set}"; out.mkdir(parents=True, exist_ok=True); first = True
    mm = lambda s: (s - s.min()) / (s.max() - s.min()).clamp_min(1e-12)
    for x in X:
        o = out / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); key, word = O44.keyword(a.set, x["cls"], Wm); prompt = f"A photograph of a {word}"
        path = O44.COCO / x["path"] if a.set == "coco" else ROOT / x["path"]
        img = np.asarray(Image.open(path).convert("RGB")); st.clear()
        with torch.no_grad():
            xx = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None].float().to(R.DEV) / 127.5 - 1
            xx = F.interpolate(xx, size=(PX, PX), mode="bicubic", align_corners=False).clamp(-1, 1)
            z0 = pipe.vae.encode(xx.to(pipe.vae.dtype)).latent_dist.mean * pipe.vae.config.scaling_factor
            eps = torch.randn(z0.shape, generator=torch.Generator(device="cpu").manual_seed(R.NOISE_SEED)).to(R.DEV, z0.dtype)
            ac = pipe.scheduler.alphas_cumprod.to(R.DEV); zt = ac[T].sqrt() * z0 + (1 - ac[T]).sqrt() * eps
            pe, pooled = D._xl_embed(pipe, prompt); tid = torch.tensor([[PX, PX, 0, 0, PX, PX]], device=R.DEV, dtype=pe.dtype)
            pipe.unet(zt.to(pe.dtype), torch.tensor(T, device=R.DEV), encoder_hidden_states=pe,
                      added_cond_kwargs={"text_embeds": pooled, "time_ids": tid}, return_dict=False)
            ids = tok(prompt, padding="max_length", max_length=77, truncation=True)["input_ids"]
            tgt = list(find_token_subsequence(ids, tok(word, add_special_tokens=False)["input_ids"]))
            side = {m: math.isqrt(st.pu[m].shape[0]) for m in st.pu}; low = [m for m in sorted(st.pu) if m.startswith(L76.XL_LOW)]
            assert len(low) == 60
            def seed(src):
                return mm(sum(L78.up64(src[m], side[m]) for m in low)[..., tgt].mean(-1) / len(low))
            su, sh = seed(st.pu), seed(st.pg)
            Q = {m: F.normalize(st.q[m].permute(1, 0, 2).reshape(st.q[m].shape[1], -1), dim=-1) for m in gset}
            base = {m: g for m, q in Q.items() if (g := R37.g_mk4(P, key, m, q)) is not None}
            cb = (sum(F.interpolate(base[m].float().view(1, 1, side[m], side[m]), size=(64, 64), mode="bilinear", align_corners=False)[0, 0]
                      for m in base) / len(base)).clamp(0, 1) if base else None
            gate = (lambda s: mm(s * cb)) if cb is not None else (lambda s: s)
            S = torch.stack([su, gate(su), sh, gate(sh)]).reshape(4, -1)
            Gr = D66.graph([st.sa[m] for m in graphs[GRAPH]]); _, R2 = D66.d1_r2(Gr, S); del Gr
        if first:
            print(f"[lab79:{a.set}] gate arm {arm} ({len(base)} of {len(gset)} blocks), seed-level; 60 low blocks; graph {GRAPH}", flush=True); first = False
        arr = np.stack([v[i].reshape(64, 64).float().cpu().numpy() for i in range(4) for v in (S, R2)]); assert np.isfinite(arr).all()
        tmp = o.with_name(o.stem + ".tmp.npz")
        np.savez(tmp, maps=arr.astype(np.float16), names=np.array(NAMES), cls=x["cls"], miss=len(gset) - len(base), area=float(x["area"]))
        os.replace(tmp, o); st.clear(); torch.cuda.empty_cache()
        print(f"[lab79:{a.set}] {x['id']} {x['cls']} {time.perf_counter() - t0:.1f}s", flush=True)


def report(a):
    import jc_score44 as S44
    from jc_ladder70 import Set
    T55 = S44.T55; at = lambda v: v[T55] if v.ndim == 2 else v
    VOC20 = {"aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow", "dining table", "dog", "horse",
             "motorbike", "person", "potted plant", "sheep", "sofa", "train", "tv"}
    cols = [("VOC val", "voc", None), ("COCO, 20 VOC classes", "coco", True), ("COCO, 60 other classes", "coco", False)]
    src = [("SD 1.5", "paper method", Path("/home/shafa/sg_comp/jc_d173"), ("u-", "ours")),
           ("SD 2.1-base", "own settings (run 76)", L76.W / "sd21" / "final", ("u-", "ours")),
           ("SDXL", "SD 1.5 settings (run 75)", Path("/home/shafa/sg_comp/jc_d175/sdxl"), ("u-", "ours")),
           ("SDXL", "own settings, first-block gate per block (run 76)", L76.W / "sdxl" / "final", ("u-", "ours")),
           ("SDXL", "own settings, T5 gate per block (run 77)", W77 / "final", ("u-", "ours")),
           ("SDXL", "own settings, T5 gate on the seed (run 79, primary)", W, ("u-", "ours")),
           ("SDXL", "GoCA head weights, T5 gate on the seed (run 79, secondary)", W, ("h-", "hg"))]
    L = ["# Run 79: SDXL with the gate applied to the min-maxed seed (`PLAN.md`)\n",
         "Class-macro mIoU at 0.55 with the edge-aware filter (run 66's scorer); NEGATE − none by paired photo bootstrap (2,000).\n",
         "## 1. mIoU\n", "| Backbone | Settings | Gate | " + " | ".join(c[0] for c in cols) + " |", "|---|---|---|" + "---:|" * 3]
    D = ["\n## 2. NEGATE − none [95%]\n", "| Backbone | Settings | " + " | ".join(c[0] for c in cols) + " |", "|---|---|" + "---|" * 3]
    for nm, stg, d, (sn, sg) in src:
        cells = {}
        for cn, s, sub in cols:
            Z = [np.load(f) for f in sorted((d / f"scores_real_{s}").glob("*.npz")) if ".tmp" not in f.name] if (d / f"scores_real_{s}").exists() else []
            Z = [z for z in Z if sub is None or (str(z["cls"]) in VOC20) == sub]
            if not Z:
                cells[cn] = None; continue
            Sb = Set(np.array([str(z["cls"]) for z in Z]), np.array([str(z["img"]) for z in Z]), a.boot)
            g = lambda k: np.stack([at(z[k]) for z in Z])
            cells[cn] = (Sb.miou(g(f"{sn}|R2|g")), Sb.miou(g(f"{sg}|R2|g")), Sb.delta(g(f"{sg}|R2|g"), g(f"{sn}|R2|g")), len(Z))
        f = lambda v: "--" if v is None else f"{v:.3f}"
        L.append(f"| {nm} | {stg} | none | " + " | ".join(f(c[0] if c else None) for c in cells.values()) + " |")
        L.append("| | | NEGATE | " + " | ".join(f(c[1] if c else None) for c in cells.values()) + " |")
        D.append(f"| {nm} | {stg} | " + " | ".join("{:+.3f} [{:+.3f}, {:+.3f}]".format(*c[2]) if c else "--" for c in cells.values()) + " |")
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result{a.tag}.md").write_text("\n".join(L + D) + "\n"); print("\n".join(L + D))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("capture"); p.add_argument("--set", required=True, choices=["voc", "coco"])
    p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1); p.add_argument("--limit", type=int, default=0)
    p = sp.add_parser("report"); p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
    a = ap.parse_args()
    {"capture": capture, "report": report}[a.cmd](a)
