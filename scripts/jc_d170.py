#!/usr/bin/env python3
"""Run 70 (runs/70_unified_graph/PLAN.md): the real-photo graph recipe on run 66's full generated captures.
capture --set voc|coco : for each run 66 cap_gen file, one t=100 pass over its generated image -> U-D1 / U-R2 maps for both
                         seeds, written in run 66's capture format to $D166_WORK/cap_gen_<set> (default /home/shafa/sg_comp/jc_d170)
score                  : run `D166_WORK=/home/shafa/sg_comp/jc_d170 python scripts/jc_d166.py score --dom gen --set <set>`
report                 : paired contrasts vs run 66's scores -> runs/70_unified_graph/result.md"""
from __future__ import annotations
import argparse, math, os, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
SRC = Path("/home/shafa/sg_comp/jc_d166"); W = Path(os.environ.get("D166_WORK", "/home/shafa/sg_comp/jc_d170"))
UP = [f"up_blocks.3.attentions.{i}.transformer_blocks.0.attn1" for i in range(3)]


def capture(a):
    import torch, torch.nn.functional as F
    import jc_ours44 as O44, jc_realvoc as RV, jc_d166 as D66
    from src.segmentation.attention_aggregation import find_token_subsequence
    R, DEV = O44.R, O44.DEV; pipe, rec = R.load(); tok = pipe.tokenizer
    out = W / f"cap_gen_{a.set}"; out.mkdir(parents=True, exist_ok=True)
    fs = sorted(f for f in (SRC / f"cap_gen_{a.set}").glob("*.npz") if ".tmp" not in f.name)[a.shard::a.num_shards]
    fs = fs[:a.limit] if a.limit else fs
    with torch.no_grad():
        for f in fs:
            o = out / f.name
            if o.exists(): continue
            t0 = time.perf_counter(); z = np.load(f); names = [str(n) for n in z["names"]]; word = str(z["cls"])
            prompt = f"A photograph of a {word}"
            x = torch.from_numpy(np.ascontiguousarray(z["image"])).permute(2, 0, 1)[None].float().to(DEV) / 127.5 - 1
            x = F.interpolate(x, size=(RV.PX, RV.PX), mode="bicubic", align_corners=False).clamp(-1, 1)
            z0 = pipe.vae.encode(x).latent_dist.mean * pipe.vae.config.scaling_factor
            eps = torch.randn(z0.shape, generator=torch.Generator(device="cpu").manual_seed(RV.NOISE_SEED)).to(DEV, z0.dtype)
            ac = pipe.scheduler.alphas_cumprod.to(DEV); zt = ac[RV.T_NOISE].sqrt() * z0 + (1 - ac[RV.T_NOISE]).sqrt() * eps
            assert RV.T_NOISE == 100 and RV.PX == 512 and RV.NOISE_SEED == 0
            pe, _ = pipe.encode_prompt(prompt=prompt, device=DEV, num_images_per_prompt=1, do_classifier_free_guidance=False)
            ids = tok(prompt, padding="max_length", max_length=77, truncation=True)["input_ids"]
            rec.target = find_token_subsequence(ids, tok(word, add_special_tokens=False)["input_ids"]); rec.clear()
            pipe.unet(zt, torch.tensor(RV.T_NOISE, device=DEV), encoder_hidden_states=pe.float(), return_dict=False)
            G = D66.graph([rec.pair_qk[m] for m in UP]); rec.clear()
            S = torch.from_numpy(np.stack([z["maps"][names.index(f"{s}|seed")].astype(np.float32).reshape(-1) for s in ("u-", "uL")])).cuda()
            D1, R2 = D66.d1_r2(G, D66.mmb(S)); del G
            arr, nm = [], []
            for i, s in enumerate(("u-", "uL")):
                for p, v in (("seed", S[i]), ("D1", D1[i]), ("R2", R2[i])):
                    arr.append(v.float().cpu().numpy().reshape(64, 64)); nm.append(f"{s}|{p}")
            arr = np.stack(arr); assert np.isfinite(arr).all()
            tmp = o.with_name(o.stem + ".tmp.npz")
            np.savez(tmp, maps=arr.astype(np.float16), names=np.array(nm), cls=z["cls"], truth=z["truth"], image=z["image"], half=z["half"], wi=z["wi"])
            os.replace(tmp, o); torch.cuda.empty_cache()
            print(f"[d170:{a.set}] {f.stem} {word} {time.perf_counter() - t0:.1f}s", flush=True)


def report(a):
    import jc_score44 as S44
    T55 = S44.T55; rng = np.random.default_rng(0)
    def load(d, s):
        fs = sorted(f for f in (d / f"scores_gen_{s}").glob("*.npz") if ".tmp" not in f.name); return {f.stem: dict(np.load(f)) for f in fs}
    CON = [("U-R2 + g − R2 + g (paper 2)", "N:uL|R2|g", "O:uL|R2|g"), ("U-R2 − U-D1 (re-seeding)", "N:uL|R2|raw", "N:uL|D1|raw"),
           ("U-R2 + g − U-R2 (filter)", "N:uL|R2|g", "N:uL|R2|raw"), ("U-D1 − D1 (walk)", "N:uL|D1|raw", "O:uL|D1|raw"),
           ("U-R2 + g − V0", "N:uL|R2|g", "O:uL|V0|raw"), ("U-R2 + crf − R2 + crf", "N:uL|R2|crf", "O:uL|R2|crf"),
           ("no gate: U-R2 + g − R2 + g", "N:u-|R2|g", "O:u-|R2|g"), ("R2 − D1 (run 66, generation graph)", "O:uL|R2|raw", "O:uL|D1|raw"),
           ("R2 + g − R2 (run 66, filter)", "O:uL|R2|g", "O:uL|R2|raw")]
    ROWS = [("V0 (run 66)", "O:uL|V0|raw"), ("D1 (run 66)", "O:uL|D1|raw"), ("R2 (run 66)", "O:uL|R2|raw"), ("R2 + g (paper 2)", "O:uL|R2|g"),
            ("R2 + crf (run 66)", "O:uL|R2|crf"), ("U-D1", "N:uL|D1|raw"), ("U-D1 + g", "N:uL|D1|g"), ("U-R2", "N:uL|R2|raw"),
            ("U-R2 + g", "N:uL|R2|g"), ("U-R2 + crf", "N:uL|R2|crf"), ("no gate: R2 + g", "O:u-|R2|g"), ("no gate: U-R2 + g", "N:u-|R2|g")]
    L = ["# Run 70: one graph recipe on the full generated benchmarks (`PLAN.md`)\n",
         "Class-macro mIoU at 0.55; paired image bootstrap (" + str(a.boot) + "). U- = graph from one t = 100 pass over the generated image (the real-photo recipe); "
         "unprefixed rows are run 66's generation-time graph on the same images and seeds.\n"]
    tabs = {}
    for s, nm in (("voc", "VOC-Sim"), ("coco", "COCO-Cap")):
        O, N = load(SRC, s), load(W, s); ids = sorted(set(O) & set(N)); assert len(ids) == len(O) == len(N), (len(ids), len(O), len(N))
        cls = np.array([str(O[i]["cls"]) for i in ids]); C = sorted(set(cls)); area = np.array([float(O[i]["area"]) for i in ids])
        get = lambda k: np.stack([(O if k[0] == "O" else N)[i][k[2:]] for i in ids]); cnt = {}
        def ct(k):
            if k not in cnt:
                v = get(k); cnt[k] = v[:, T55] if v.ndim == 3 else v
            return cnt[k]
        def miou(k, ix):
            v = ct(k)[ix]; c = cls[ix]
            return np.mean([v[c == x, 0].sum() / max(v[c == x, :3].sum(), 1) for x in C if (c == x).any()])
        allix = np.arange(len(ids)); boots = [rng.integers(0, len(ids), len(ids)) for _ in range(a.boot)]
        def delta(k1, k2, ix=allix):
            d = [miou(k1, ix[b]) - miou(k2, ix[b]) for b in [rng.integers(0, len(ix), len(ix)) for _ in range(a.boot)]] if ix is not allix else \
                [miou(k1, b) - miou(k2, b) for b in boots]
            return miou(k1, ix) - miou(k2, ix), np.percentile(d, 2.5), np.percentile(d, 97.5)
        tabs[nm] = ({r: miou(k, allix) for r, k in ROWS}, {c: delta(k1, k2) for c, k1, k2 in CON},
                    {g: delta(CON[0][1], CON[0][2], np.where(f)[0]) for g, f in (("small", area < 0.05), ("not small", area >= 0.05))}, len(ids))
    L += ["## 1. mIoU\n", "| Read-out | " + " | ".join(f"{n} ({tabs[n][3]})" for n in tabs) + " |", "|---|" + "---:|" * len(tabs)]
    L += [f"| {r} | " + " | ".join(f"{tabs[n][0][r]:.3f}" for n in tabs) + " |" for r, _ in ROWS]
    L += ["\n## 2. Differences [95%]\n", "| Contrast | " + " | ".join(tabs) + " |", "|---|" + "---|" * len(tabs)]
    L += [f"| {c} | " + " | ".join("{:+.3f} [{:+.3f}, {:+.3f}]".format(*tabs[n][1][c]) for n in tabs) + " |" for c, _, _ in CON]
    L += ["\n## 3. U-R2 + g − R2 + g by size\n"] + [f"- {n}, {g}: " + "{:+.3f} [{:+.3f}, {:+.3f}]".format(*tabs[n][2][g]) for n in tabs for g in ("small", "not small")]
    (ROOT / f"runs/70_unified_graph/result{a.tag}.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("capture"); p.add_argument("--set", required=True, choices=["voc", "coco"])
    p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1); p.add_argument("--limit", type=int, default=0)
    p = sp.add_parser("report"); p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
    a = ap.parse_args(); {"capture": capture, "report": report}[a.cmd](a)
