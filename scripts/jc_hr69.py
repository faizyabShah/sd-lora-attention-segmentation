#!/usr/bin/env python3
"""Run 69 lab 21 (exploratory, real dev photos): does the 64 x 64 attention grid limit us? Each item gets two passes in
the same job: the usual 512 px pass, and a 768 px pass (96 x 96 latent grid, every attention map 1.5x finer), with the
same method end to end (word, profiles, MK4-LR gate gamma 1, uniform seed, D1 graph on the 3 decoder top-level attn1
layers, two re-seeding rounds at 0.55, guided filter, 0.55).
Read-outs: R2g (512), HR768 (768), MS = mean of the two full-resolution maps (multi-scale).
-> /home/shafa/sg_comp/tmp/r69/lab21_real_<shard>.json (lab counts format; analyse with runs/67_iseg_gap/analyse67.py)"""
from __future__ import annotations
import json, math, os, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "runs/65_both_explore"))
UP = [f"up_blocks.3.attentions.{i}.transformer_blocks.0.attn1" for i in range(3)]


def main(shard, nshard, sizes=(512, 768)):
    import torch, torch.nn.functional as F
    from PIL import Image
    import jc_ours44 as O44
    import jc_realvoc as RV
    from lab59_lib import load_dev, Item
    from lib65 import counts, mmt
    from lab13 import gf
    from src.segmentation.attention_aggregation import find_token_subsequence
    R, R37, G36, M, DEV = O44.R, O44.R37, O44.G36, O44.M, O44.DEV
    pipe, rec = R.load(); Wm = R.word_map(); tok = pipe.tokenizer
    P42 = torch.load(O44.O.WORK / "fit.pt", weights_only=False)["fit"]["20"]
    P44 = torch.load(O44.WORK / "fit44.pt", weights_only=False)["fit"]
    PC = M.to_dev({"mo": {**P42["mo"], **P44["mo"]}, "neg": {**P42["neg"], **P44["neg"]}}); PO = M.to_dev({"mo": dict(P42["mo"]), "neg": dict(P42["neg"])})
    X = load_dev()[shard::nshard]; res_all = {}

    def run_pass(img, prompt, word, px):
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None].float().to(DEV) / 127.5 - 1
        x = F.interpolate(x, size=(px, px), mode="bicubic", align_corners=False).clamp(-1, 1)
        z0 = pipe.vae.encode(x).latent_dist.mean * pipe.vae.config.scaling_factor
        eps = torch.randn(z0.shape, generator=torch.Generator(device="cpu").manual_seed(RV.NOISE_SEED)).to(DEV, z0.dtype)
        ac = pipe.scheduler.alphas_cumprod.to(DEV); zt = ac[RV.T_NOISE].sqrt() * z0 + (1 - ac[RV.T_NOISE]).sqrt() * eps
        pe, _ = pipe.encode_prompt(prompt=prompt, device=DEV, num_images_per_prompt=1, do_classifier_free_guidance=False)
        ids = tok(prompt, padding="max_length", max_length=77, truncation=True)["input_ids"]
        rec.target = find_token_subsequence(ids, tok(word, add_special_tokens=False)["input_ids"]); rec.clear()
        pipe.unet(zt, torch.tensor(RV.T_NOISE, device=DEV), encoder_hidden_states=pe.float(), return_dict=False)

    def walk(G, S, a=0.9, nit=60):
        x = S.reshape(1, -1, 1).expand(G.shape[0], -1, -1).contiguous(); r = torch.zeros_like(x)
        for n in range(1, nit + 1):
            x = torch.bmm(G, x); r += (a ** n) * x
        return r.mean(0)[:, 0]

    with torch.no_grad():
        for n, x in enumerate(X):
            t0 = time.perf_counter(); it = Item(x, x["_set"]); col = x["col"]; key, word = O44.keyword(col, x["name"], Wm); P = PC if col == "context" else PO
            img = np.asarray(Image.open(ROOT / x["path"]).convert("RGB")); sh = it.t.shape; full = {}
            for px in sizes:
                run_pass(img, f"A photograph of a {word}", word, px)
                Q = R.qbar(rec); res = {m: math.isqrt(q.shape[0]) for m, q in Q.items()}; top = max(res.values())
                base = {m: g for m, q in Q.items() if (g := R37.g_mk4(P, key, m, q)) is not None}
                L = G36.consensus(base, {m: (1.0 if res[m] < top else 0.0) for m in base}) if base else {}
                gate = R37.powered(L, Q, 1.0) if base else {m: 1.0 for m in Q}
                s = 0
                for m in rec.ca_order:
                    t = rec.ca[m] * gate[m]; r_ = math.isqrt(t.numel())
                    s = s + F.interpolate(t.float().reshape(1, 1, r_, r_), size=(top, top), mode="bilinear", align_corners=False).reshape(-1)
                s = mmt(s)
                if top <= 96:
                    G = None
                    for m in UP:                                   # all heads at once (fits at <= 768 px)
                        q, k = (t.float() for t in rec.pair_qk[m])
                        if G is None: G = torch.zeros(q.shape[0], q.shape[1], q.shape[1], device=q.device)
                        for h in range(q.shape[0]):
                            G[h] += torch.softmax(q[h] @ k[h].T / (0.6 * math.sqrt(q.shape[-1])), -1) / 3
                    assert G.shape[-1] == top * top, (G.shape, top)
                    W = lambda S: walk(G, S)
                else:                                              # one head at a time (896/1024 px on 16 GB)
                    QK = {m: tuple(t.float() for t in rec.pair_qk[m]) for m in UP}; H = QK[UP[0]][0].shape[0]
                    def W(S):
                        acc = 0
                        for h in range(H):
                            Gh = 0
                            for m in UP:
                                q, k = QK[m]; Gh = Gh + torch.softmax(q[h] @ k[h].T / (0.6 * math.sqrt(q.shape[-1])), -1) / 3
                            acc = acc + walk(Gh[None], S); del Gh
                        return acc / H
                r = mmt(W(s))
                for _ in range(2):
                    r = mmt(W(torch.maximum(s, (r >= 0.55).float())))
                G = W = None
                full[px] = mmt(F.interpolate(r.reshape(1, 1, top, top), size=sh, mode="bilinear", align_corners=False)[0, 0])
                rec.clear(); torch.cuda.empty_cache()
            g = {px: gf(v, img, 0.02, 1e-3) for px, v in full.items()}
            o = type("O", (), {})(); o.t, o.valid, o.other = it.t, it.valid, it.other
            res_all[x["id"]] = {"key": x["id"], **{("R2g" if px == 512 else f"HR{px}"): counts(o, g[px]) for px in sizes}}
            if 768 in sizes and 512 in sizes and len(sizes) == 2:
                res_all[x["id"]]["MS"] = counts(o, gf(mmt((full[512] + full[768]) / 2), img, 0.02, 1e-3))
            if n % 20 == 0: print(f"[hr69] {n} {x['id']} {time.perf_counter() - t0:.1f}s", flush=True)
            del it
    Path(f"/home/shafa/sg_comp/tmp/r69/{LAB}_real_{shard}.json").write_text(json.dumps(res_all))


LAB = os.environ.get("HR_LAB", "lab21")
if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), tuple(int(s) for s in sys.argv[3].split(",")) if len(sys.argv) > 3 else (512, 768))
