#!/usr/bin/env python3
"""Run 68, generated part (descriptive, label-free): a joint attribution prompt from the generation caption.
For every COCO-Cap image whose generation caption mentions another of the 20 VOC classes (run 43's split 'mention',
both halves), ONE regeneration (run 43's window, half-split profiles H, MK4-LR gamma 1, as jc_d166 capture-gen) gives:
  uL|R2   paper 2's method: seed from the recorded attribution key (the class word alone)
  uL|JT   the same, but the seed's target attention comes from the joint attribution text
          "<class> and <c2> and ... and <cn>" (caption-mentioned VOC classes, split order), computed on the SAME
          recorded queries; own gate, same graph, same re-seeding.
Images whose caption mentions no other VOC class have JT = R2 by construction (VOC-Sim: all of them).
capture --shard k --num-shards n ; score   -> <W>/{cap,scores}/<iid>.npz"""
from __future__ import annotations
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import jc_d166 as D66  # noqa: E402
W = Path(os.environ.get("D168_WORK", "/home/shafa/sg_comp/jc_d168"))


def rows_with_comp():
    import jc_d158 as D
    E = D.E; Sp = E.load_split(""); C = list(E.CLASSES); out = []
    for r in E.nr.rows("coco"):
        x = Sp.get(r["image_id"])
        if x is None: continue
        comp = [C[i] for i, v in enumerate(x["mention"]) if v and C[i] != x["cls"]]
        if comp: out.append((r, comp))
    return out


def capture(a):
    import torch
    import jc_d158 as D
    E = D.E; G38, G36, T, J, AB, M = E.G38, E.G36, E.T, E.J, E.AB, E.M
    rt = J.make_runtime(G36.MODEL); md = rt["modules"]; pipe = rt["pipe"]; tok = pipe.tokenizer
    rt["recorder_class"].extra_sa = (md[16], md[32], D66.UP[0], D66.UP[1])
    FIT = torch.load(E.WORK / "fit.pt", weights_only=False); Sp = E.load_split("")
    out = W / "cap"; out.mkdir(parents=True, exist_ok=True)
    R = rows_with_comp()[a.shard::a.num_shards]; R = R[:a.limit] if a.limit else R
    with torch.no_grad():
        for row, comp in R:
            iid = row["image_id"]; o = out / f"{iid}.npz"
            if o.exists(): continue
            t0 = time.perf_counter(); x = Sp[iid]; rec, sample = J.generate(rt, row, "coco"); lab = AB.label(row)
            words = [lab] + comp; words = [w.replace("_", " ") for w in words]
            text = " and ".join(words); single = row["attribution_prompt"]
            from src.segmentation.attention_aggregation import find_token_subsequence
            ids = tok(text, padding="max_length", max_length=77, truncation=True)["input_ids"]
            pos = find_token_subsequence(ids, tok(words[0], add_special_tokens=False)["input_ids"]); assert list(pos)[0] == 1, (text, pos)
            pe1, _ = pipe.encode_prompt(prompt=single, device=E.DEV, num_images_per_prompt=1, do_classifier_free_guidance=False)
            peJ, _ = pipe.encode_prompt(prompt=text, device=E.DEV, num_images_per_prompt=1, do_classifier_free_guidance=False)
            KJ, chk = {}, 0.0
            for step, name, q, kst, mask, scale in rec.ca_store:
                if name in KJ: continue
                mod = pipe.unet.get_submodule(name); h = kst.shape[0]
                k1 = mod.to_k(pe1.to(mod.to_k.weight.dtype))[0].view(77, h, -1).transpose(0, 1)
                chk = max(chk, float((k1.float() - kst.float()).abs().max() / kst.float().abs().max()))
                KJ[name] = mod.to_k(peJ.to(mod.to_k.weight.dtype))[0].view(77, h, -1).transpose(0, 1).half()
            assert chk < 2e-2, f"recorded key mismatch {chk}"
            TJ = {}
            for step, name, q, kst, mask, scale in rec.ca_store:
                s = q.float() @ KJ[name].float().transpose(-1, -2) * scale
                TJ[name] = TJ.get(name, 0) + s.softmax(-1)[..., list(pos)].mean(-1).mean(0) / 31
            pairs = list(rec.multiscale_qk[D66.UP[0]]) + list(rec.multiscale_qk[D66.UP[1]]) + list(rec.sa_qk); assert len(pairs) == 33
            Q = {m: q.to(E.DEV) for m, q in T.qbar(rec).items()}; Tw, Tu = G38.tsums(rec)
            mres = {m: math.isqrt(q.shape[0]) for m, q in Q.items()}; base = {}
            for m, q in Q.items():
                mo, C = E.profile_for(FIT, "H", iid, x, lab, m)
                if mo is not None and C is not None:
                    base[m] = M.g_multi(q, mo.to(E.DEV), C.to(E.DEV))
            lr = G36.consensus(base, {m: (1.0 if mres[m] < 64 else 0.0) for m in base}); gate = G38.powered(lr, Q, E.GAMMA)
            S = D66.mmb(torch.stack([G38.make_seed(Tu, gate), G38.make_seed(TJ, gate)]).float().reshape(2, -1))
            G = D66.graph(pairs); _, R2 = D66.d1_r2(G, S); del G
            arr = R2.float().cpu().numpy().reshape(2, 64, 64); assert np.isfinite(arr).all()
            tmp = o.with_name(o.stem + ".tmp.npz")
            np.savez(tmp, maps=arr.astype(np.float16), names=np.array(["uL|R2", "uL|JT"]), cls=lab, truth=np.asarray(sample.target_mask, bool),
                     image=np.asarray(sample.generated_image, np.uint8), half=x["half"], wi=x["wi"], text=text, kchk=chk)
            os.replace(tmp, o)
            print(f"[d168] {iid} {text!r} kchk {chk:.1e} {time.perf_counter() - t0:.1f}s", flush=True)
            J.cleanup(rt, rec, sample); del pairs; torch.cuda.empty_cache()


def score(a):
    import jc_score44 as S44
    st, cc, THRG = S44.st, S44.cc, S44.THR
    od = W / "scores"; od.mkdir(parents=True, exist_ok=True)
    for f in sorted((W / "cap").glob("*.npz")):
        if ".tmp" in f.name: continue
        z = np.load(f); truth = z["truth"].astype(bool); valid = np.ones_like(truth); other = np.zeros_like(truth); res = {}
        for i, nm in enumerate(str(n) for n in z["names"]):
            v = st.up(st.mm(z["maps"][i].astype(np.float32)), truth.shape); g = D66.guided(v, z["image"])
            res[nm + "|g"] = cc.counts(g[None] >= THRG[:, None, None], truth, valid, other)
        np.savez(od / f.name, cls=str(z["cls"]), wi=bool(z["wi"]), **res)
    print("scored", len(list(od.glob("*.npz"))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["capture", "score"])
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--num-shards", type=int, default=1); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); {"capture": capture, "score": score}[a.cmd](a)
