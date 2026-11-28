#!/usr/bin/env python3
"""runs/58_d1_generated/PREREG.md: D1 (run 54, confirmed in runs 56-57) vs V0 on run 43's generated benchmarks
(VOC-Sim, COCO-Cap), same regeneration, for paper 2's Table 2 after the owner's switch to D1.

Reuses run 43's split, profiles (H: other half) and NERVE / SCLIP outputs. One regeneration records the 64 x 64
self-attention Q/K of up_blocks.3.attentions.{0,1,2} attn1 at calls 10-20 (the frozen generation window).

  V0  run 43's fine-only two steps on up_blocks.3.attentions.2 attn1, mean over the 11 calls (G38.propagate)
  D1  G = mean over the 11 calls and the 3 layers of softmax(q k^T / (0.6 sqrt(d))), per head;
      r = sum_{n=1..60} 0.9^n G^n s, head-wise, head mean (the real-photo D1 with the calls averaged into the graph)

capture (GPU) -> <W>/{set}{tag}/; score (CPU) -> <W>/{set}{tag}_scores/; report -> runs/58_d1_generated/result{tag}.md
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import jc_eval43 as E  # noqa: E402

G38, G36, M, T, J, AB, cc, st = E.G38, E.G36, E.M, E.T, E.J, E.AB, E.cc, E.st
R, SETS, SETN, CLASSES, THR, T55, DEV, GAMMA = E.R, E.SETS, E.SETN, E.CLASSES, E.THR, E.T55, E.DEV, E.GAMMA
W = Path(os.environ.get("D158_WORK", str(E.WORK / "d158")))
OUT = ROOT / "runs/58_d1_generated"
UP = [f"up_blocks.3.attentions.{i}.transformer_blocks.0.attn1" for i in range(3)]
TAU, ALPHA, NIT = 0.6, 0.9, 60
SEEDS = ("u-", "uHL")
MAPS = tuple(f"{s}|{p}" for s in SEEDS for p in ("seed", "V0", "D1"))
CRF = ("u-|V0", "u-|D1", "uHL|V0", "uHL|D1")


def d1(pairs, seeds):
    """pairs: list of (q, k) [8, 4096, d] over calls and layers; seeds [B, 64, 64] -> [B, 64, 64]."""
    G = 0
    for q, k in pairs:
        q, k = q.to(DEV).float(), k.to(DEV).float()
        G = G + torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (TAU * math.sqrt(q.shape[-1])), dim=-1)
    G = G / len(pairs)
    x = seeds.float().reshape(seeds.shape[0], -1).T[None].expand(G.shape[0], -1, -1).contiguous(); r = torch.zeros_like(x)
    for n in range(1, NIT + 1):
        x = torch.bmm(G, x); r += (ALPHA ** n) * x
    del G
    return r.mean(0).T.reshape(-1, 64, 64)


@torch.no_grad()
def capture(a):
    from PIL import Image
    rt = J.make_runtime(G36.MODEL); md = rt["modules"]
    if md[64] != UP[2]:
        raise ValueError(f"fine module {md[64]} is not {UP[2]}")
    rt["recorder_class"].extra_sa = (md[16], md[32], UP[0], UP[1])      # record the two other decoder 64 x 64 layers too
    FIT = torch.load(E.WORK / f"fit{a.tag}.pt", weights_only=False); Sp = E.load_split(a.tag)
    out = W / f"{a.set}{a.tag}"; out.mkdir(parents=True, exist_ok=True)
    rows = E.my_rows(a)
    if a.max_capture:
        rows = rows[:a.max_capture]
    checked = False
    for row in rows:
        iid = row["image_id"]; o = out / f"{iid}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); x = Sp[iid]; rec, sample = J.generate(rt, row, a.set); lab = AB.label(row)
        sa = {16: rec.multiscale_qk[md[16]], 32: rec.multiscale_qk[md[32]], 64: rec.sa_qk}
        pairs = list(rec.multiscale_qk[UP[0]]) + list(rec.multiscale_qk[UP[1]]) + list(rec.sa_qk)
        if len(pairs) != 33 or any(p[0].shape != (8, 4096, p[0].shape[-1]) for p in pairs):
            raise ValueError(f"{iid}: expected 3 layers x 11 calls of 64 x 64 Q/K, got {len(pairs)}")
        Q = {m: q.to(DEV) for m, q in T.qbar(rec).items()}; Tw, Tu = G38.tsums(rec)
        mres = {m: math.isqrt(q.shape[0]) for m, q in Q.items()}; base = {}
        for m, q in Q.items():
            mo, C = E.profile_for(FIT, "H", iid, x, lab, m)
            if mo is None or C is None:
                continue
            base[m] = M.g_multi(q, mo.to(DEV), C.to(DEV))
        lr = G36.consensus(base, {m: (1.0 if mres[m] < 64 else 0.0) for m in base})
        seeds = torch.stack([G38.make_seed(Tu), G38.make_seed(Tu, G38.powered(lr, Q, GAMMA))]).float()
        V0, _ = G38.propagate(sa, seeds)
        D = d1(pairs, seeds)
        maps = torch.stack([seeds, V0, D], 1).reshape(-1, 64, 64).cpu().numpy()
        if not np.isfinite(maps).all():
            raise ValueError(f"non-finite map for {iid}")
        f43 = E.WORK / a.set / f"{iid}.npz"; d43 = float("nan"); dpng = float("nan")
        img = np.asarray(sample.generated_image, np.uint8)
        if f43.exists():                       # run 43's saved maps / image (another GPU may differ; descriptive)
            z = np.load(f43); n43 = [str(n) for n in z["names"]]; mm = st.mm
            d43 = float(np.abs(mm(z["maps"][n43.index("uHL|V0")].astype(np.float32)) - mm(V0[1].cpu().numpy())).max())
            dpng = float(np.abs(z["image"].astype(np.int16) - img.astype(np.int16)).mean())
        if not checked:                        # D1 recursion check: one layer, one call, tau 1, two terms = V0's direction
            from src.segmentation.sg25_sa import _attention
            H1 = _attention(rec.sa_qk[0], 64); q, k = (t.float() for t in rec.sa_qk[0])
            H2 = torch.softmax(torch.bmm(q, k.transpose(1, 2)) / math.sqrt(q.shape[-1]), -1)
            dh = float((H1 - H2).abs().max()); print(f"check: tau-1 attention vs _attention {dh:.1e}", flush=True); assert dh < 1e-5
            checked = True; del H1, H2
        tmp = o.with_name(o.stem + ".tmp.npz")
        np.savez(tmp, maps=maps.astype(np.float16), names=np.array(MAPS), cls=lab, truth=np.asarray(sample.target_mask, bool),
                 image=img, half=x["half"], wi=x["wi"], miss_H=len(Q) - len(base), d43=d43, dpng=dpng)
        os.replace(tmp, o)
        print(f"[d158:{a.set}] {iid} {x['half']} wi={x['wi']} miss {len(Q) - len(base)} vs run 43: V0 {d43:.1e}, "
              f"png {dpng:.2f} {time.perf_counter() - t0:.1f}s", flush=True)
        J.cleanup(rt, rec, sample); del pairs, sa, D; torch.cuda.empty_cache()


def score_one(job):
    f, o, ds, tag = Path(job[0]), Path(job[1]), job[2], job[3]
    if o.exists():
        return
    torch.set_num_threads(1)
    from src.segmentation.ovam_full import _import_densecrf, apply_ovam_densecrf
    z = np.load(f); truth = z["truth"].astype(bool); valid = np.ones_like(truth); other = np.zeros_like(truth)
    res = {"cls": str(z["cls"]), "half": str(z["half"]), "wi": bool(z["wi"]), "d43": float(z["d43"]), "dpng": float(z["dpng"])}
    X = {}
    for i, nm in enumerate(str(n) for n in z["names"]):
        X[nm] = st.up(st.mm(z["maps"][i].astype(np.float32)), truth.shape)
        res[f"{nm}|raw"] = cc.counts(X[nm][None] >= THR[:, None, None], truth, valid, other)
    _import_densecrf(st.CRF_SITE)
    for nm in CRF:
        res[f"{nm}|crf"] = cc.counts(apply_ovam_densecrf(z["image"], X[nm] >= THR[T55], st.CRF_SITE).astype(bool)[None],
                                     truth, valid, other)[0]
    for b in ("nerve", "sclip"):               # run 43's baselines on its own regeneration of the same prompt and seed
        fb = E.WORK / f"{b}{tag}" / ds / f.name
        if fb.exists():
            res[f"r43:{b}|own"] = cc.counts(np.load(fb)["own"].astype(bool)[None], truth, valid, other)[0]
    f43 = E.WORK / f"{ds}{tag}_scores" / f.name
    if f43.exists():
        z4 = np.load(f43)
        for k in ("uHL|V0|raw", "uHL|V0|crf", "u-|V0|raw"):
            if k in z4.files:
                res[f"r43:{k}"] = z4[k]
    tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **res); os.replace(tmp, o)


def score(a):
    jobs = []
    for ds in SETS:
        sc = W / f"{ds}{a.tag}_scores"; sc.mkdir(parents=True, exist_ok=True)
        jobs += [(str(f), str(sc / f.name), ds, a.tag) for f in sorted((W / f"{ds}{a.tag}").glob("*.npz")) if ".tmp" not in f.name]
    G38._run_pool(jobs, score_one, a.workers)
    print(f"scored {len(jobs)} images", flush=True)


def load(ds, tag):
    fs = sorted(f for f in (W / f"{ds}{tag}_scores").glob("*.npz") if ".tmp" not in f.name); Z = [np.load(f) for f in fs]
    S = {"id": np.array([f.stem for f in fs]), "grp": np.array([f.stem for f in fs]), "cls": np.array([str(z["cls"]) for z in Z]),
         "wi": np.array([bool(z["wi"]) for z in Z]), "d43": np.array([float(z["d43"]) for z in Z]),
         "dpng": np.array([float(z["dpng"]) for z in Z])}
    for k in sorted(set.intersection(*[set(z.files) for z in Z])):
        if "|" in k:
            S[k] = np.stack([z[k] for z in Z])
    return S


def report(a):
    Sall = {ds: load(ds, a.tag) for ds in SETS}
    exp = {ds: sum(x["ds"] == ds for x in E.load_split(a.tag).values()) for ds in SETS}
    for ds in SETS:
        if not a.partial and len(Sall[ds]["id"]) != exp[ds]:
            raise SystemExit(f"{ds}: {len(Sall[ds]['id'])} scored of {exp[ds]}")
    sub = lambda S, mk: {k: (v[mk] if isinstance(v, np.ndarray) else v) for k, v in S.items()}
    SUB = {"VOC-Sim": Sall["voc"], "COCO-Cap": Sall["coco"], "COCO-Cap, word in prompt": sub(Sall["coco"], Sall["coco"]["wi"]),
           "COCO-Cap, word not in prompt": sub(Sall["coco"], ~Sall["coco"]["wi"])}
    BS = {k: R.Boot(v, a.boot) for k, v in SUB.items()}
    P = lambda k, key: SUB[k][key][:, T55] if SUB[k][key].ndim == 3 else SUB[k][key]
    m = lambda k, key: BS[k].stat(P(k, key))
    def ci(k, x, y):
        if x not in SUB[k] or y not in SUB[k]:
            return None
        A, B = m(k, x), m(k, y)
        return A[0] - B[0], float(np.percentile(A[1] - B[1], 2.5)), float(np.percentile(A[1] - B[1], 97.5))
    f3 = lambda d: "—" if d is None else f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]"
    rd = lambda d: "**helps**" if d[1] > 0 else "**hurts**" if d[2] < 0 else "not resolved"
    L = []; w = L.append
    w("# Run 58: D1 vs V0 on the generated benchmarks (`PREREG.md`)\n")
    w(f"One regeneration of run 43's images: VOC-Sim {len(SUB['VOC-Sim']['id'])}, COCO-Cap {len(SUB['COCO-Cap']['id'])} "
      f"(word in prompt {len(SUB['COCO-Cap, word in prompt']['id'])}, not {len(SUB['COCO-Cap, word not in prompt']['id'])}). "
      f"Run 43's split and half-split profiles, MK4-LR γ 1, fixed 0.55. Class-macro mIoU, 95% paired image bootstrap ({a.boot}).\n")
    w("## 1. Primary: D1 − V0 (gated, raw 0.55)\n")
    w("| Set | V0 | D1 | Δ [95%] | reading |\n|---|---:|---:|---|---|")
    for k in ("VOC-Sim", "COCO-Cap"):
        d = ci(k, "uHL|D1|raw", "uHL|V0|raw")
        w(f"| {k} | {m(k, 'uHL|V0|raw')[0]:.3f} | {m(k, 'uHL|D1|raw')[0]:.3f} | {f3(d)} | {rd(d)} |")
    w("\n## 2. Paper Table 2 rows (mIoU)\n")
    w("| Row | " + " | ".join(SUB) + " |\n|---|" + "---:|" * len(SUB))
    for lab, key in (("No gate (D1)", "u-|D1|raw"), ("Ours (D1), raw", "uHL|D1|raw"), ("Ours (D1) + DenseCRF", "uHL|D1|crf"),
                     ("No gate (V0)", "u-|V0|raw"), ("V0, raw", "uHL|V0|raw"), ("V0 + DenseCRF", "uHL|V0|crf"),
                     ("No gate (D1) + DenseCRF", "u-|D1|crf"), ("gated seed", "uHL|seed|raw"),
                     ("run 43: V0, raw", "r43:uHL|V0|raw"), ("run 43: V0 + DenseCRF", "r43:uHL|V0|crf"),
                     ("run 43: NERVE", "r43:nerve|own"), ("run 43: SCLIP", "r43:sclip|own")):
        w(f"| {lab} | " + " | ".join(f"{m(k, key)[0]:.3f}" if key in SUB[k] else "—" for k in SUB) + " |")
    w("\n## 3. Differences (descriptive)\n")
    w("| Contrast | " + " | ".join(SUB) + " |\n|---|" + "---|" * len(SUB))
    for lab, x, y in (("D1 − V0 (gated, raw)", "uHL|D1|raw", "uHL|V0|raw"), ("D1 − V0 (+ DenseCRF)", "uHL|D1|crf", "uHL|V0|crf"),
                      ("D1 − V0 (no gate)", "u-|D1|raw", "u-|V0|raw"), ("gate with D1", "uHL|D1|raw", "u-|D1|raw"),
                      ("D1 − run 43's NERVE", "uHL|D1|raw", "r43:nerve|own"), ("D1 + CRF − run 43's NERVE", "uHL|D1|crf", "r43:nerve|own"),
                      ("V0 here − V0 in run 43", "uHL|V0|raw", "r43:uHL|V0|raw")):
        w(f"| {lab} | " + " | ".join(f3(ci(k, x, y)) for k in SUB) + " |")
    w("\n## 4. Regeneration vs run 43\n")
    for ds in SETS:
        S = Sall[ds]
        w(f"- {SETN[ds]}: max |V0 map − run 43's| median {np.nanmedian(S['d43']):.1e}, max {np.nanmax(S['d43']):.1e}; "
          f"mean |pixel − run 43's PNG| median {np.nanmedian(S['dpng']):.2f}.")
    w("\nNERVE and SCLIP rows are run 43's, on run 43's regeneration of the same prompts and seeds (descriptive).\n")
    txt = "\n".join(L) + "\n"; print(txt); OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result{a.tag}.md").write_text(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("capture", "score", "report"):
        p = sp.add_parser(nm); p.add_argument("--tag", default=""); p.add_argument("--workers", type=int, default=16)
        p.add_argument("--set", choices=SETS, default="voc"); p.add_argument("--shard", type=int, default=0)
        p.add_argument("--num-shards", type=int, default=1); p.add_argument("--max-capture", type=int, default=0)
        p.add_argument("--boot", type=int, default=2000)
        p.add_argument("--partial", action="store_true", help="report: smoke, allow missing images")
    a = ap.parse_args(); W.mkdir(parents=True, exist_ok=True)
    {"capture": capture, "score": score, "report": report}[a.cmd](a)
