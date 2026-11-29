#!/usr/bin/env python3
"""Run 66 (owner-requested full run, renyi only): the run 65 variants on ALL generated and real benchmarks.

Real (run 44's items, profiles, pass; as jc_d157): VOC val, Context val, COCO-Object val.
Generated (run 43's regeneration, split and half-split profiles H; as jc_d158): VOC-Sim, COCO-Cap, both halves.
Seeds u- (no gate) and the gated seed (uL real / uHL generated, MK4-LR, gamma 1). From one pass / regeneration:
  V0  two head-wise steps on the 64 x 64 self-attention (paper 2's method)
  D1  walk on the mean of up_blocks.3.attentions.{0,1,2} attn1 at temperature 0.6 (generated: also the 11 calls)
  R2  re-seeding walk: r0 = mm(D1); twice r <- mm(walk(max(s, [r >= 0.55])))
Read-outs (score step): raw (min-max, 0.55); +g = guided filter on the full-resolution map (gray image guide,
radius 2% of the short side, eps 1e-3; run 65 lab 13), then 0.55; +crf = run 43/44's DenseCRF on the raw mask.

capture-real --set voc|context|coco ; capture-gen --set voc|coco ; score --dom real|gen --set ... ; report
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
W = Path(os.environ.get("D166_WORK", "/home/shafa/sg_comp/jc_d166"))
OUT = ROOT / "runs/66_full_variants"
TAU, ALPHA, NIT, THR = 0.6, 0.9, 60, 0.55
UP = [f"up_blocks.3.attentions.{i}.transformer_blocks.0.attn1" for i in range(3)]
PROPS = ("seed", "V0", "D1", "R2")
GUIDED = tuple(os.environ.get("D166_GUIDED", "V0,D1,R2").split(",")); CRF = tuple(os.environ.get("D166_CRF", "V0,R2").split(","))
CRF_SEEDS = tuple(os.environ.get("D166_CRF_SEEDS", "uL").split(","))   # run 71 sets these; defaults = run 66


# ---------------------------------------------------------------- shared map code
def graph(pairs):
    import torch
    G = 0
    for q, k in pairs:
        q, k = q.cuda().float(), k.cuda().float()
        G = G + torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (TAU * math.sqrt(q.shape[-1])), dim=-1)
    return G / len(pairs)


def walk(G, S):
    """S [B, 4096] -> [B, 4096]"""
    import torch
    x = S.float().T[None].expand(G.shape[0], -1, -1).contiguous(); r = torch.zeros_like(x)
    for n in range(1, NIT + 1):
        x = torch.bmm(G, x); r += (ALPHA ** n) * x
    return r.mean(0).T


def mmb(x):
    lo, hi = x.min(-1, keepdim=True).values, x.max(-1, keepdim=True).values
    return (x - lo) / (hi - lo).clamp_min(1e-12)


def d1_r2(G, S):
    """S [B, 4096] min-maxed seeds -> (D1 [B, 4096], R2 [B, 4096])"""
    import torch
    d1 = mmb(walk(G, S)); r = d1
    for _ in range(2):
        r = mmb(walk(G, torch.maximum(S, (r >= THR).float())))
    return d1, r


def guided(p, rgb, rf=0.02, eps=1e-3):
    """p full-res map in [0, 1] (numpy), rgb uint8 H x W x 3 -> min-maxed filtered map (numpy)."""
    import torch
    import torch.nn.functional as F
    P = torch.from_numpy(np.ascontiguousarray(p, np.float32)); I = torch.from_numpy(np.ascontiguousarray(rgb)).float().mean(-1) / 255
    r = max(1, round(rf * min(p.shape)))
    box = lambda x: F.avg_pool2d(x[None, None], 2 * r + 1, stride=1, padding=r, count_include_pad=False)[0, 0]
    mI, mp = box(I), box(P); a = (box(I * P) - mI * mp) / (box(I * I) - mI * mI + eps); b = mp - a * mI
    q = box(a) * I + box(b); q = (q - q.min()) / (q.max() - q.min()).clamp_min(1e-12)
    return q.numpy()


# ---------------------------------------------------------------- capture: real (as jc_d157)
def capture_real(a):
    import torch
    from PIL import Image
    from src.segmentation.sg25_sa import _attention, _apply
    import jc_ours44 as O44
    from jc_real44 import WORK as W44
    R, R37, G36, M, DEV = O44.R, O44.R37, O44.G36, O44.M, O44.DEV
    pipe, rec = R.load(); Wm = R.word_map()
    P42 = torch.load(O44.O.WORK / "fit.pt", weights_only=False)["fit"]["20"]
    P44 = torch.load(O44.WORK / "fit44.pt", weights_only=False)["fit"] if a.set == "context" else {"mo": {}, "neg": {}}
    P = M.to_dev({"mo": {**P42["mo"], **P44["mo"]}, "neg": {**P42["neg"], **P44["neg"]}})
    it = [x for x in json.loads((W44 / "items.json").read_text())[a.set] if x["primary"]][a.shard::a.num_shards]
    it = it[:a.limit] if a.limit else it
    out = W / f"cap_real_{a.set}"; out.mkdir(parents=True, exist_ok=True); checked = False
    w_u = torch.full((len(R.CA_IDX),), 1 / len(R.CA_IDX), device=DEV)
    with torch.no_grad():
        for x in it:
            o = out / f"{x['id']}.npz"
            if o.exists():
                continue
            t0 = time.perf_counter(); key, word = O44.keyword(a.set, x["cls"], Wm)
            path = O44.COCO / x["path"] if a.set == "coco" else ROOT / x["path"]
            R.one_pass(pipe, rec, np.asarray(Image.open(path).convert("RGB")), f"A photograph of a {word}", word)
            Q = R.qbar(rec); res = {m: math.isqrt(q.shape[0]) for m, q in Q.items()}
            base = {m: g for m, q in Q.items() if (g := R37.g_mk4(P, key, m, q)) is not None}
            L = G36.consensus(base, {m: (1.0 if res[m] < 64 else 0.0) for m in base}) if base else {}
            S = torch.stack([R.make_seed(rec, w_u, None).float().reshape(-1),
                             R.make_seed(rec, w_u, R37.powered(L, Q, 1.0)).float().reshape(-1)])
            S = mmb(S); H64 = _attention(rec.grid_qk[64], 64)
            V0 = torch.stack([_apply(H64, _apply(H64, s)).mean(0).reshape(-1) for s in S])
            G = graph([rec.pair_qk[m] for m in UP]); D1, R2 = d1_r2(G, S); del G
            maps = {"seed": S, "V0": V0, "D1": D1, "R2": R2}
            if not checked:
                f57 = Path("/home/shafa/sg_comp") / "jc_real44" / "d157" / f"cap_{a.set}" / f"{x['id']}.npz"
                for cand in (f57, W44 / "d157" / f"cap_{a.set}" / f"{x['id']}.npz"):
                    if cand.exists():
                        z = np.load(cand); n57 = [str(n) for n in z["names"]]; zz = z["maps"][n57.index("uL|D1")].astype(np.float32).reshape(-1)
                        zz = (zz - zz.min()) / max(zz.max() - zz.min(), 1e-12)
                        print(f"check {x['id']}: uL D1 vs run 57, max |diff| {np.abs(zz - D1[1].cpu().numpy()).max():.1e}", flush=True); break
                checked = True
            arr = np.stack([maps[p][i].float().cpu().numpy().reshape(64, 64) for i in range(2) for p in PROPS])
            names = [f"{s}|{p}" for s in ("u-", "uL") for p in PROPS]
            assert np.isfinite(arr).all()
            tmp = o.with_name(o.stem + ".tmp.npz")
            np.savez(tmp, maps=arr.astype(np.float16), names=np.array(names), cls=x["cls"], miss=len(Q) - len(base), area=float(x["area"]))
            os.replace(tmp, o)
            print(f"[d166:{a.set}] {x['id']} {x['cls']} {time.perf_counter() - t0:.1f}s", flush=True)
            rec.clear(); del H64; torch.cuda.empty_cache()


# ---------------------------------------------------------------- capture: generated (as jc_d158 / jc_d164)
def capture_gen(a):
    import torch
    import jc_d158 as D
    E = D.E; G38, G36, T, J, AB, M = E.G38, E.G36, E.T, E.J, E.AB, E.M
    rt = J.make_runtime(G36.MODEL); md = rt["modules"]; assert md[64] == UP[2]
    rt["recorder_class"].extra_sa = (md[16], md[32], UP[0], UP[1])
    FIT = torch.load(E.WORK / "fit.pt", weights_only=False); Sp = E.load_split("")
    out = W / f"cap_gen_{a.set}"; out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in E.nr.rows(a.set) if r["image_id"] in Sp][a.shard::a.num_shards]
    rows = rows[:a.limit] if a.limit else rows
    with torch.no_grad():
        for row in rows:
            iid = row["image_id"]; o = out / f"{iid}.npz"
            if o.exists():
                continue
            t0 = time.perf_counter(); x = Sp[iid]; rec, sample = J.generate(rt, row, a.set); lab = AB.label(row)
            sa = {16: rec.multiscale_qk[md[16]], 32: rec.multiscale_qk[md[32]], 64: rec.sa_qk}
            pairs = list(rec.multiscale_qk[UP[0]]) + list(rec.multiscale_qk[UP[1]]) + list(rec.sa_qk); assert len(pairs) == 33
            Q = {m: q.to(E.DEV) for m, q in T.qbar(rec).items()}; Tw, Tu = G38.tsums(rec)
            mres = {m: math.isqrt(q.shape[0]) for m, q in Q.items()}; base = {}
            for m, q in Q.items():
                mo, C = E.profile_for(FIT, "H", iid, x, lab, m)
                if mo is not None and C is not None:
                    base[m] = M.g_multi(q, mo.to(E.DEV), C.to(E.DEV))
            lr = G36.consensus(base, {m: (1.0 if mres[m] < 64 else 0.0) for m in base})
            seeds = torch.stack([G38.make_seed(Tu), G38.make_seed(Tu, G38.powered(lr, Q, E.GAMMA))]).float()
            V0, _ = G38.propagate(sa, seeds); S = mmb(seeds.reshape(2, -1))
            G = graph(pairs); D1, R2 = d1_r2(G, S); del G
            maps = {"seed": S, "V0": V0.reshape(2, -1), "D1": D1, "R2": R2}
            arr = np.stack([maps[p][i].float().cpu().numpy().reshape(64, 64) for i in range(2) for p in PROPS])
            names = [f"{s}|{p}" for s in ("u-", "uL") for p in PROPS]
            assert np.isfinite(arr).all()
            tmp = o.with_name(o.stem + ".tmp.npz")
            np.savez(tmp, maps=arr.astype(np.float16), names=np.array(names), cls=lab, truth=np.asarray(sample.target_mask, bool),
                     image=np.asarray(sample.generated_image, np.uint8), half=x["half"], wi=x["wi"])
            os.replace(tmp, o)
            print(f"[d166:gen-{a.set}] {iid} {lab} {time.perf_counter() - t0:.1f}s", flush=True)
            J.cleanup(rt, rec, sample); del pairs, sa; torch.cuda.empty_cache()


# ---------------------------------------------------------------- score
def _readouts(z, truth, valid, other, rgb, cc, st, THRG, crf):
    res = {}
    for i, nm in enumerate(str(n) for n in z["names"]):
        v = st.up(st.mm(z["maps"][i].astype(np.float32)), truth.shape)
        res[f"{nm}|raw"] = cc.counts(v[None] >= THRG[:, None, None], truth, valid, other)
        s, p = nm.split("|")
        if p in GUIDED:
            g = guided(v, rgb); res[f"{nm}|g"] = cc.counts(g[None] >= THRG[:, None, None], truth, valid, other)
        if p in CRF and s in CRF_SEEDS:
            res[f"{nm}|crf"] = cc.counts(crf(rgb, v >= THR).astype(bool)[None], truth, valid, other)[0]
    return res


def score_one(job):
    dom, s, x, o = job; o = Path(o)
    if o.exists():
        return
    import torch
    torch.set_num_threads(1)
    import jc_score44 as S44
    from PIL import Image
    from src.segmentation.ovam_full import _import_densecrf, apply_ovam_densecrf
    st, cc, THRG = S44.st, S44.cc, S44.THR
    _import_densecrf(st.CRF_SITE); crf = lambda rgb, m: apply_ovam_densecrf(rgb, m, st.CRF_SITE)
    if dom == "real":
        truth, valid, other = S44.truth_of(s, x)
        p = ROOT / "datasets/coco2017" / x["path"] if s == "coco" else ROOT / x["path"]
        rgb = np.asarray(Image.open(p).convert("RGB"), np.uint8); z = np.load(W / f"cap_real_{s}" / f"{x['id']}.npz")
        res = {"cls": x["cls"], "img": str(x["img"]), "area": x["area"]}
    else:
        z = np.load(x); truth = z["truth"].astype(bool); valid = np.ones_like(truth); other = np.zeros_like(truth); rgb = z["image"]
        res = {"cls": str(z["cls"]), "img": Path(x).stem, "area": float(truth.mean()), "wi": bool(z["wi"]), "half": str(z["half"])}
    res.update(_readouts(z, truth, valid, other, rgb, cc, st, THRG, crf))
    tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **res); os.replace(tmp, o)


def score(a):
    from multiprocessing import get_context
    out = W / f"scores_{a.dom}_{a.set}"; out.mkdir(parents=True, exist_ok=True)
    if a.dom == "real":
        from jc_real44 import WORK as W44
        X = [x for x in json.loads((W44 / "items.json").read_text())[a.set] if x["primary"]]
        jobs = [("real", a.set, x, str(out / f"{x['id']}.npz")) for x in X if (W / f"cap_real_{a.set}" / f"{x['id']}.npz").exists()]
    else:
        fs = sorted(f for f in (W / f"cap_gen_{a.set}").glob("*.npz") if ".tmp" not in f.name)
        jobs = [("gen", a.set, str(f), str(out / f.name)) for f in fs]
    jobs = jobs[:a.limit] if a.limit else jobs
    with get_context("fork").Pool(a.workers) as p:
        for _ in p.imap_unordered(score_one, jobs, chunksize=8):
            pass
    print(f"scored {len(jobs)} of {a.dom} {a.set}", flush=True)


# ---------------------------------------------------------------- report
def report(a):
    import jc_score44 as S44
    O, T55 = S44.O, S44.T55
    import jc_eval43 as E
    from jc_real44 import WORK as W44
    def load(dom, s):
        fs = sorted(f for f in (W / f"scores_{dom}_{s}").glob("*.npz") if ".tmp" not in f.name); Z = [np.load(f) for f in fs]
        S = {"id": np.array([f.stem for f in fs]), "cls": np.array([str(z["cls"]) for z in Z]), "grp": np.array([str(z["img"]) for z in Z]),
             "area": np.array([float(z["area"]) for z in Z])}
        if dom == "gen":
            S["wi"] = np.array([bool(z["wi"]) for z in Z])
        for k in sorted({k for z in Z for k in z.files if "|" in k}):
            S[k] = np.stack([z[k] for z in Z])
        base = (W44 / f"scores_{s}") if dom == "real" else None
        for i, xid in enumerate(S["id"]):                    # published-baseline rows on the same items (descriptive)
            for b in (("nerve|own", "iseg|own") if dom == "real" else ("nerve", "sclip")):
                f = base / f"{xid}.npz" if dom == "real" else E.WORK / b / s / f"{xid}.npz"
                if dom == "real" and f.exists():
                    z = np.load(f)
                    if b in z.files: S.setdefault(f"base:{b}", [None] * len(S["id"]))[i] = z[b]
        for k in [k for k in S if k.startswith("base:")]:
            if all(v is not None for v in S[k]): S[k] = np.stack(S[k])
            else: del S[k]
        return S
    sets = [("gen", "voc", "VOC-Sim"), ("gen", "coco", "COCO-Cap"), ("real", "voc", "PASCAL VOC"), ("real", "context", "PASCAL Context"),
            ("real", "coco", "COCO-Object")]
    D = {}
    for dom, s, nm in sets:
        S = load(dom, s)
        if len(S["id"]):
            D[nm] = S
    P = lambda S, k: S[k][:, T55] if S[k].ndim == 3 else S[k]
    def stat(S, B, k):
        return B.stat(P(S, k))
    L = ["# Run 66: re-seeding and edge refinement on all benchmarks (`PLAN.md`)\n",
         "Class-macro mIoU at 0.55; paired photo / image bootstrap (" + str(a.boot) + "). Gated seed unless marked 'no gate'. "
         + "; ".join(f"{nm}: {len(S['id'])} items" for nm, S in D.items()) + ".\n", "## 1. mIoU\n",
         "| Read-out | " + " | ".join(D) + " |", "|---|" + "---:|" * len(D)]
    rows = [("V0 (paper 2)", "uL|V0|raw"), ("V0 + guided filter", "uL|V0|g"), ("V0 + DenseCRF", "uL|V0|crf"), ("D1", "uL|D1|raw"),
            ("D1 + guided filter", "uL|D1|g"), ("R2 (re-seeding)", "uL|R2|raw"), ("R2 + guided filter", "uL|R2|g"),
            ("R2 + DenseCRF", "uL|R2|crf"), ("no gate: V0", "u-|V0|raw"), ("no gate: R2", "u-|R2|raw"), ("no gate: R2 + guided", "u-|R2|g"),
            ("gated seed only", "uL|seed|raw"), ("NERVE (run 44)", "base:nerve|own"), ("iSeg (run 44)", "base:iseg|own")]
    BS = {nm: O.Boot(S, a.boot) for nm, S in D.items()}
    for lab, k in rows:
        L.append(f"| {lab} | " + " | ".join(f"{stat(S, BS[nm], k)[0]:.3f}" if k in S else "—" for nm, S in D.items()) + " |")
    L += ["\n## 2. Differences [95%]\n", "| Contrast | " + " | ".join(D) + " |", "|---|" + "---|" * len(D)]
    for lab, x, y in (("R2 − V0", "uL|R2|raw", "uL|V0|raw"), ("R2 + g − V0", "uL|R2|g", "uL|V0|raw"), ("R2 + g − V0 + g", "uL|R2|g", "uL|V0|g"),
                      ("R2 − D1", "uL|R2|raw", "uL|D1|raw"), ("D1 − V0", "uL|D1|raw", "uL|V0|raw"), ("V0 + g − V0", "uL|V0|g", "uL|V0|raw"),
                      ("R2 + crf − V0 + crf", "uL|R2|crf", "uL|V0|crf"), ("R2 + g − NERVE", "uL|R2|g", "base:nerve|own")):
        cells = []
        for nm, S in D.items():
            if x in S and y in S:
                A, C = stat(S, BS[nm], x), stat(S, BS[nm], y); d = A[1] - C[1]
                cells.append(f"{A[0] - C[0]:+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]")
            else:
                cells.append("—")
        L.append(f"| {lab} | " + " | ".join(cells) + " |")
    L.append("\n## 3. Small (< 5% of the image) / not small: R2 + g − V0\n")
    for nm, S in D.items():
        for lab, sel in (("small", S["area"] < 0.05), ("not small", S["area"] >= 0.05)):
            if sel.sum() > 10:
                Ss = {k: (v[sel] if isinstance(v, np.ndarray) and len(v) == len(sel) else v) for k, v in S.items()}
                B = O.Boot(Ss, a.boot); A, C = stat(Ss, B, "uL|R2|g"), stat(Ss, B, "uL|V0|raw")
                L.append(f"- {nm}, {lab} ({int(sel.sum())}): {A[0] - C[0]:+.3f} [{np.percentile(A[1] - C[1], 2.5):+.3f}, {np.percentile(A[1] - C[1], 97.5):+.3f}]")
    if "COCO-Cap" in D:
        S = D["COCO-Cap"]
        for lab, sel in (("word in prompt", S["wi"]), ("word not in prompt", ~S["wi"])):
            Ss = {k: (v[sel] if isinstance(v, np.ndarray) and len(v) == len(sel) else v) for k, v in S.items()}
            B = O.Boot(Ss, a.boot); A, C = stat(Ss, B, "uL|R2|g"), stat(Ss, B, "uL|V0|raw")
            L.append(f"- COCO-Cap, {lab} ({int(sel.sum())}): R2 + g {A[0]:.3f}, V0 {C[0]:.3f}, Δ {A[0] - C[0]:+.3f} [{np.percentile(A[1] - C[1], 2.5):+.3f}, {np.percentile(A[1] - C[1], 97.5):+.3f}]")
    txt = "\n".join(L) + "\n"; print(txt); OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result{a.tag}.md").write_text(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("capture-real", "capture-gen", "score"):
        p = sp.add_parser(c); p.add_argument("--set", required=True, choices=["voc", "context", "coco"])
        p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1)
        p.add_argument("--limit", type=int, default=0); p.add_argument("--workers", type=int, default=16)
        p.add_argument("--dom", choices=["real", "gen"], default="real")
    p = sp.add_parser("report"); p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
    a = ap.parse_args(); {"capture-real": capture_real, "capture-gen": capture_gen, "score": score, "report": report}[a.cmd](a)
