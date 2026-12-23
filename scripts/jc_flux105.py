#!/usr/bin/env python3
"""Run 105 (runs/105_flux_labelfree_neg/PLAN.md): label-free negatives for NEGATE's gate on FLUX.1-dev.

Everything is run 103's (scripts/jc_flux103.py: blocks d14 d16 d18 s0, features q / o, MK4, seed-level gate) except the
negatives. Positives are fixed to run 103's `walk` (top 5% of the own word's ungated R2 map). Negatives come from the same
profile photo and the same pass as the positives (no absent-word passes):

  wr   walk-rejected: own-word tokens with min-maxed seed >= 0.4 whose ungated R2 map is < 0.55 (the method's own
       background call); at most 5% of the tokens, highest seed first.
  ctx  context: 1% of the tokens with R2 < 0.55, seeded random sample.

Run 103's chosen gate (its fits, absent-word negatives) is a non-eligible reference arm "r103" in the same pass.

emb (copy run 103's) | prof | fit | auc (descriptive, label-using) | dev --stage 3|4 | score | select | cap --src | sem --src
| report | compare | aucreport
"""
from __future__ import annotations

import argparse, json, os, re, shutil, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import jc_r100 as A                                                       # noqa: E402
import jc_flux100 as B                                                    # noqa: E402
import jc_flux101 as F1                                                   # noqa: E402
import jc_flux103 as F3                                                   # noqa: E402

CACHE = Path("/home/shafa/sg_comp")
W = Path(os.environ.get("FX105_WORK", str(CACHE / "jc_flux105")))
OUT = ROOT / os.environ.get("FX105_OUT", "runs/105_flux_labelfree_neg")
W103 = CACHE / "jc_flux103"
GC = F3.GC
GATEB = F3.GATEB
FEATS = ("q", "o")
NEGS = ("wr", "ctx")
FITS = ("N", "F")
HI, THR, KWR, KCTX = 0.4, 0.55, 0.05, 0.01
SEED = 105
R103 = json.loads((W103 / "choice4.json").read_text())["arm"] if (W103 / "choice4.json").exists() else None


def name(x):
    if x["src"] == "none":
        g = "none"
    elif x["src"] == "r103":
        g = f"r103.{x['feat']}.{x['pos']}.{x['fit']}.k{x['gain']:g}.g{x['gamma']:g}"
    else:
        g = f"{x['src']}.{x['feat']}.{x['neg']}.{x['fit']}.k{x['gain']:g}.g{x['gamma']:g}"
    return B.name(x) + "|" + g


def arms_for(stage):
    b = dict(F1.base_arm(), src="none", feat="-", pos="-", neg="-", fit="-", gain=0, gamma=0)
    ref = dict(R103, src="r103", rsrc=R103["src"], neg="aw")
    if stage == 3:
        A_ = [(b, False), (ref, False)] + [(dict(b, src=s, feat=f, pos="walk", neg=n, fit=fi, gain=4, gamma=1), True)
                                           for s in GATEB for f in FEATS for n in NEGS for fi in FITS]
    else:
        c = F1.choice(3)["arm"]
        A_ = [(b, False), (ref, False), (c, True)] + [(dict(c, gain=k, gamma=g), True) for k in F1.GAINS for g in F1.GAMMAS]
    U = {}
    for x, e in A_:
        U.setdefault(name(x), (x, e))
    return list(U.values())


def emb_(a):
    W.mkdir(parents=True, exist_ok=True); shutil.copy(W103 / "emb.pt", W / "emb.pt"); print("[flux105:emb] copied run 103's emb.pt")


# ---------------------------------------------------------------- profiles and fits
def prof(a):
    """own word only: one pass with the walk graph -> positives (top 5% of R2), wr and ctx negatives; q and o at GC."""
    import torch
    from PIL import Image
    import jc_ov42 as O
    import jc_sd92 as S92
    c = F1.base_arm(); pipe, rec = F1.load(); pw, _ = F1.prof_words(); N = B.GRID * B.GRID
    J = S92.prof_jobs(argparse.Namespace(smoke=False, shard=a.shard, num_shards=a.num_shards, limit=0))
    if a.smoke:
        import jc_realvoc as R
        Wm = R.word_map(); ks = {B.key_word(x["col"], x["name"], Wm)[0] for x in B.dev_items()[:2]}
        J = [x for x in J if x["pos42"] in ks or x["pos44"] in ks][:6]
    J = J[: a.limit or None]
    out = W / "prof"; out.mkdir(parents=True, exist_ok=True)
    kp, kw, kc = max(1, round(F1.KPOS * N)), max(1, round(KWR * N)), max(1, round(KCTX * N))
    for x in J:
        o = out / f"{x['img']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); img = np.asarray(Image.open(O.COCO / x["path"]).convert("RGB")); d = {}
        F1.forward(pipe, rec, img, pw(x["own"]), c["sigma"], B.BG[c["gb"]], GC)
        s0 = S92.mm(torch.stack([S92.mm(rec.seed[b][c["typ"]]) for b in B.BG[c["sb"]]]).mean(0))
        G = B.build_graph(rec, c["gs"], c["gb"], c["tau"]); R2 = B.r2(G, s0[None])[0]; del G
        pi = R2.topk(kp).indices
        cand = torch.nonzero((s0 >= HI) & (R2 < THR))[:, 0]
        wi = cand[s0[cand].argsort(descending=True)[:kw]]
        bgi = torch.nonzero(R2 < THR)[:, 0]
        gen = torch.Generator(device="cpu").manual_seed(SEED + int(x["img"]))
        ci = bgi[torch.randperm(len(bgi), generator=gen)[:kc].to(bgi.device)]
        for b in GC:
            for f in FEATS:
                u = F3.feat(rec, b, f)
                for k, idx in (("p.walk", pi), ("n.wr", wi), ("n.ctx", ci)):
                    d[f"{k}.{f}.{b}"] = u[idx].cpu().numpy().astype(np.float16)
        rec.clear(); torch.cuda.empty_cache()
        tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **d); os.replace(tmp, o)
        print(f"[flux105:prof] {x['img']} own {x['own']} wr {len(wi)} ctx {len(ci)} {time.perf_counter() - t0:.1f}s", flush=True)


def fit(a):
    """MK4 per block x feature x negatives x {N, F}; keys (feat, neg, fit) -> mo[(word, block)], neg[(word, block)]."""
    import torch
    import torch.nn.functional as F
    import jc_mneg as M
    _, J = F1.prof_words()
    fs = [W / "prof" / f"{x['img']}.npz" for x in J]
    if a.smoke:
        J, fs = zip(*[(x, f) for x, f in zip(J, fs) if f.exists()])
    miss = [f for f in fs if not f.exists()]; assert not miss, f"{len(miss)} profile files missing"
    od = W / "fit"; od.mkdir(parents=True, exist_ok=True); torch.manual_seed(SEED)
    for b in a.blocks.split(","):
        o = od / f"{b}.pt"
        if o.exists():
            continue
        t0 = time.perf_counter(); Z = defaultdict(list)
        for x, f in zip(J, fs):
            z = np.load(f)
            for k in z.files:
                kind, typ, ft, bb = k.split(".")
                if bb != b or len(z[k]) == 0:
                    continue
                for pv in (x["pos42"], x["pos44"]):
                    if pv:
                        Z[(pv, typ, ft)].append(z[k])
        res = {(f, n, c): {"mo": {}, "neg": {}} for f in FEATS for n in NEGS for c in FITS}; nn = defaultdict(int)
        for (v, typ, ft) in sorted(k for k in Z if k[1] == "walk"):
            u = torch.from_numpy(np.concatenate(Z[(v, "walk", ft)]).astype(np.float32)).cuda()
            mo = u.mean(0); mon = F.normalize(mo, dim=0); tau = float((F.normalize(u, dim=1) @ mon).median())
            for n in NEGS:
                un = Z.get((v, n, ft))
                X = F.normalize(torch.from_numpy(np.concatenate(un).astype(np.float32)).cuda(), dim=1) if un else None
                for c in FITS:
                    res[(ft, n, c)]["mo"][(v, b)] = mo.cpu()
                    if X is None or len(X) < 4:
                        nn[(ft, n, c)] += 1; continue
                    Xc = X
                    if c == "F":
                        kk = (X @ mon) < tau; Xc = X[kk] if int(kk.sum()) >= 4 else X
                    C4, _, _ = M.cluster(Xc, 4); res[(ft, n, c)]["neg"][(v, b)] = C4.cpu()
        tmp = o.with_name(o.stem + ".tmp.pt"); torch.save({"fits": res, "block": b, "nonegs": dict(nn)}, tmp); os.replace(tmp, o)
        nw = len({k[0] for k in Z}); print(f"[flux105:fit] {b}: {nw} words, words without negatives {dict(nn)}, "
                                           f"{time.perf_counter() - t0:.0f}s", flush=True)


_FITS = None


def fits():
    """{(feat, neg, fit): {mo, neg}} for run 105, plus (feat, 'r103', fit) = run 103's walk-positive absent-word fits."""
    global _FITS
    if _FITS is None:
        import torch
        P = defaultdict(lambda: {"mo": {}, "neg": {}})
        for b in GC:
            for src, key in ((W / "fit" / f"{b}.pt", lambda k: k), (W103 / "fit" / f"{b}.pt", lambda k: (k[0], "r103", k[2]) if k[1] == "walk" else None)):
                z = torch.load(src, weights_only=False)["fits"]
                for k, d in z.items():
                    kk = key(k)
                    if kk is None:
                        continue
                    P[kk]["mo"].update({q: v.cuda() for q, v in d["mo"].items()}); P[kk]["neg"].update({q: v.cuda() for q, v in d["neg"].items()})
        _FITS = dict(P)
    return _FITS


# ---------------------------------------------------------------- maps
def compute(pipe, rec, img, key, word, arms):
    """-> ({name: (seed, R2)}, number of gated arms without a fit); one pass for every arm."""
    import torch
    import jc_sd92 as S92
    import jc_sd93 as S93
    c = arms[0]; assert all(B.name(x) == B.name(c) for x in arms)
    blocks = lambda x: GATEB[x["rsrc"]] if x["src"] == "r103" else GATEB[x["src"]]
    gq = sorted({b for x in arms if x["src"] != "none" for b in blocks(x)})
    F1.forward(pipe, rec, img, word, c["sigma"], B.BG[c["gb"]], gq)
    s0 = S92.mm(torch.stack([S92.mm(rec.seed[b][c["typ"]]) for b in B.BG[c["sb"]]]).mean(0))
    gc, S, miss = {}, [], 0
    for x in arms:
        s = s0
        if x["src"] != "none":
            nk = "r103" if x["src"] == "r103" else x["neg"]
            gk = (x["src"], x.get("rsrc"), x["feat"], nk, x["fit"], float(x["gain"]))
            if gk not in gc:
                P = fits()[(x["feat"], nk, x["fit"])]; gs = []
                for b in blocks(x):
                    mo, ng = P["mo"].get((key, b)), P["neg"].get((key, b))
                    if mo is not None and ng is not None:
                        gs.append(S93.g_multi(F3.feat(rec, b, x["feat"]), mo, ng, float(x["gain"])))
                gc[gk] = (sum(gs) / len(gs)).clamp(0, 1) if gs else None
            if gc[gk] is not None:
                s = s0 * gc[gk] ** float(x["gamma"])
            else:
                miss += 1
        S.append(S92.mm(s))
    S = torch.stack(S); G = B.build_graph(rec, c["gs"], c["gb"], c["tau"]); R = B.r2(G, S); del G
    rec.clear(); torch.cuda.empty_cache()
    return {name(x): (S[i], R[i]) for i, x in enumerate(arms)}, miss


def eval_arms():
    c = F1.choice(4)["arm"]
    return [dict(c, src="none", feat="-", pos="-", neg="-", fit="-", gain=0, gamma=0), c]


# ---------------------------------------------------------------- reports
def _retitle(p, swap=False):
    if not p.exists():
        return
    t = p.read_text().replace("Run 101", "Run 105").replace("run 101 stage", "run 105 stage")
    if swap:                                                       # run 105's primary is the gate on Flux (vs Flux no gate)
        t = t.replace("Flux NEGATE − SD 1.5 NEGATE (primary)", "Flux NEGATE − SD 1.5 NEGATE (secondary)", 1)
        t = t.replace("Flux NEGATE − Flux no gate (secondary)", "Flux NEGATE − Flux no gate (primary)", 1)
        m = re.search(r"\*\*Primary: (\w+)\*\* \(lower bound must be > 0\)\. \*\*Secondary: (\w+)\.\*\*", t)
        if m:
            t = t.replace(m.group(0), f"**Primary (vs Flux no gate): {m.group(2)}** (lower bound must be > 0). "
                                      f"**Secondary (vs SD 1.5 NEGATE): {m.group(1)}.**")
    p.write_text(t)


def compare(a):
    """descriptive: run 105 Flux NEGATE − run 103 Flux NEGATE (separate captures), classes-given setting at 0.55."""
    rng = np.random.default_rng(SEED); L = ["\n## Descriptive: run 105 Flux NEGATE − run 103 Flux NEGATE (separate captures)\n",
                                            "| Set | photos | run 103 | run 105 | difference |", "|---|---:|---:|---:|---:|"]
    D, Bs = [], []
    for s in A.SETS:
        fs = sorted(f for f in (W / f"sem_{s}").glob("*.npz") if ".tmp" not in f.name and (W103 / f"sem_{s}" / f.name).exists())
        if not fs:
            continue
        Z = np.stack([np.concatenate([np.load(W103 / f"sem_{s}" / f.name)["c"][1:2], np.load(f)["c"][1:2]]) for f in fs])
        m = A.miou(Z.sum(0))[:, A.I55]; idx = [rng.integers(0, len(Z), len(Z)) for _ in range(a.boot)]
        b = np.stack([A.miou(Z[i].sum(0))[:, A.I55] for i in idx]); D.append(m[1] - m[0]); Bs.append(b[:, 1] - b[:, 0])
        L.append(f"| {s} | {len(fs)} | {100 * m[0]:.1f} | {100 * m[1]:.1f} | {100 * (m[1] - m[0]):+.1f} |")
    if D:
        lo, hi = np.percentile(100 * np.stack(Bs).mean(0), [2.5, 97.5])
        L.append(f"| mean | | | | {100 * np.mean(D):+.1f} [{lo:+.1f}, {hi:+.1f}] |")
    p = OUT / "result.md"; txt = "\n".join(L) + "\n"; print(txt)
    if p.exists():
        p.write_text(p.read_text() + txt)


# ---------------------------------------------------------------- descriptive AUC (run 104's measure, label-using)
VA = [(b, f, n, fi) for b in GC for f in FEATS for n in NEGS for fi in FITS]


def auc(a):
    """run 104's high-seed AUC with run 105's fits: cells P, P+FA, P+new and cos(FA, nearest new centroid) per variant."""
    import torch
    from PIL import Image
    import jc_realvoc as R
    import jc_d102 as D2
    import jc_d104 as D4
    c = F1.base_arm(); Wm = R.word_map(); pipe, rec = D2.load_fx()
    acc = defaultdict(lambda: 0); cnt = defaultdict(lambda: np.zeros(2))
    for f in sorted((D2.W / "scan1").glob("*.pt")):
        z = torch.load(f, weights_only=False)
        for k, v in z["acc"].items():
            acc[k] = acc[k] + v
        for k, v in z["cnt"].items():
            cnt[k] += v
    bi = {b: i for i, b in enumerate(D2.FX_BLOCKS)}; fi_ = {f: j for j, f in enumerate(D2.FEATS)}
    FT = fits(); od = W / "auc"; od.mkdir(parents=True, exist_ok=True)
    for x in D2.items(a):
        o = od / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); key, word = B.key_word(x["col"], x["name"], Wm)
        seed = np.load(D2.W / "pfx" / f"{x['id']}.npz")["seed"]; obj, fa, hi, valid = D2._labels(x, seed)
        feats = {}

        def hook(bname, fs):
            if bname in GC:
                feats[bname] = {k: fs[k] for k in FEATS}
        rec.scan = hook; rec.on = False
        B.forward(pipe, rec, np.asarray(Image.open(ROOT / x["path"]).convert("RGB")), word, c["sigma"], ())
        rec.scan = None
        res = np.full((len(VA), len(D4.CELLS) + len(D4.SIMS)), np.nan, np.float32)
        no, nf = int(obj.sum()), int(fa.sum()); A_ = acc.get(key); C_ = cnt[key]
        for i, (b, f, n, fit_) in enumerate(VA):
            d = FT.get((f, n, fit_)); mo = d["mo"].get((key, b)) if d else None; ng = d["neg"].get((key, b)) if d else None
            if A_ is None or mo is None or ng is None or C_[0] - no < 1 or C_[1] - nf < 1:
                continue
            u = feats[b][f]; own = torch.stack([u[obj].sum(0), u[fa].sum(0)]).cpu()
            S = A_[bi[b], fi_[f]] - own
            L = (S[0] / (C_[0] - no)).cuda(); FA = (S[1] / (C_[1] - nf)).cuda()
            res[i] = D4.cells(u, obj, fa, hi, L, FA, mo.float(), ng.float())
        np.savez(o, res=res, key=key, nhi=int(hi.sum()))
        rec.clear()
        print(f"[flux105:auc] {x['id']} {word} {time.perf_counter() - t0:.1f}s", flush=True)


def aucreport(a):
    import jc_d104 as D4
    fs = sorted((W / "auc").glob("*.npz")); R_ = np.stack([np.load(f)["res"] for f in fs])
    old = {}
    f4 = sorted((CACHE / "jc_d104" / "fx").glob("*.npz"))
    if f4:
        R4 = np.stack([np.load(f)["res"] for f in f4])
        for (b, f, n, fi) in [(b, f, "aw", fi) for b in GC for f in FEATS for fi in FITS]:
            old[(b, f, fi)] = np.nanmean(R4[:, D4.V103.index((b, f, "walk", fi))], 0)
    L = ["\n## Descriptive: run 104's high-seed AUC with run 105's negatives (label-using, dev94[::2])\n",
         f"{len(fs)} items. P = the walk-positive profile; FA = leave-one-out real false activations; 'new' = this run's "
         "negatives (wr or ctx); aw = run 103's absent-word negatives (run 104's numbers, same items and features).\n",
         "| block | feature | fit | P | P+FA | P+wr | P+ctx | P+aw | cos(FA,wr) | cos(FA,ctx) | cos(FA,aw) |",
         "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    P_, PFA, PN, CS = 3, 4, 5, 6
    for b in GC:
        for f in FEATS:
            for fi in FITS:
                w = np.nanmean(R_[:, VA.index((b, f, "wr", fi))], 0); cx = np.nanmean(R_[:, VA.index((b, f, "ctx", fi))], 0)
                o = old.get((b, f, fi), np.full(9, np.nan))
                L.append(f"| {b} | {f} | {fi} | {w[P_]:.3f} | {w[PFA]:.3f} | {w[PN]:.3f} | {cx[PN]:.3f} | {o[PN]:.3f} | "
                         f"{w[CS]:.3f} | {cx[CS]:.3f} | {o[CS]:.3f} |")
    txt = "\n".join(L) + "\n"; print(txt); OUT.mkdir(parents=True, exist_ok=True); (OUT / "auc.md").write_text(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("emb", "prof", "fit", "auc", "aucreport", "dev", "score", "select", "cap", "sem", "report",
                                    "compare"))
    ap.add_argument("--stage", type=int, default=3); ap.add_argument("--src", choices=A.SETS)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--boot", type=int, default=1000); ap.add_argument("--blocks", default=",".join(GC))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(); W.mkdir(parents=True, exist_ok=True)
    F1.W, F1.OUT, F1.Rec, F1.make_proc = W, OUT, F3.Rec, F3.make_proc
    F1.name, F1.arms_for, F1.compute, F1.fits, F1.eval_arms = name, arms_for, compute, fits, eval_arms
    cmd = {"emb": emb_, "prof": prof, "fit": fit, "auc": auc, "aucreport": aucreport, "dev": F1.dev, "score": F1.score,
           "select": F1.select, "cap": F1.cap, "sem": F1.sem, "report": F1.report, "compare": compare}[a.cmd]
    cmd(a)
    if a.cmd == "select":
        _retitle(OUT / f"stage{a.stage}.md")
    if a.cmd == "report":
        _retitle(OUT / "result.md", swap=True)


if __name__ == "__main__":
    main()
