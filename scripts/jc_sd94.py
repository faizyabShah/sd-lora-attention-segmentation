#!/usr/bin/env python3
"""Run 94 (runs/94_sd21_gatefix/PLAN.md): fix the gate on SD 2.1-base.

Run 93: ungated SD 2.1 >= SD 1.5, but the gate adds +0.055 on VOC vs +0.099 on SD 1.5; SD 2.1 gate features are
poorly spread (8 x 8 effective rank ~10 vs ~61). Only the gate changes here; seed, walk and threshold stay at each
backbone's run 93 choice. Gate designs: whitened MK4 (wh), per-word logistic (lr), gate averaged over noise steps (tg),
module groups; then source x gain x gamma; then threshold. dev94 is fresh and ~3x run 93's.

items  (CPU)                         dev94 items + masks                                      -> <W>/dev94/
fit    (GPU) --bb --t --mods i,j     head MK4 / whitened MK4 / logistic fits from run 92's stored profile queries
                                                                                             -> <W>/<bb>/t<t>/fit/m<i>.pt
dev    (GPU) --bb --stage 1|2        R2 maps of every arm on dev94                            -> <W>/<bb>/s<k>/maps/
score / select (CPU)                                                                        -> stage<k>_<bb>.md
eval   (GPU) --bb --src              old (SD 2.1: run 93; SD 1.5: paper) and new, gated and not -> <W>/<bb>/eval/cap_*
report (CPU)                                                                                -> result.md
"""
from __future__ import annotations

import argparse, json, math, os, random, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import jc_sd92 as S92                                                     # noqa: E402
import jc_sd93 as S93                                                     # noqa: E402

CACHE = Path("/home/shafa/sg_comp")
W = Path(os.environ.get("SD94_WORK", str(CACHE / "jc_sd94")))
OUT = ROOT / os.environ.get("SD94_OUT", "runs/94_sd21_gatefix")
W92, W93 = CACHE / "jc_sd92", CACHE / "jc_sd93"
BBS = ("sd21", "sd15")
TS = (50, 100, 200)
LAMS = (0.01, 0.1, 1.0)
REGS = (1e-3, 1e-2)
SRCS2 = ("S8", "S16", "S8-16", "S16-32", "S8-16-32")
GROUPS = ("up16", "dn16", "8+up16", "8+dn16")
GAINS, GAMMAS = (2.0, 4.0, 8.0), (0.5, 1.0, 2.0)
THRS = S92.THRS
I55 = THRS.index(0.55)
MARGIN, GUARD = 0.005, 0.010
COLS = ("voc", "coco", "context", "coco60d")
NPH = {"voc": 300, "coco": 200, "context": 120, "coco60d": 200}
SEED = 94
TGS = {"sd21": ((100,), (50,), (50, 100, 200)), "sd15": ((50,), (200,), (50, 100, 200))}
STAGE_TXT = {1: "gate design", 2: "gate source, gain, power; threshold"}
FIT = "p5q1F"


# ---------------------------------------------------------------- arms
def inc(bb):
    """run 93's choice for the backbone as a run 94 arm (head MK4, gate at the seed step)."""
    c = json.loads((W93 / bb / "choice6.json").read_text())["arm"]
    assert c["feat"] == "head" and c["fit"] == FIT and c["graph"] == "up3" and c["nd"] == 1 and float(c["gain"]) == 4.0
    return dict(t=c["t"], fam=c["fam"], src=c["src"], gamma=float(c["gamma"]), tau=float(c["tau"]), alpha=float(c["alpha"]),
                kind="mk4", par=0.0, tg=(c["t"],), gain=4.0)


def old(bb):
    """the comparator: SD 2.1 run 93 (= inc) / SD 1.5 paper 2 (raw MK4, p5q1N, run 92's fits)."""
    if bb == "sd21":
        return inc(bb)
    o = S92.INC["sd15"]
    return dict(t=o["t"], fam=o["fam"], src=o["src"], gamma=float(o["gamma"]), tau=float(o["tau"]), alpha=float(o["alpha"]),
                kind="raw", par=0.0, tg=(o["t"],), gain=4.0, fit=o["fit"])


def name(x):
    f = lambda v: f"{float(v):g}"
    core = f"t{x['t']}|{x['fam']}"
    if x["src"] == "none":
        return f"{core}|none|tau{f(x['tau'])}|a{f(x['alpha'])}"
    gate = x["kind"] + (f(x["par"]) if x["kind"] in ("wh", "lr") else "") + (f"-{x['fit']}" if x["kind"] == "raw" else "")
    return (f"{core}|{x['src']}|{gate}|tg{'-'.join(str(v) for v in x['tg'])}|k{f(x['gain'])}|g{f(x['gamma'])}"
            f"|tau{f(x['tau'])}|a{f(x['alpha'])}")


def choice(bb, k):
    return json.loads((W / bb / f"choice{k}.json").read_text())


def arms_for(bb, stage):
    """-> [(arm, eligible)]"""
    if stage == 1:
        c = inc(bb); t = c["t"]; A = [(dict(c, src="none"), False), (c, True)]
        A += [(dict(c, kind="wh", par=l), True) for l in LAMS] + [(dict(c, kind="lr", par=r), True) for r in REGS]
        A += [(dict(c, tg=tg), True) for tg in TGS[bb]]
        A += [(dict(c, kind="wh", par=l, tg=TS), True) for l in LAMS] + [(dict(c, kind="lr", par=r, tg=TS), True) for r in REGS]
        A += [(dict(c, src=g), True) for g in GROUPS] + [(dict(c, src=f"m{i:02d}"), False) for i in range(11)]
        assert t in TS
    else:
        c = choice(bb, 1)["arm"]; c["tg"] = tuple(c["tg"])
        A = [(dict(c, src="none"), False), (c, True)] + [(dict(c, src=s, gain=k, gamma=g), True)
                                                        for s in SRCS2 for k in GAINS for g in GAMMAS]
    U = {}
    for x, e in A:
        U.setdefault(name(x), (x, e))
    return list(U.values())


# ---------------------------------------------------------------- module selection
def sel_modules(src, low):
    side = S92.side_of
    if src.startswith("S"):
        return [m for m in low if side(m) in S92.res_set(src)]
    if src.startswith("m"):
        return [low[int(src[1:])]]
    up, dn = lambda m: m.startswith("up_blocks.1."), lambda m: m.startswith("down_blocks.2.")
    mid = lambda m: m.startswith("mid_block")
    f = {"up16": up, "dn16": dn, "8+up16": lambda m: mid(m) or up(m), "8+dn16": lambda m: mid(m) or dn(m)}[src]
    return [m for m in low if f(m)]


# ---------------------------------------------------------------- fits
def n_heads(bb, D):
    return D // 64 if bb == "sd21" else 8


def fit_dir(bb, t):
    return W / bb / f"t{t}" / "fit"


def fit(a):
    """For each module of the shard at step t: head MK4 (p5q1F, F filter; run 93 recipe), whitened MK4 per lambda, and
    per-word balanced logistic regression per L2 weight. Tokens: run 92's stored top-10% positive / top-2% negative
    queries per profile photo, prefixes p5 / q1."""
    import torch
    import torch.nn.functional as F
    import jc_mneg as M
    t = a.t; pd = W92 / a.bb / f"t{t}" / "prof"
    J = sorted(json.loads((S92.W90 / "jobs.json").read_text()), key=lambda x: int(x["img"]))
    fs = [pd / f"{x['img']}.npz" for x in J]
    if a.smoke:
        fs = [f for f in fs if f.exists()][:150]
    miss = [f for f in fs if not f.exists()]
    assert not miss, f"{len(miss)} profile files missing, e.g. {miss[:2]}"
    mods = [str(v) for v in np.load(fs[0])["modules"]]
    mis = [int(v) for v in a.mods.split(",")] if a.mods else list(range(len(mods)))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    od = fit_dir(a.bb, t); od.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    for mi in mis:
        m = mods[mi]; o = od / f"m{mi:02d}.pt"
        if o.exists():
            continue
        N = S92.side_of(m) ** 2; kp, kq = max(1, round(0.05 * N)), max(1, round(0.01 * N)); t0 = time.perf_counter()
        pos = defaultdict(list); neg = defaultdict(list); H = None
        for f in fs:
            z = np.load(f)
            for k in z.files:
                if k.endswith(f".{mi:02d}"):
                    kind, v, _ = k.split(".")
                    arr = z[k]
                    (pos if kind == "p" else neg)[v].append(arr[:kp] if kind == "p" else arr[:kq])
        D = next(iter(pos.values()))[0].shape[1]; H = n_heads(a.bb, D); assert D % H == 0
        hf = lambda L: S93.heads_split(torch.from_numpy(np.concatenate(L).astype(np.float32)).to(dev), H)
        Pw = {v: hf(L) for v, L in pos.items()}; Nw = {v: hf(L) for v, L in neg.items()}
        tl = time.perf_counter() - t0
        # pooled statistics (all words, positive and negative tokens) for the whitening
        Z = torch.cat(list(Pw.values()) + list(Nw.values())); mu = Z.mean(0); Zc = Z - mu
        Sig = (Zc.T @ Zc / Z.shape[0]).double(); ev, V = torch.linalg.eigh(Sig); ev = ev.clamp_min(0)
        er = float(ev.sum() ** 2 / (ev ** 2).sum())
        A = {l: (V @ torch.diag((ev + l * ev.mean()) ** -0.5) @ V.T).float() for l in LAMS}
        res = {"mk4": {"mo": {}, "neg": {}}, "wh": {l: {"mo": {}, "neg": {}} for l in LAMS}, "lr": {r: {"w": {}, "b": {}} for r in REGS},
               "A": {l: A[l].cpu() for l in LAMS}, "mu": mu.cpu(), "H": H, "module": m, "t": t, "eff_rank": er}

        def mk4(Pf, Xn):
            mo = Pf.mean(0); mon = F.normalize(mo, dim=0); X = F.normalize(Xn, dim=1)
            tau = float((F.normalize(Pf, dim=1) @ mon).median()); kk = (X @ mon) < tau
            X = X[kk] if int(kk.sum()) > 0 else X
            C4, _, _ = M.cluster(X, 4)
            return mo, C4, X
        nlr = 0
        for v in sorted(pos):
            Pf = Pw[v]
            if v not in Nw:
                res["mk4"]["mo"][(v, m)] = Pf.mean(0).cpu()
                continue
            mo, C4, Xf = mk4(Pf, Nw[v]); res["mk4"]["mo"][(v, m)] = mo.cpu(); res["mk4"]["neg"][(v, m)] = {4: C4.cpu()}
            for l in LAMS:
                wf = lambda X: F.normalize((X - mu) @ A[l], dim=1)
                mo_w, C_w, _ = mk4(wf(Pf), wf(Nw[v]))
                res["wh"][l]["mo"][(v, m)] = mo_w.cpu(); res["wh"][l]["neg"][(v, m)] = {4: C_w.cpu()}
            for r in REGS:                                           # balanced logistic, F-filtered negatives (as MK4)
                w = torch.zeros(D, device=dev, requires_grad=True); b = torch.zeros(1, device=dev, requires_grad=True)
                opt = torch.optim.LBFGS([w, b], lr=1, max_iter=200, line_search_fn="strong_wolfe")

                def closure():
                    opt.zero_grad()
                    lp = F.softplus(-(Pf @ w + b)).mean(); ln = F.softplus(Xf @ w + b).mean()
                    loss = 0.5 * (lp + ln) + r * (w ** 2).sum(); loss.backward(); return loss
                opt.step(closure)
                res["lr"][r]["w"][(v, m)] = w.detach().cpu(); res["lr"][r]["b"][(v, m)] = b.detach().cpu()
            nlr += 1
        tmp = o.with_name(o.stem + ".tmp.pt"); torch.save(res, tmp); os.replace(tmp, o)
        msg = ""
        r93 = W93 / a.bb / f"t{t}" / "fit"
        if r93.exists():                                         # same recipe as run 93's head fits: profiles must agree
            for p in sorted(r93.glob("s2_m*.pt")):
                z = torch.load(p, weights_only=False); fz = z["fits"].get(("head", FIT))
                if fz is None or z["module"] != m:
                    continue
                dm = max(float((res["mk4"]["mo"][k] - fz["mo"][k].float()).abs().max()) for k in fz["mo"] if k in res["mk4"]["mo"])
                msg = f"; head profiles vs run 93 max |diff| {dm:.1e}"
        print(f"[sd94:fit:{a.bb}:t{t}] module {mi} ({m}, {N}, D{D}, H{H}) {len(pos)} words ({nlr} with negatives), "
              f"{Z.shape[0]} pooled tokens, eff. rank {er:.1f}; load {tl:.0f}s total {time.perf_counter() - t0:.0f}s{msg}", flush=True)


class Fits:
    """t -> {kind: ...} merged over modules. Head MK4 at the backbone's run 93 seed step comes from run 93's fits
    (so the incumbent reproduces run 93 exactly); raw MK4 (SD 1.5 paper) from run 92."""

    def __init__(self, bb, arms):
        import torch
        import jc_mneg as M
        self.D = {}; self.raw = {}
        need = {t for x in arms if x["src"] != "none" for t in x["tg"]}
        r93t = inc(bb)["t"]
        for t in sorted(need):
            if any(x["kind"] != "raw" for x in arms if x["src"] != "none"):
                d = {"mk4": {"mo": {}, "neg": {}}, "wh": {l: {"mo": {}, "neg": {}} for l in LAMS},
                     "lr": {r: {"w": {}, "b": {}} for r in REGS}, "A": {}, "mu": {}, "H": {}}
                fl = sorted(p for p in fit_dir(bb, t).glob("m*.pt") if ".tmp" not in p.name)
                assert fl, (bb, t, "no run 94 fits")
                for p in fl:
                    z = torch.load(p, weights_only=False); m = z["module"]
                    for k in ("mo", "neg"):
                        d["mk4"][k].update(z["mk4"][k])
                        for l in LAMS:
                            d["wh"][l][k].update(z["wh"][l][k])
                    for r in REGS:
                        d["lr"][r]["w"].update(z["lr"][r]["w"]); d["lr"][r]["b"].update(z["lr"][r]["b"])
                    d["A"][m] = {l: z["A"][l] for l in LAMS}; d["mu"][m] = z["mu"]; d["H"][m] = z["H"]
                if t == r93t:                                        # run 93's head fits (incumbent identity)
                    F93 = S93.Fits(bb, {(t, "head", FIT)}); P = F93[(t, "head", FIT)]
                    d["mk4"] = {"mo": {k: v.cpu() for k, v in P["mo"].items()},
                                "neg": {k: {K: c.cpu() for K, c in v.items()} for k, v in P["neg"].items()}}
                self.D[t] = M.to_dev(d["mk4"]), \
                    {l: M.to_dev(d["wh"][l]) for l in LAMS}, \
                    {r: {"w": {k: v.to(M.DEV) for k, v in d["lr"][r]["w"].items()}, "b": {k: v.to(M.DEV) for k, v in d["lr"][r]["b"].items()}} for r in REGS}, \
                    {m: {l: A.to(M.DEV) for l, A in v.items()} for m, v in d["A"].items()}, {m: v.to(M.DEV) for m, v in d["mu"].items()}
            for x in arms:
                if x["src"] != "none" and x["kind"] == "raw" and t in x["tg"]:
                    self.raw[(t, x["fit"])] = S92.load_fit(bb, t, x["fit"])


def gate_one(fits, x, t, key, m, U, H):
    """gate of arm x's design at step t for module m (U: unit concat queries [N, D]); None if no profile."""
    import torch
    import torch.nn.functional as F
    k = x["kind"]; gain = float(x["gain"])
    if k == "raw":
        P = fits.raw[(t, x["fit"])]; mo, neg = P["mo"].get((key, m)), P["neg"].get((key, m))
        return None if mo is None or neg is None else S93.g_multi(U, mo, neg[4], gain)
    mk4, wh, lr, A, mu = fits.D[t]
    h = S93.heads_split(U, H)
    if k == "mk4":
        mo, neg = mk4["mo"].get((key, m)), mk4["neg"].get((key, m))
        return None if mo is None or neg is None else S93.g_multi(h, mo, neg[4], gain)
    if k == "wh":
        l = float(x["par"]); P = wh[l]; mo, neg = P["mo"].get((key, m)), P["neg"].get((key, m))
        if mo is None or neg is None:
            return None
        return S93.g_multi(F.normalize((h - mu[m]) @ A[m][l], dim=1), mo, neg[4], gain)
    r = float(x["par"]); w, b = lr[r]["w"].get((key, m)), lr[r]["b"].get((key, m))
    return None if w is None else torch.sigmoid((h @ w + b) * gain / 4.0)


# ---------------------------------------------------------------- maps
def compute(bb, pipe, rec, img, key, word, arms, fits, check=False):
    """One UNet pass per needed step (seed steps record the graph). -> {name: (seed [4096], R2 [4096])}."""
    import torch
    import torch.nn.functional as F
    import jc_lab76 as L76
    import jc_realvoc37 as R37
    out = {}; prompt = f"A photograph of a {word}"; side_of = S92.side_of
    seed_ts = {x["t"] for x in arms}; gate_ts = {t for x in arms if x["src"] != "none" for t in x["tg"]}
    Ut, Ht, CA, PQ = {}, {}, {}, {}
    with torch.no_grad():
        for t in sorted(seed_ts | gate_ts):
            rec.pair = set(S93.L_UP3) if t in seed_ts else set()
            L76.one_pass(bb, pipe, rec, img, prompt, word, t, S92.PX)
            low = [m for m in rec.ca_order if side_of(m) < 64]; order = list(rec.ca_order)
            Ut[t] = {m: F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1) for m in low}
            Ht[t] = {m: rec.q[m].shape[0] for m in low}
            if t in seed_ts:
                CA[t] = {m: rec.ca[m].float().clone() for m in order}; PQ[t] = [rec.pair_qk[m] for m in S93.L_UP3]
            rec.clear()
        low = [m for m in order if side_of(m) < 64]; side = {m: side_of(m) for m in order}
        gcache = {}
        S = []
        for x in arms:
            ms = [m for m in order if side[m] in S92.res_set(x["fam"])]; G = None
            if x["src"] != "none":
                gk = (x["kind"], float(x["par"]), x.get("fit", ""), float(x["gain"]), tuple(x["tg"]))
                if gk not in gcache:
                    per = {}
                    for m in low:
                        gs = [gate_one(fits, x, t, key, m, Ut[t][m], Ht[t][m]) for t in x["tg"]]
                        if all(g is not None for g in gs):
                            per[m] = sum(gs) / len(gs)
                    if check and x["kind"] == "raw" and float(x["gain"]) == 4.0:
                        for m in list(per)[:3]:
                            g0 = R37.g_mk4(fits.raw[(x["t"], x["fit"])], key, m, Ut[x["t"]][m])
                            assert float((g0 - per[m]).abs().max()) < 1e-5, "raw gate differs from jc_realvoc37.g_mk4"
                    gcache[gk] = per
                per = gcache[gk]; sel = [m for m in sel_modules(x["src"], low) if m in per]
                G = __import__("jc_lab76").consensus(per, sel, {m: side[m] for m in ms}, 64) if sel else None
            s = 0
            for m in ms:
                v = CA[x["t"]][m]
                if G is not None:
                    v = v * G[m].clamp(0, 1) ** float(x["gamma"])
                s = s + F.interpolate(v.reshape(1, 1, side[m], side[m]), size=(64, 64), mode="bilinear", align_corners=False)[0, 0]
            S.append(S92.mm((s / len(ms)).reshape(-1)))
        S = torch.stack(S)
        for t in seed_ts:
            for tau in sorted({float(x["tau"]) for x in arms if x["t"] == t}):
                Gr = S92.graph(PQ[t], tau)
                for al in sorted({float(x["alpha"]) for x in arms if x["t"] == t and float(x["tau"]) == tau}):
                    idx = [i for i, x in enumerate(arms) if x["t"] == t and float(x["tau"]) == tau and float(x["alpha"]) == al]
                    R = S92.r2(Gr, S[idx], al)
                    for j, i in enumerate(idx):
                        out[name(arms[i])] = (S[i], R[j])
                del Gr
    torch.cuda.empty_cache()
    return out


def check_vs93(bb, pipe, rec, img, key, word, mine):
    """the incumbent (and its ungated twin) must reproduce jc_sd93.compute on the same GPU."""
    c = json.loads((W93 / bb / "choice6.json").read_text())["arm"]; arms = [c, dict(c, src="none")]
    ref = S93.compute(bb, pipe, rec, img, key, word, arms, S93.Fits(bb, S93.need_fits(arms)))
    x = inc(bb); d = [float((mine[name(x)][1] - ref[S93.name(c)][1]).abs().max()),
                      float((mine[name(dict(x, src='none'))][1] - ref[S93.name(dict(c, src='none'))][1]).abs().max())]
    print(f"  check vs jc_sd93.compute: gated {d[0]:.1e}, ungated {d[1]:.1e}", flush=True)
    assert max(d) < 1e-3, "run 94 incumbent does not reproduce run 93"


# ---------------------------------------------------------------- items
def items(a):
    import jc_lab54 as L
    import jc_ov42 as O
    D30, H30 = S93.split30()
    nph = {"voc": 3, "coco": 3, "context": 2, "coco60d": 4} if a.smoke else NPH
    ex = L.excluded(); md = W / "dev94" / "masks"; md.mkdir(parents=True, exist_ok=True); X = []; info = {}; taken = set()
    for p in ("dev", "conf", "conf2", "conf3", "conf4"):
        taken |= {x["img"].split(":", 1)[1] for x in json.loads((L.W / p / "items.json").read_text())}
    taken |= {x["img"].split(":", 1)[1] for x in json.loads((CACHE / "jc_lab76/dev76/items.json").read_text())}
    for d_ in (W92 / "dev92", W93 / "dev93"):
        taken |= {x["img"].split(":", 1)[1] for x in json.loads((d_ / "items.json").read_text())}
    prof = {int(x["img"]) for x in json.loads((S92.W90 / "jobs.json").read_text())}
    ntaken = len(taken)
    keep = {"voc": lambda nm: True, "coco": lambda nm: nm in O.SEEN, "context": lambda nm: nm not in H30, "coco60d": lambda nm: nm in D30}
    vt = sorted(l.strip() for l in open(L.VOC_TRAIN) if l.strip()); random.Random(SEED).shuffle(vt)
    ctx_val = {l.strip() for l in open(L.CTX_VAL) if l.strip()}
    ct = sorted(p.stem for p in L.CTX_SEG.glob("*.png") if p.stem not in ctx_val); random.Random(SEED + 1).shuffle(ct)
    for col, pool in (("voc", vt), ("context", ct)):
        n = k = 0
        while n < nph[col] and k < len(pool):
            pid = pool[k]; k += 1
            if pid in ex["pascal"] or pid in taken:
                continue
            Lx = [x for x in L.pascal_items(col, pid, md) if keep[col](x["name"])]
            if Lx:
                X += Lx; n += 1; taken.add(pid)
        info[col] = (k, len(pool))
    d = json.loads((O.COCO / "annotations/instances_train2017.json").read_text())
    cat = {c["id"]: O.C2V.get(c["name"], c["name"]) for c in d["categories"]}; imgs = {i["id"]: i for i in d["images"]}
    by = defaultdict(list)
    for an in d["annotations"]:
        by[an["image_id"]].append((cat[an["category_id"]], an))
    pool = sorted(by); random.Random(SEED + 2).shuffle(pool); n = {"coco": 0, "coco60d": 0}; k = 0
    while n["coco"] < nph["coco"] or n["coco60d"] < nph["coco60d"]:
        i = pool[k]; k += 1
        if i in ex["coco"] or i in prof or str(i) in taken:
            continue
        names = {c for c, _ in by[i]}
        col = "coco60d" if (names & set(D30)) and n["coco60d"] < nph["coco60d"] else "coco"
        if col == "coco" and n["coco"] >= nph["coco"]:
            continue
        Lx = [dict(x, col=col) for x in L.coco_items(i, imgs[i], by[i], md, O.C40, O.C2V, O.CLS80) if keep[col](x["name"])]
        if Lx:
            X += Lx; n[col] += 1; taken.add(str(i))
    info["coco"] = info["coco60d"] = (k, len(pool))
    assert not any(x["name"] in H30 for x in X)
    (W / "dev94" / "items.json").write_text(json.dumps(X, indent=0))
    print(f"excluded photos from earlier labs and runs 92 / 93: {ntaken}", flush=True)
    for col in COLS:
        Lc = [x for x in X if x["col"] == col]
        print(f"dev94 {col}: {len({x['img'] for x in Lc})} photos, {len(Lc)} items ({sum(x['area'] < 0.05 for x in Lc)} small), "
              f"{len({x['name'] for x in Lc})} classes; pool positions scanned {info[col]}", flush=True)


def dev_items(a):
    X = json.loads((W / "dev94" / "items.json").read_text())
    return X[a.shard::a.num_shards][: a.limit or None]


def stage_dir(bb, stage):
    return W / bb / f"s{stage}"


def dev(a):
    from PIL import Image
    import jc_ours44 as O44
    import jc_realvoc as R
    AE = arms_for(a.bb, a.stage); arms = [x for x, _ in AE]
    pipe, rec = S93.backbone(a.bb); Wm = R.word_map(); fits = Fits(a.bb, arms)
    out = stage_dir(a.bb, a.stage) / "maps"; out.mkdir(parents=True, exist_ok=True)
    print(f"[sd94:dev{a.stage}:{a.bb}] {len(arms)} arms: " + ", ".join(name(x) for x in arms), flush=True); nchk = 0
    for x in dev_items(a):
        o = out / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); key, word = O44.keyword({"coco60d": "coco"}.get(x["col"], x["col"]), x["name"], Wm)
        img = np.asarray(Image.open(ROOT / x["path"]).convert("RGB"))
        res = compute(a.bb, pipe, rec, img, key, word, arms, fits)
        if nchk < 2 and a.stage == 1:
            check_vs93(a.bb, pipe, rec, img, key, word, res); nchk += 1
        d = {k: v[1].reshape(64, 64).float().cpu().numpy().astype(np.float16) for k, v in res.items()}
        assert all(np.isfinite(v).all() for v in d.values()) and len(d) == len(arms)
        tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **d); os.replace(tmp, o)
        print(f"[sd94:dev{a.stage}:{a.bb}] {x['id']} {x['name']} ({word}) {time.perf_counter() - t0:.1f}s", flush=True)


def score(a):
    from multiprocessing import get_context
    X = {x["id"]: x for x in json.loads((W / "dev94" / "items.json").read_text())}; sd = stage_dir(a.bb, a.stage)
    od = sd / "scores"; od.mkdir(parents=True, exist_ok=True)
    jobs = [(str(f), str(ROOT / X[f.stem]["path"]), str(W / "dev94" / "masks" / f.name), str(od / f.name))
            for f in sorted((sd / "maps").glob("*.npz")) if ".tmp" not in f.name]
    with get_context("fork").Pool(a.workers) as p:
        for i, _ in enumerate(p.imap_unordered(S92._score_one, jobs, chunksize=4)):
            if i % 500 == 0:
                print(f"scored {i + 1} / {len(jobs)}", flush=True)
    print(f"scored {len(jobs)} map files ({a.bb}, stage {a.stage})", flush=True)


class Cols(S92.Cols):
    def __init__(self, it, nb=2000):
        from jc_ladder70 import Set
        self.ix = {c: np.array([i for i, x in enumerate(it) if x["col"] == c]) for c in COLS}
        self.S = {c: Set(np.array([it[i]["cls"] for i in ix]), np.array([it[i]["img"] for i in ix]), nb, seed=SEED)
                  for c, ix in self.ix.items() if len(ix)}


def select(a):
    X = json.loads((W / "dev94" / "items.json").read_text()); sd = stage_dir(a.bb, a.stage); per = {}
    for f in sorted((sd / "scores").glob("*.npz")):
        if ".tmp" not in f.name:
            z = np.load(f); per[f.stem] = {str(k): c for k, c in zip(z["keys"], z["c"])}
    it = [x for x in X if x["id"] in per]; keys = sorted(set.intersection(*[set(per[x["id"]]) for x in it]))
    C = {k: np.stack([per[x["id"]][k] for x in it]) for k in keys}; E = Cols(it, a.boot)
    AE = arms_for(a.bb, a.stage); arm_of = {name(x): x for x, _ in AE}; elig = {name(x) for x, e in AE if e}
    inc_ = inc(a.bb) if a.stage == 1 else dict(choice(a.bb, 1)["arm"], tg=tuple(choice(a.bb, 1)["arm"]["tg"]))
    ki = name(inc_); assert ki in C and set(arm_of) == set(C), (ki, sorted(set(arm_of) ^ set(C))[:5])
    sc = {k: E.score(v[:, I55]) for k, v in C.items()}; cl = {k: E.cols(v[:, I55]) for k, v in C.items()}
    bi = E.boot(C[ki][:, I55])
    lb = {k: float(np.percentile(E.boot(C[k][:, I55]) - bi, 2.5)) for k in C}
    ok = {k for k in elig if all(cl[k][c] >= cl[ki][c] - GUARD for c in cl[ki])}
    adoptable = {k for k in ok if k != ki and sc[k] >= sc[ki] + MARGIN and lb[k] > 0}
    win = max(adoptable, key=lambda k: sc[k]) if adoptable else ki
    top = max(elig, key=lambda k: sc[k])
    res = {"arm": arm_of[win], "name": win, "score": sc[win], "incumbent": ki, "inc_score": sc[ki], "adopted": win != ki,
           "top_eligible": top, "items": len(it), "items_all": len(X)}
    L = [f"# Run 94 stage {a.stage} ({a.bb}): {STAGE_TXT[a.stage]}\n",
         f"dev94, {len(it)} of {len(X)} items; guided filter; class-macro mIoU at 0.55, mean of the columns "
         f"({', '.join(f'{c} {len(E.ix[c])}' for c in E.S)}). Rule: an eligible gated arm replaces the incumbent if ≥ {MARGIN} "
         f"better, bootstrap 95% lower bound > 0, and no column more than {GUARD} below.\n",
         f"Incumbent `{ki}` {sc[ki]:.4f}; chosen `{win}` {sc[win]:.4f}; **{'adopted' if win != ki else 'incumbent kept'}**. "
         f"Best eligible by score: `{top}` {sc[top]:.4f} (LB {lb[top]:+.4f}).\n"]
    if a.stage == 2:
        ts = {th: E.score(C[win][:, i]) for i, th in enumerate(THRS)}; bt = max(ts, key=lambda th: (ts[th], th == 0.55))
        thr = bt if ts[bt] >= ts[0.55] + MARGIN else 0.55; res["thr"] = thr; res["thr_scores"] = ts
        L.append("Threshold on the chosen arm: " + ", ".join(f"{th:g} {v:.4f}" for th, v in ts.items()) + f" → **{thr:g}**\n")
    L += ["| Arm | Score | − inc. [LB] | " + " | ".join(E.S) + " | eligible | guard |", "|---|---:|---:|" + "---:|" * len(E.S) + "---|---|"]
    for k in sorted(sc, key=lambda k: -sc[k]):
        L.append(f"| `{k}`{' (incumbent)' if k == ki else ''} | {sc[k]:.4f} | {sc[k] - sc[ki]:+.4f} [{lb[k]:+.4f}] | " +
                 " | ".join(f"{cl[k][c]:.4f}" for c in E.S) + f" | {'yes' if k in elig else 'no'} | {'ok' if k in ok else '—' if k not in elig else 'fails'} |")
    txt = "\n".join(L) + "\n"; print(txt)
    (W / a.bb / f"choice{a.stage}.json").write_text(json.dumps(res, indent=1)); OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"stage{a.stage}_{a.bb}.md").write_text(txt)


# ---------------------------------------------------------------- evaluation
def eval_arms(bb):
    o = old(bb); n = choice(bb, 2)["arm"]; n["tg"] = tuple(n["tg"])
    return {"old-n": dict(o, src="none"), "old-g": o, "new-n": dict(n, src="none"), "new-g": n}


def eval_(a):
    import jc_realvoc as R
    arms = eval_arms(a.bb); U = list({name(v): v for v in arms.values()}.values())
    pipe, rec = S93.backbone(a.bb); Wm = R.word_map(); fits = Fits(a.bb, U)
    dom = "real" if a.src in ("voc", "context", "coco") else "gen"; s = a.src if dom == "real" else a.src[1:]
    out = W / a.bb / "eval" / f"cap_{dom}_{s}"; out.mkdir(parents=True, exist_ok=True)
    ref = W93 / a.bb / "eval" / f"cap_{dom}_{s}"; nchk = 0
    print(f"[sd94:eval:{a.bb}:{a.src}] " + "; ".join(f"{k} {name(v)}" for k, v in arms.items()), flush=True)
    for x in S92.eval_items(a):
        o = out / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); img, key, word, cls = S92.eval_image(a.src, x, Wm)
        res = compute(a.bb, pipe, rec, img, key, word, U, fits, check=nchk == 0)
        nm = list(arms); arr = np.stack([res[name(arms[n])][0].float().cpu().numpy() for n in nm] +
                                        [res[name(arms[n])][1].float().cpu().numpy() for n in nm]).reshape(-1, 64, 64)
        assert np.isfinite(arr).all()
        extra = {"cls": cls}
        if dom == "real":
            extra["area"] = float(x["area"])
        else:
            z = np.load(x["gen"]); extra.update(truth=z["truth"], image=z["image"], half=z["half"], wi=z["wi"])
        if nchk < 5 and (ref / f"{x['id']}.npz").exists():
            zr = np.load(ref / f"{x['id']}.npz"); rn = [str(v) for v in zr["names"]]
            mine = {f"{n}|R2": arr[len(nm) + i] for i, n in enumerate(nm)}
            pairs = (("old-n|R2", "new-n|R2"), ("old-g|R2", "new-g|R2")) if a.bb == "sd21" else (("old-n|R2", "old-n|R2"), ("old-g|R2", "old-g|R2"))
            print("  check old vs run 93 capture: " + ", ".join(
                f"{p} {float(np.abs(mine[p] - zr['maps'][rn.index(q)].astype(np.float32)).max()):.1e}" for p, q in pairs if q in rn), flush=True)
            nchk += 1
        tmp = o.with_name(o.stem + ".tmp.npz")
        np.savez(tmp, maps=arr.astype(np.float16), names=np.array([f"{n}|seed" for n in nm] + [f"{n}|R2" for n in nm]), **extra)
        os.replace(tmp, o)
        print(f"[sd94:eval:{a.bb}:{a.src}] {x['id']} {cls} {time.perf_counter() - t0:.1f}s", flush=True)


# ---------------------------------------------------------------- report
def report(a):
    import jc_score44 as S44
    from jc_ladder70 import Set
    from jc_real44 import VOC20
    D30, H30 = S93.split30()
    THRG = [round(float(v), 3) for v in S44.THR]
    sets = [("real", "voc", "PASCAL VOC"), ("real", "context", "PASCAL Context"), ("real", "coco", "COCO-Object"),
            ("gen", "voc", "VOC-Sim"), ("gen", "coco", "COCO-Cap")]
    thr = {bb: choice(bb, 2).get("thr", 0.55) for bb in BBS}

    def load(bb, dom, s):
        d = W / bb / "eval" / f"scores_{dom}_{s}"
        fs = sorted(f for f in d.glob("*.npz") if ".tmp" not in f.name) if d.exists() else []
        return {f.stem: np.load(f) for f in fs} if fs else None

    D = {}
    for dom, s, nm in sets:
        Zs = {bb: load(bb, dom, s) for bb in BBS}
        if any(z is None for z in Zs.values()):
            continue
        ids = sorted(set.intersection(*[set(z) for z in Zs.values()]))
        z0 = Zs[BBS[0]]; cls = np.array([str(z0[i]["cls"]) for i in ids]); grp = np.array([str(z0[i]["img"]) for i in ids])
        val = {}
        for bb in BBS:
            for n in ("old-n", "old-g", "new-n", "new-g"):
                th = thr[bb] if n.startswith("new") else 0.55
                val[f"{bb}:{n}"] = np.stack([Zs[bb][i][f"{n}|R2|g"][THRG.index(th)] for i in ids])
        subs = [(nm, np.ones(len(ids), bool))]
        if nm in ("COCO-Object", "PASCAL Context"):
            pre = "COCO" if nm == "COCO-Object" else "Context"
            subs += [(f"{pre}, 20 VOC classes", np.isin(cls, VOC20)), (f"{pre}, 30 dev classes", np.isin(cls, D30)),
                     (f"{pre}, 30 held-out classes", np.isin(cls, H30))]
            if nm == "COCO-Object":
                assert sum(int(s_.sum()) for _, s_ in subs[1:]) == len(ids), "COCO classes outside the three groups"
        for lab, sel in subs:
            if sel.sum():
                D[lab] = (Set(cls[sel], grp[sel], a.boot, seed=SEED), {k: v[sel] for k, v in val.items()}, int(sel.sum()))
    rows = [("SD 2.1, run 93 settings, no gate", "sd21:old-n"), ("SD 2.1, run 93 settings, NEGATE", "sd21:old-g"),
            ("SD 2.1, run 94 settings, no gate", "sd21:new-n"), ("SD 2.1, run 94 settings, NEGATE", "sd21:new-g"),
            ("SD 1.5, paper settings, no gate", "sd15:old-n"), ("SD 1.5, paper settings, NEGATE", "sd15:old-g"),
            ("SD 1.5, run 94 settings, no gate", "sd15:new-n"), ("SD 1.5, run 94 settings, NEGATE", "sd15:new-g")]
    L = ["# Run 94: SD 2.1 gate fix (`PLAN.md`)\n",
         f"Class-macro mIoU, guided filter; threshold 0.55 for old settings, the selected one for new (SD 2.1 {thr['sd21']:g}, "
         f"SD 1.5 {thr['sd15']:g}). Photo / image bootstrap ({a.boot}). Settings:",
         *(f"- {bb}: old `{name(old(bb))}`; new `{choice(bb, 2)['name']}`" for bb in BBS), "",
         "| | " + " | ".join(f"{k} ({v[2]})" for k, v in D.items()) + " |", "|---|" + "---:|" * len(D)]
    for lab, k in rows:
        L.append(f"| {lab} | " + " | ".join(f"{S.miou(V[k]):.3f}" for S, V, _ in D.values()) + " |")
    L += ["\n## Differences [95%]\n", "| | " + " | ".join(D) + " |", "|---|" + "---|" * len(D)]
    comps = (("SD 2.1 run 94 − SD 1.5 paper (NEGATE)", "sd21:new-g", "sd15:old-g"),
             ("SD 2.1 run 94 − SD 1.5 run 94 (NEGATE)", "sd21:new-g", "sd15:new-g"),
             ("SD 2.1 run 94 − run 93 (NEGATE)", "sd21:new-g", "sd21:old-g"),
             ("SD 1.5 run 94 − paper (NEGATE)", "sd15:new-g", "sd15:old-g"),
             ("SD 2.1 − SD 1.5 paper (no gate)", "sd21:new-n", "sd15:old-n"),
             ("SD 2.1 gate gain, run 94", "sd21:new-g", "sd21:new-n"), ("SD 2.1 gate gain, run 93", "sd21:old-g", "sd21:old-n"),
             ("SD 1.5 gate gain, paper", "sd15:old-g", "sd15:old-n"), ("SD 1.5 gate gain, run 94", "sd15:new-g", "sd15:new-n"))
    for lab, x, y in comps:
        c = []
        for S, V, _ in D.values():
            d = S.boot(V[x]) - S.boot(V[y]); c.append(f"{S.miou(V[x]) - S.miou(V[y]):+.3f} [{np.nanpercentile(d, 2.5):+.3f}, {np.nanpercentile(d, 97.5):+.3f}]")
        L.append(f"| {lab} | " + " | ".join(c) + " |")
    real = [k for k in ("PASCAL VOC", "PASCAL Context", "COCO-Object") if k in D]
    if len(real) == 3:
        for lab, x, y, prim in (("Primary: SD 2.1 run 94 − SD 1.5 paper", "sd21:new-g", "sd15:old-g", True),
                                ("Secondary: SD 2.1 run 94 − SD 1.5 run 94", "sd21:new-g", "sd15:new-g", False),
                                ("Secondary: SD 2.1 run 94 − run 93 (gate fix)", "sd21:new-g", "sd21:old-g", False)):
            pt = np.mean([D[k][0].miou(D[k][1][x]) - D[k][0].miou(D[k][1][y]) for k in real])
            bd = np.mean([D[k][0].boot(D[k][1][x]) - D[k][0].boot(D[k][1][y]) for k in real], 0)
            lo, hi = np.nanpercentile(bd, 2.5), np.nanpercentile(bd, 97.5)
            L += [f"\n**{lab} (NEGATE), mean over the three real sets = {pt:+.3f} [{lo:+.3f}, {hi:+.3f}] → "
                  f"{'PASSED' if lo > 0 else 'FAILED'}**{' (primary; lower bound must be > 0)' if prim else ' (descriptive)'}\n"]
    txt = "\n".join(L) + "\n"; print(txt); OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result{a.tag}.md").write_text(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("items", "fit", "dev", "score", "select", "eval", "report"):
        p = sp.add_parser(c); p.add_argument("--bb", choices=BBS, default="sd21"); p.add_argument("--t", type=int, default=0)
        p.add_argument("--stage", type=int, default=1); p.add_argument("--mods", default="")
        p.add_argument("--src", choices=["voc", "context", "coco", "gvoc", "gcoco"], default="voc")
        p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1)
        p.add_argument("--limit", type=int, default=0); p.add_argument("--workers", type=int, default=16)
        p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
        p.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    {"items": items, "fit": fit, "dev": dev, "score": score, "select": select, "eval": eval_, "report": report}[a.cmd](a)
