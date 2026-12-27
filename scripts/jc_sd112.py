"""Run 112: self-positive gate + in-object coverage, SD 2.1 and SD 1.5 (runs/112_selfpos_coverage/PLAN.md).

Run 111 (oracle-part swaps on dev94): the gate's *positive* (a profile mean from reference photos) is the bottleneck on both
backbones (oracle positive +0.089 SD 2.1 / +0.134 SD 1.5 vs oracle negatives +0.045 / +0.033), and even a perfect gate leaves
SD 2.1 below SD 1.5 (0.778 vs 0.829): SD 2.1's seed fills objects less well. Two label-free levers, in one capture:

Gate (positive only; negatives stay the profile clusters; same MK4 formula, modules, consensus):
  inc                   profile positive mean (the method)
  sp-<r>-q<q>-b<b>      self positive: mo = (1 - b) * profile mean + b * mean feature of this photo's top-q tokens of region r
                        r = cg: CA x method gate at the module; r = w: the method's R2 map (area-pooled to the module side)
                        q in {5, 10} %, b in {0.5, 1.0}
Coverage (seed and walk; on every gate):
  c0    the backbone's run 94 seed and walk
  p05 / p07   seed ** 0.5 / 0.7 (flatter inside the object)
  fill  seed + 0.5 x consensus gate where the ungated seed >= 0.05, re-normalised
  famA / famB other seed resolutions (SD 2.1: r16-32 / r16-64; SD 1.5: r8-16-32-64 / r16-64)
  a+    walk restart alpha + 0.05;   rs45  re-seeding threshold 0.45;   rd3  3 re-seeding rounds
Diagnostics, never eligible: none (ungated) and orc (perfect gate = mask fraction) under every coverage option.

dev    (GPU) --bb --shard --num-shards   dev94 maps                      -> <W>/<bb>/dev/maps
score  (CPU) --bb                         guided-filter counts            -> <W>/<bb>/dev/scores
select (CPU) --bb                         stage 1 gate, stage 2 coverage, threshold -> <W>/<bb>/choice.json, OUT/dev_<bb>.md
eval   (GPU) --bb --src                   inc-n, inc-g, new-g in one capture (only if adopted) -> <W>/<bb>/eval/cap_*
report (CPU)                                                                 -> OUT/result.md
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jc_sd92 as S92                                                     # noqa: E402
import jc_sd93 as S93                                                     # noqa: E402
import jc_sd94 as S4                                                      # noqa: E402

ROOT = S92.ROOT; CACHE = Path("/home/shafa/sg_comp")
W = Path(os.environ.get("SD112_WORK", str(CACHE / "jc_sd112"))); OUT = ROOT / os.environ.get("SD112_OUT", "runs/112_selfpos_coverage")
W94 = CACHE / "jc_sd94"; DEVD = W94 / "dev94"; BBS = ("sd21", "sd15")
GAIN = 4.0; THRS = S92.THRS; I55 = THRS.index(0.55); MARGIN, GUARD = 0.005, 0.010; SEED = 112
SP = tuple(f"sp-{r}-q{q}-b{b}" for r in ("cg", "w") for q in (5, 10) for b in (5, 10))
GATES = ("inc",) + SP                                                     # eligible gates
DIAG = ("none", "orc")
COVS = ("c0", "p05", "p07", "fill", "famA", "famB", "a+", "rs45", "rd3")
FAMS = {"sd21": {"famA": "r16-32", "famB": "r16-64"}, "sd15": {"famA": "r8-16-32-64", "famB": "r16-64"}}


def jload(p):
    return json.loads(Path(p).read_text())


def inc(bb):
    a = dict(jload(W94 / bb / "choice2.json")["arm"]); a["tg"] = tuple(a["tg"])
    assert a["kind"] == "mk4" and a["tg"] == (a["t"],), a
    return a


def spec(g):
    """sp-cg-q5-b10 -> ('cg', 0.05, 1.0)"""
    _, r, q, b = g.split("-")
    return r, int(q[1:]) / 100, int(b[1:]) / 10


def fam_of(bb, cov):
    return FAMS[bb].get(cov, inc(bb)["fam"])


def walk_of(bb, cov):
    c = inc(bb)
    return (float(c["alpha"]) + (0.05 if cov == "a+" else 0.0), 0.45 if cov == "rs45" else S92.RESEED, 3 if cov == "rd3" else 2)


def r2x(G, S, alpha, thr, rounds):
    """S92.r2 with the re-seeding threshold and the number of rounds as parameters (alpha, 0.55, 2 == S92.r2)."""
    import torch
    r = S92.mm(S92.walk(G, S, alpha))
    for _ in range(rounds):
        r = S92.mm(S92.walk(G, torch.maximum(S, (r >= thr).float()), alpha))
    return r


def frac_at(T, V, s):
    import torch.nn.functional as F
    return F.adaptive_avg_pool2d(T[None, None], s).reshape(-1), F.adaptive_avg_pool2d(V[None, None], s).reshape(-1)


def compute(bb, pipe, rec, fits, img, key, word, keys, mk=None):
    """keys: ['gate|cov', ...] -> {key: (seed [4096], R2 [4096])}. One pass at the backbone's step (graph pairs recorded)."""
    import torch
    import torch.nn.functional as F
    import jc_lab76 as L76
    c = inc(bb); t = c["t"]; side_of = S92.side_of; gam = float(c["gamma"])
    need_g = {k.split("|")[0] for k in keys}; need_c = {k.split("|")[1] for k in keys}
    assert "orc" not in need_g or mk is not None
    with torch.no_grad():
        rec.pair = set(S93.L_UP3)
        L76.one_pass(bb, pipe, rec, img, f"A photograph of a {word}", word, t, S92.PX)
        order = list(rec.ca_order); low = [m for m in order if side_of(m) < 64]; side = {m: side_of(m) for m in order}
        CA = {m: rec.ca[m].float().clone() for m in order}; PQ = [rec.pair_qk[m] for m in S93.L_UP3]
        sel = S4.sel_modules(c["src"], low)
        Hf = {m: S93.heads_split(F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1), rec.q[m].shape[0])
              for m in sel}
        rec.clear()
        Gr = S92.graph(PQ, float(c["tau"]))
        fams = {fam_of(bb, cv) for cv in need_c}
        msf = {f: [m for m in order if side[m] in S92.res_set(f)] for f in fams}
        allm = sorted({m for v in msf.values() for m in v}, key=order.index); sides = {m: side[m] for m in allm} | {"_64": 64}

        def seed(Gm, f):
            v = 0
            for m in msf[f]:
                a_ = CA[m] if Gm is None else CA[m] * Gm[m] ** gam
                v = v + F.interpolate(a_.reshape(1, 1, side[m], side[m]), size=(64, 64), mode="bilinear", align_corners=False)[0, 0]
            return S92.mm((v / len(msf[f])).reshape(-1))

        mk4 = fits.D[t][0]; P = {}
        for m in sel:
            mo, ng = mk4["mo"].get((key, m)), mk4["neg"].get((key, m))
            if mo is not None and ng is not None:
                P[m] = (mo, ng[4])
        Gd = {"inc": {m: S93.g_multi(Hf[m], mo, C, GAIN) for m, (mo, C) in P.items()}}
        cons = lambda g: L76.consensus(g, [m for m in sel if m in g], sides, 64) if g else None
        GC = {"none": None, "inc": cons(Gd["inc"])}
        if mk is not None:
            T = torch.from_numpy(mk["truth"].astype(np.float32)).to(Gr.device)
            V = torch.from_numpy((~mk["ignore"].astype(bool)).astype(np.float32)).to(Gr.device)
            GC["orc"] = {m: frac_at(T, V, s)[0].clamp(0, 1) for m, s in sides.items()}
        Rw = None
        if any(g.startswith("sp-w") for g in need_g) and GC["inc"] is not None:
            Rw = r2x(Gr, seed(GC["inc"], c["fam"])[None], *walk_of(bb, "c0"))[0].reshape(1, 1, 64, 64)
        for g in need_g:
            if not g.startswith("sp-"):
                continue
            r, q, b = spec(g); Gd[g] = {}
            for m, (mo, C) in P.items():
                s = side[m]
                z = (S92.mm(CA[m]) * Gd["inc"][m]) if r == "cg" else F.adaptive_avg_pool2d(Rw, s).reshape(-1)
                idx = z.topk(max(1, round(q * s * s))).indices
                Gd[g][m] = S93.g_multi(Hf[m], (1 - b) * mo + b * Hf[m][idx].mean(0), C, GAIN)
            GC[g] = cons(Gd[g])
        rows = []; base = {}
        for k in keys:
            g, cv = k.split("|"); f = fam_of(bb, cv)
            if (g, f) not in base:
                base[(g, f)] = seed(GC[g], f)
            s = base[(g, f)]
            if cv == "p05":
                s = s ** 0.5
            elif cv == "p07":
                s = s ** 0.7
            elif cv == "fill" and GC[g] is not None:
                if ("none", f) not in base:
                    base[("none", f)] = seed(None, f)
                s = S92.mm(s + 0.5 * GC[g]["_64"] * (base[("none", f)] >= 0.05).float())
            rows.append((k, s, walk_of(bb, cv)))
        out = {}
        for wc in sorted({w for _, _, w in rows}):
            ks = [k for k, _, w in rows if w == wc]; S = torch.stack([s for _, s, w in rows if w == wc])
            Rr = r2x(Gr, S, *wc)
            for i, k in enumerate(ks):
                out[k] = (S[i], Rr[i])
        del Gr
    torch.cuda.empty_cache()
    return out


def dev_keys(bb):
    return [f"{g}|{cv}" for g in DIAG + GATES for cv in COVS if not (g == "none" and cv == "fill")]


# ---------------------------------------------------------------- dev
def dev(a):
    from PIL import Image
    import jc_ours44 as O44
    import jc_realvoc as R
    c = inc(a.bb); pipe, rec = S93.backbone(a.bb); fits = S4.Fits(a.bb, [c]); Wm = R.word_map(); K = dev_keys(a.bb)
    md = W / a.bb / "dev" / "maps"; md.mkdir(parents=True, exist_ok=True)
    X = jload(DEVD / "items.json")[a.shard::a.num_shards][: a.limit or None]; rd = W94 / a.bb / "s2" / "maps"; rk = S4.name(c); nchk = 0
    print(f"[sd112:dev:{a.bb}] {len(K)} maps per item", flush=True)
    for x in X:
        o = md / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); key, word = O44.keyword({"coco60d": "coco"}.get(x["col"], x["col"]), x["name"], Wm)
        img = np.asarray(Image.open(ROOT / x["path"]).convert("RGB")); mk = np.load(DEVD / "masks" / f"{x['id']}.npz")
        res = compute(a.bb, pipe, rec, fits, img, key, word, K, mk)
        d = {k: v[1].reshape(64, 64).float().cpu().numpy().astype(np.float16) for k, v in res.items()}
        assert all(np.isfinite(v).all() for v in d.values()) and len(d) == len(K)
        if nchk < 3 and (rd / o.name).exists():
            dm = float(np.abs(d["inc|c0"].astype(np.float32) - np.load(rd / o.name)[rk].astype(np.float32)).max()); nchk += 1
            print(f"  check inc|c0 vs stored run 94 dev map: {dm:.1e}", flush=True); assert dm < 0.05
        tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **d); os.replace(tmp, o)
        print(f"[sd112:dev:{a.bb}] {x['id']} {x['name']} {time.perf_counter() - t0:.1f}s", flush=True)


def score(a):
    from multiprocessing import get_context
    X = {x["id"]: x for x in jload(DEVD / "items.json")}; sd = W / a.bb / "dev"; od = sd / "scores"; od.mkdir(parents=True, exist_ok=True)
    jobs = [(str(f), str(ROOT / X[f.stem]["path"]), str(DEVD / "masks" / f.name), str(od / f.name))
            for f in sorted((sd / "maps").glob("*.npz")) if ".tmp" not in f.name]
    with get_context("fork").Pool(a.workers) as p:
        for i, _ in enumerate(p.imap_unordered(S92._score_one, jobs, chunksize=4)):
            if i % 500 == 0:
                print(f"scored {i + 1} / {len(jobs)}", flush=True)
    print(f"scored {len(jobs)} ({a.bb})", flush=True)


def select(a):
    X = jload(DEVD / "items.json"); sd = W / a.bb / "dev"; per = {}
    for f in sorted((sd / "scores").glob("*.npz")):
        if ".tmp" not in f.name:
            z = np.load(f); per[f.stem] = {str(k): c for k, c in zip(z["keys"], z["c"])}
    it = [x for x in X if x["id"] in per]; K = dev_keys(a.bb)
    assert all(set(K) == set(per[x["id"]]) for x in it)
    C = {k: np.stack([per[x["id"]][k] for x in it]) for k in K}; E = S4.Cols(it, a.boot)
    sc = {k: E.score(v[:, I55]) for k, v in C.items()}; cl = {k: E.cols(v[:, I55]) for k, v in C.items()}

    def rule(ref, cands):
        b = E.boot(C[ref][:, I55]); lb = {k: float(np.percentile(E.boot(C[k][:, I55]) - b, 2.5)) for k in cands}
        ok = {k for k in cands if all(cl[k][q] >= cl[ref][q] - GUARD for q in cl[ref])}
        ad = {k for k in ok if sc[k] >= sc[ref] + MARGIN and lb[k] > 0}
        return (max(ad, key=lambda k: sc[k]) if ad else ref), lb, ok
    k0 = "inc|c0"
    w1, lb1, ok1 = rule(k0, [f"{g}|c0" for g in SP])
    if os.environ.get("SD112_SMOKE_ADOPT"):                      # smoke only: exercise the eval path with a new arm
        w1 = max((f"{g}|c0" for g in SP), key=lambda k: sc[k])
    g1 = w1.split("|")[0]
    w2, lb2, ok2 = rule(w1, [f"{g1}|{cv}" for cv in COVS[1:]])
    if os.environ.get("SD112_SMOKE_ADOPT"):
        w2 = max((f"{g1}|{cv}" for cv in COVS[1:]), key=lambda k: sc[k])
    ts = {th: E.score(C[w2][:, i]) for i, th in enumerate(THRS)}; bt = max(ts, key=lambda th: (ts[th], th == 0.55))
    thr = bt if ts[bt] >= ts[0.55] + MARGIN else 0.55
    res = {"bb": a.bb, "name": w2, "stage1": w1, "score": sc[w2], "inc_score": sc[k0], "adopted": w2 != k0, "thr": thr,
           "thr_scores": ts, "items": len(it)}
    L = [f"# Run 112 dev ({a.bb}): self-positive gate + in-object coverage\n",
         f"dev94, {len(it)} items; guided filter; class-macro mIoU at 0.55, mean of the columns "
         f"({', '.join(f'{q} {len(E.ix[q])}' for q in E.S)}). Rule (each stage): a candidate replaces the reference if ≥ {MARGIN} "
         f"better, bootstrap 95% lower bound > 0, no column more than {GUARD} below. Stage 1: self-positive gates vs `inc|c0`; "
         f"stage 2: coverage options on the stage-1 gate; then the threshold (≥ {MARGIN} over 0.55).\n",
         f"Incumbent `inc|c0` {sc[k0]:.4f}; stage 1 → `{w1}` {sc[w1]:.4f}; stage 2 → `{w2}` {sc[w2]:.4f}; "
         f"**{'adopted' if w2 != k0 else 'incumbent kept'}**; threshold **{thr:g}** (" + ", ".join(f"{th:g} {v:.4f}" for th, v in ts.items()) + ")\n",
         "## Stage 1: gate (coverage c0)\n", "| Gate | Score | − inc [LB] | " + " | ".join(E.S) + " | guard |", "|---|---:|---:|" + "---:|" * len(E.S) + "---|"]
    for k in sorted([f"{g}|c0" for g in DIAG + GATES], key=lambda k: -sc[k]):
        L.append(f"| `{k}` | {sc[k]:.4f} | {sc[k] - sc[k0]:+.4f} [{lb1.get(k, np.nan):+.4f}] | " + " | ".join(f"{cl[k][q]:.4f}" for q in E.S) +
                 f" | {'ok' if k in ok1 else 'fails' if k in lb1 else '—'} |")
    L += [f"\n## Stage 2: coverage on `{g1}`\n", "| Coverage | Score | − stage 1 [LB] | " + " | ".join(E.S) + " | guard |",
          "|---|---:|---:|" + "---:|" * len(E.S) + "---|"]
    for cv in COVS:
        k = f"{g1}|{cv}"
        L.append(f"| `{cv}` | {sc[k]:.4f} | {sc[k] - sc[w1]:+.4f} [{lb2.get(k, np.nan):+.4f}] | " + " | ".join(f"{cl[k][q]:.4f}" for q in E.S) +
                 f" | {'ok' if k in ok2 else 'fails' if k in lb2 else '—'} |")
    L += ["\n## All gates x coverage (descriptive; none and perfect gate are diagnostics)\n", "| Gate | " + " | ".join(COVS) + " |", "|---|" + "---:|" * len(COVS)]
    for g in DIAG + GATES:
        L.append(f"| `{g}` | " + " | ".join(f"{sc[f'{g}|{cv}']:.4f}" if f"{g}|{cv}" in sc else "—" for cv in COVS) + " |")
    txt = "\n".join(L) + "\n"; print(txt)
    (W / a.bb).mkdir(parents=True, exist_ok=True); (W / a.bb / "choice.json").write_text(json.dumps(res, indent=1))
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"dev_{a.bb}{a.tag}.md").write_text(txt)


def choice(bb):
    return jload(W / bb / "choice.json")


# ---------------------------------------------------------------- evaluation
def eval_(a):
    import jc_realvoc as R
    c = choice(a.bb)
    if not c["adopted"]:
        print(f"[sd112:eval:{a.bb}] incumbent kept: no capture (report uses run 94's capture)", flush=True); return
    E = {"inc-n": "none|c0", "inc-g": "inc|c0", "new-g": c["name"]}; nm = list(E)
    pipe, rec = S93.backbone(a.bb); fits = S4.Fits(a.bb, [inc(a.bb)]); Wm = R.word_map()
    dom = "real" if a.src in ("voc", "context", "coco") else "gen"; s = a.src if dom == "real" else a.src[1:]
    out = W / a.bb / "eval" / f"cap_{dom}_{s}"; out.mkdir(parents=True, exist_ok=True)
    ref = W94 / a.bb / "eval" / f"cap_{dom}_{s}"; rk = "new-g|R2"; nchk = 0
    print(f"[sd112:eval:{a.bb}:{a.src}] " + "; ".join(f"{k} {v}" for k, v in E.items()), flush=True)
    for x in S92.eval_items(a):
        o = out / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); img, key, word, cls = S92.eval_image(a.src, x, Wm)
        res = compute(a.bb, pipe, rec, fits, img, key, word, list(dict.fromkeys(E.values())))
        arr = [res[E[k]][0] for k in nm] + [res[E[k]][1] for k in nm]
        arr = np.stack([v.float().cpu().numpy() for v in arr]).reshape(-1, 64, 64); assert np.isfinite(arr).all()
        extra = {"cls": cls}
        if dom == "real":
            extra["area"] = float(x["area"])
        else:
            z = np.load(x["gen"]); extra.update(truth=z["truth"], image=z["image"], half=z["half"], wi=z["wi"])
        if nchk < 5 and (ref / f"{x['id']}.npz").exists():
            zr = np.load(ref / f"{x['id']}.npz"); rn = [str(v) for v in zr["names"]]
            if rk in rn:
                dm = float(np.abs(arr[len(nm) + nm.index("inc-g")] - zr["maps"][rn.index(rk)].astype(np.float32)).max())
                print(f"  check inc-g vs stored run 94 capture: {dm:.1e}", flush=True); nchk += 1
        tmp = o.with_name(o.stem + ".tmp.npz")
        np.savez(tmp, maps=arr.astype(np.float16), names=np.array([f"{k}|seed" for k in nm] + [f"{k}|R2" for k in nm]), **extra)
        os.replace(tmp, o)
        print(f"[sd112:eval:{a.bb}:{a.src}] {x['id']} {cls} {time.perf_counter() - t0:.1f}s", flush=True)


# ---------------------------------------------------------------- report
def report(a):
    import jc_score44 as S44
    from jc_ladder70 import Set
    from jc_real44 import VOC20
    D30, H30 = S93.split30(); THRG = [round(float(v), 3) for v in S44.THR]
    sets = [("real", "voc", "PASCAL VOC"), ("real", "context", "PASCAL Context"), ("real", "coco", "COCO-Object"),
            ("gen", "voc", "VOC-Sim"), ("gen", "coco", "COCO-Cap")]
    ch = {bb: choice(bb) for bb in BBS}; t94 = {bb: jload(W94 / bb / "choice2.json").get("thr", 0.55) for bb in BBS}
    # (key -> (score dir, stored name, threshold))
    S21 = W / "sd21" / "eval" if ch["sd21"]["adopted"] else W94 / "sd21" / "eval"
    src = {"sd15:p94-n": (W94 / "sd15" / "eval", "new-n", t94["sd15"]), "sd15:p94-g": (W94 / "sd15" / "eval", "new-g", t94["sd15"]),
           "sd21:inc-n": (S21, "inc-n" if ch["sd21"]["adopted"] else "new-n", t94["sd21"]),
           "sd21:inc-g": (S21, "inc-g" if ch["sd21"]["adopted"] else "new-g", t94["sd21"]),
           "sd21:new-g": (S21, "new-g", ch["sd21"]["thr"] if ch["sd21"]["adopted"] else t94["sd21"])}
    if ch["sd15"]["adopted"]:
        src |= {"sd15:inc-g": (W / "sd15" / "eval", "inc-g", t94["sd15"]), "sd15:new-g": (W / "sd15" / "eval", "new-g", ch["sd15"]["thr"])}

    def ld(d, dom, s):
        d = d / f"scores_{dom}_{s}"
        fs = sorted(f for f in d.glob("*.npz") if ".tmp" not in f.name) if d.exists() else []
        return {f.stem: np.load(f) for f in fs} if fs else None
    D = {}
    for dom, s, nm in sets:
        dirs = {v[0] for v in src.values()}; Zs = {d: ld(d, dom, s) for d in dirs}
        if any(z is None for z in Zs.values()):
            print(f"skip {nm}: missing scores"); continue
        ids = sorted(set.intersection(*[set(z) for z in Zs.values()]))
        z0 = Zs[W94 / "sd15" / "eval"]; cls = np.array([str(z0[i]["cls"]) for i in ids]); grp = np.array([str(z0[i]["img"]) for i in ids])
        area = np.array([float(z0[i]["area"]) for i in ids]) if dom == "real" else None
        val = {k: np.stack([Zs[d][i][f"{n}|R2|g"][THRG.index(th)] for i in ids]) for k, (d, n, th) in src.items()}
        subs = [(nm, np.ones(len(ids), bool))]
        if nm in ("COCO-Object", "PASCAL Context"):
            pre = "COCO" if nm == "COCO-Object" else "Context"
            subs += [(f"{pre}, 20 VOC classes", np.isin(cls, VOC20)), (f"{pre}, 30 dev classes", np.isin(cls, D30)),
                     (f"{pre}, 30 held-out classes", np.isin(cls, H30))]
        for lab, sl in subs:
            if sl.sum():
                D[lab] = (Set(cls[sl], grp[sl], a.boot, seed=SEED), {k: v[sl] for k, v in val.items()}, int(sl.sum()),
                          None if area is None else area[sl])
    rows = [("SD 1.5, run 94, no gate", "sd15:p94-n"), ("SD 1.5, run 94 NEGATE (paper)", "sd15:p94-g")]
    if ch["sd15"]["adopted"]:
        rows += [("SD 1.5, run 94 NEGATE (run 112 capture)", "sd15:inc-g"), ("SD 1.5, run 112 NEGATE", "sd15:new-g")]
    rows += [("SD 2.1, no gate", "sd21:inc-n"), ("SD 2.1, run 94 NEGATE", "sd21:inc-g"), ("SD 2.1, run 112 NEGATE", "sd21:new-g")]
    L = ["# Run 112: self-positive gate + in-object coverage (`PLAN.md`)\n",
         "Class-macro mIoU, guided filter; each backbone's arms share one capture per item; photo / image bootstrap "
         f"({a.boot}). SD 1.5 paper numbers are run 94's saved capture of the same items.",
         *[f"- {bb}: chosen `{ch[bb]['name']}` ({'adopted' if ch[bb]['adopted'] else 'incumbent kept'}), threshold {ch[bb]['thr']:g}" for bb in BBS], "",
         "| | " + " | ".join(f"{k} ({v[2]})" for k, v in D.items()) + " |", "|---|" + "---:|" * len(D)]
    for lab, k in rows:
        L.append(f"| {lab} | " + " | ".join(f"{S.miou(V[k]):.3f}" for S, V, _, _ in D.values()) + " |")
    comps = [("SD 2.1 run 112 − SD 1.5 run 94 (NEGATE)", "sd21:new-g", "sd15:p94-g"), ("SD 2.1 run 112 − run 94 (NEGATE)", "sd21:new-g", "sd21:inc-g"),
             ("SD 2.1 gate gain, run 112", "sd21:new-g", "sd21:inc-n"), ("SD 2.1 gate gain, run 94", "sd21:inc-g", "sd21:inc-n"),
             ("SD 1.5 gate gain, run 94", "sd15:p94-g", "sd15:p94-n")]
    if ch["sd15"]["adopted"]:
        comps += [("SD 1.5 run 112 − run 94 (NEGATE, same capture)", "sd15:new-g", "sd15:inc-g"),
                  ("SD 2.1 run 112 − SD 1.5 run 112 (NEGATE)", "sd21:new-g", "sd15:new-g")]
    L += ["\n## Differences [95%]\n", "| | " + " | ".join(D) + " |", "|---|" + "---|" * len(D)]
    for lab, x, y in comps:
        cc = []
        for S, V, _, _ in D.values():
            d = S.boot(V[x]) - S.boot(V[y]); cc.append(f"{S.miou(V[x]) - S.miou(V[y]):+.3f} [{np.nanpercentile(d, 2.5):+.3f}, {np.nanpercentile(d, 97.5):+.3f}]")
        L.append(f"| {lab} | " + " | ".join(cc) + " |")
    L += ["\n## Change vs run 94 NEGATE by object size (mean item IoU change, same capture, descriptive)\n", "| Set | area | n | SD 2.1 | SD 1.5 |",
          "|---|---|---:|---:|---:|"]
    iou = lambda v: v[:, 0] / np.maximum(v[:, :3].sum(1), 1)
    for lab in ("PASCAL VOC", "PASCAL Context", "COCO-Object"):
        if lab not in D:
            continue
        _, V, _, ar = D[lab]
        for lo, hi in ((0, .02), (.02, .1), (.1, .3), (.3, 1.01)):
            m = (ar >= lo) & (ar < hi)
            g = lambda x, y: f"{float((iou(V[x][m]) - iou(V[y][m])).mean()):+.3f}" if x in V else "—"
            L.append(f"| {lab} | {lo}–{min(hi, 1)} | {int(m.sum())} | {g('sd21:new-g', 'sd21:inc-g')} | {g('sd15:new-g', 'sd15:inc-g')} |")
    real = [k for k in ("PASCAL VOC", "PASCAL Context", "COCO-Object") if k in D]
    gen = [k for k in ("VOC-Sim", "COCO-Cap") if k in D]

    def mean_(ks, x, y):
        pt = np.mean([D[k][0].miou(D[k][1][x]) - D[k][0].miou(D[k][1][y]) for k in ks])
        bd = np.mean([D[k][0].boot(D[k][1][x]) - D[k][0].boot(D[k][1][y]) for k in ks], 0)
        return pt, np.nanpercentile(bd, 2.5), np.nanpercentile(bd, 97.5)
    tests = []
    if len(real) == 3:
        tests += [("Primary: SD 2.1 NEGATE (run 112) − SD 1.5 NEGATE (run 94), mean over the three real sets", real, "sd21:new-g", "sd15:p94-g", -0.010, "non-inferiority"),
                  ("Secondary 1: SD 2.1 run 112 − run 94 (NEGATE, same capture), mean over the three real sets", real, "sd21:new-g", "sd21:inc-g", 0.0, "improvement")]
        if ch["sd15"]["adopted"]:
            tests += [("Secondary 3: SD 1.5 run 112 − run 94 (NEGATE, same capture), mean over the three real sets", real, "sd15:new-g", "sd15:inc-g", 0.0, "improvement"),
                      ("Secondary 4: SD 2.1 run 112 − SD 1.5 run 112 (NEGATE), mean over the three real sets", real, "sd21:new-g", "sd15:new-g", -0.010, "non-inferiority")]
    if len(gen) == 2:
        tests += [("Secondary 2: SD 2.1 NEGATE (run 112) − SD 1.5 NEGATE (run 94), mean over VOC-Sim and COCO-Cap", gen, "sd21:new-g", "sd15:p94-g", -0.010, "non-inferiority")]
        if ch["sd15"]["adopted"]:
            tests += [("Secondary 3b: SD 1.5 run 112 − run 94 (NEGATE, same capture), mean over VOC-Sim and COCO-Cap", gen, "sd15:new-g", "sd15:inc-g", -0.010, "non-inferiority")]
    for lab, ks, x, y, bar, kind in tests:
        pt, lo, hi = mean_(ks, x, y)
        L.append(f"\n**{lab} = {pt:+.3f} [{lo:+.3f}, {hi:+.3f}] → {'PASSED' if lo > bar else 'FAILED'}** ({kind}: lower bound must be > {bar:+.3f})")
    txt = "\n".join(L) + "\n"; print(txt); OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result{a.tag}.md").write_text(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("dev", "score", "select", "eval", "report"):
        p = sp.add_parser(c); p.add_argument("--bb", choices=list(BBS), default="sd21")
        p.add_argument("--src", choices=["voc", "context", "coco", "gvoc", "gcoco"], default="voc")
        p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1)
        p.add_argument("--limit", type=int, default=0); p.add_argument("--workers", type=int, default=16)
        p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
    a = ap.parse_args()
    {"dev": dev, "score": score, "select": select, "eval": eval_, "report": report}[a.cmd](a)
