#!/usr/bin/env python3
"""Run 77 (runs/77_sdxl_gate_blocks/PLAN.md; env trdp): SDXL gate profiles from many blocks, gate block set chosen on dev76,
then one measurement on VOC val and COCO val2017.

Fixed from run 76: SDXL base 1.0, t = 100, 1024 px, seed = uniform mean of all 60 low-level (32 x 32) blocks, walk graph
= first block of up_blocks.1.attentions.{0,1,2} attn1, two re-seeding rounds, threshold 0.55.

prof     (CPU) run 42's 1,600 size-20 profile photos -> <W>/ov42/items_prof.json; block ranking -> <W>/sets.json
dump     (GPU) [--shard k --num-shards n] jc_ov42.dump with the 60 low-level blocks -> <W>/ov42/dump/
fit      (CPU) --part k --nparts n : size-20 profiles for modules i % n == k -> <W>/ov42/fit_part{k}.pt
merge    (CPU) -> <W>/ov42/fit.pt
dev      (GPU) dev76: seeds none + every arm -> <W>/mapsB/ ; scoreB (CPU) ; select (CPU) -> stageB.md, <W>/choice.json
capture  (GPU) --set voc|coco [--shard] : none + chosen arm in run 75's format -> <W>/final/cap_real_<set>/
report   (CPU) -> runs/77_sdxl_gate_blocks/result.md
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import jc_lab76 as L76  # noqa: E402

W = Path(os.environ.get("LAB77_WORK", "/home/shafa/sg_comp/jc_lab77"))
OUT = ROOT / "runs/77_sdxl_gate_blocks"
T, PX, FAM, GRAPH = 100, 1024, "low|all", "first"
ARMS = ("F6", "T5", "T10", "T20", "A60", "P60")       # order = preference on ties (rule C)


def low_blocks(rec):
    return [m for m in rec.ca_order if m.startswith(L76.XL_LOW)]


# ---------------------------------------------------------------- profiles
def prof(a):
    import jc_ov42 as O0
    src = json.loads((O0.WORK / "items_prof.json").read_text()); keep = [x for x in src["items"] if x["rank"] < 20]
    assert len(keep) == 1600
    (W / "ov42").mkdir(parents=True, exist_ok=True); (W / "ov42" / "items_prof.json").write_text(json.dumps(dict(src, items=keep)))
    keys, C, it = L76.load_scores("sdxl"); ki = {k: i for i, k in enumerate(keys)}; r = []
    for k in keys:
        if k.startswith(f"ca|t{T}_px{PX}|") and k.split("|", 2)[2].startswith(L76.XL_LOW):
            r.append(((L76.miou(C[:, ki[k]], it, "voc") + L76.miou(C[:, ki[k]], it, "coco")) / 2, k.split("|", 2)[2]))
    r.sort(key=lambda x: (-x[0], x[1])); assert len(r) == 60
    S = {"F6": sorted(m for _, m in r if ".transformer_blocks.0." in m), "T5": [m for _, m in r[:5]], "T10": [m for _, m in r[:10]],
         "T20": [m for _, m in r[:20]], "A60": sorted(m for _, m in r), "ranking": [[round(s, 4), m] for s, m in r]}
    assert len(S["F6"]) == 6
    (W / "sets.json").write_text(json.dumps(S, indent=1)); print("sets: " + ", ".join(f"{k} {len(v)}" for k, v in S.items() if k != "ranking"), flush=True)


def patch():
    import jc_realvoc as R
    import jc_ov42 as O
    import jc_trio as Tr
    import jc_d175 as D

    def _load():
        pipe, rec, _ = L76.load("sdxl"); rec.ca_order = low_blocks(rec); rec.ca_names = set(rec.ca_order); rec.pair = set(); return pipe, rec

    def _pass(pipe, rec, img, prompt, word):
        L76.one_pass("sdxl", pipe, rec, img, prompt, word, T, PX)
    R.load = _load; R.one_pass = _pass; Tr.class_keys = D._xl_class_keys; O.WORK = W / "ov42"
    return O


def dump(a):
    O = patch(); O.dump(argparse.Namespace(shard=a.shard, num_shards=a.num_shards, max_items=a.limit, tag=""))


def fit(a):
    import torch
    import torch.nn.functional as F
    O = patch(); M = O.M; torch.set_num_threads(a.workers)
    Pj = json.loads((O.WORK / "items_prof.json").read_text())
    fs = sorted(f for f in (O.WORK / "dump").glob("p*.npz") if not f.stem.endswith(".tmp"))
    assert a.smoke or len(fs) == len(Pj["items"]), (len(fs), len(Pj["items"]))
    mods = [str(x) for x in np.load(fs[0])["modules"]]; mine = [i for i in range(len(mods)) if i % a.nparts == a.part]
    obj = defaultdict(list); neg = defaultdict(list)
    for f in fs:
        z = np.load(f); c = str(z["cls"]); r_ = int(z["rank"]); files = z.files
        for mi in mine:
            obj[(c, mi)].append((r_, torch.from_numpy(z[f"o_{mi:02d}"]), int(z[f"ko_{mi:02d}"])))
            for k in files:
                if k.startswith(f"n_{mi:02d}_"):
                    neg[(O.CLS80[int(k.split("_")[2])], mi)].append(torch.from_numpy(z[k].astype(np.float32)))
    FIT = {"mo": {}, "neg": {}}; nneg = {}
    for (c, mi), Lx in obj.items():
        Lx.sort(key=lambda x: x[0]); sub = Lx[:20]; FIT["mo"][(c, mods[mi])] = sum(x[1] for x in sub) / sum(x[2] for x in sub)
    for key in list(neg):
        c, mi = key; X = F.normalize(torch.cat(neg.pop(key)), dim=1); C4, _, _ = M.cluster(X, 4)
        FIT["neg"][(c, mods[mi])] = {4: C4}; nneg[key] = int(X.shape[0])
    torch.save({"fit": FIT, "modules": [mods[i] for i in mine], "nneg": nneg}, O.WORK / f"fit_part{a.part}.pt")
    print(f"fit part {a.part}/{a.nparts}: {len(fs)} photos; {len(mine)} modules; {len(obj)} object pairs; {len(nneg)} negative pairs; "
          f"negative queries min {min(nneg.values()) if nneg else 0}", flush=True)


def merge(a):
    import torch
    parts = sorted((W / "ov42").glob("fit_part*.pt")); FIT = {"mo": {}, "neg": {}}; mods = []
    assert len(parts) == a.nparts, parts
    for p in parts:
        d = torch.load(p, weights_only=False); FIT["mo"].update(d["fit"]["mo"]); FIT["neg"].update(d["fit"]["neg"]); mods += d["modules"]
    torch.save({"fit": {"20": FIT}, "modules": sorted(mods), "cfg": f"t{T}_px{PX}"}, W / "ov42" / "fit.pt")
    print(f"merged fit: {len(mods)} modules; {len(FIT['mo'])} object pairs; {len(FIT['neg'])} negative pairs", flush=True)


# ---------------------------------------------------------------- dev76 and benchmark captures
def _run(a, dev):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    import jc_realvoc as R
    import jc_ours44 as O44, jc_d166 as D66, jc_d175 as D, jc_trio as Tr
    R37, M = O44.R37, O44.M; Tr.class_keys = D._xl_class_keys
    pipe, rec, graphs = L76.load("sdxl"); Wm = R.word_map()
    P = M.to_dev({k: dict(v) for k, v in torch.load(W / "ov42" / "fit.pt", weights_only=False)["fit"]["20"].items()})
    S = json.loads((W / "sets.json").read_text())
    if dev:
        X = json.loads((L76.W / L76.SET / "items.json").read_text()); out = W / "mapsB"; arms = ("none",) + ARMS
    else:
        from jc_real44 import WORK as W44
        X = [x for x in json.loads((W44 / "items.json").read_text())[a.set] if x["primary"]]; out = W / "final" / f"cap_real_{a.set}"
        arms = ("none", json.loads((W / "choice.json").read_text())["arm"])
    X = X[a.shard::a.num_shards]; X = X[:a.limit] if a.limit else X; out.mkdir(parents=True, exist_ok=True); first = True
    for x in X:
        o = out / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter()
        key, word = O44.keyword(x["col"], x["name"], Wm) if dev else O44.keyword(a.set, x["cls"], Wm)
        path = (O44.COCO / x["path"]) if (not dev and a.set == "coco") else ROOT / x["path"]
        L76.one_pass("sdxl", pipe, rec, np.asarray(Image.open(path).convert("RGB")), f"A photograph of a {word}", word, T, PX)
        side = {m: math.isqrt(rec.ca[m].numel()) for m in rec.ca_order}; top = max(side.values())
        ms = L76.families("sdxl", side)[FAM]; g = math.isqrt(rec.pair_qk[graphs[GRAPH][0]][0].shape[1]); sd = {m: side[m] for m in ms}
        with torch.no_grad():
            Q = {m: F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1) for m in ms}
            base = {m: gg for m, q in Q.items() if (gg := R37.g_mk4(P, key, m, q)) is not None}
            G = {"none": None}
            for arm in arms:
                if arm == "none":
                    continue
                if arm == "P60":
                    G[arm] = {m: (base[m].clamp(0, 1) if m in base else torch.ones_like(rec.ca[m])) for m in ms}
                else:
                    sel = [m for m in S[arm] if m in base]
                    G[arm] = L76.consensus(base, sel, sd, top) if sel else None
            Sd = []
            for arm in arms:
                s = 0
                for m in ms:
                    v = rec.ca[m].float() * (1 if G[arm] is None else G[arm][m])
                    s = s + F.interpolate(v.reshape(1, 1, side[m], side[m]), size=(g, g), mode="bilinear", align_corners=False)[0, 0]
                s = (s / len(ms)).reshape(-1); Sd.append((s - s.min()) / (s.max() - s.min()).clamp_min(1e-12))
            Sd = torch.stack(Sd); Gr = D66.graph([rec.pair_qk[m] for m in graphs[GRAPH]]); _, R2 = D66.d1_r2(Gr, Sd); del Gr
        if first:
            print(f"[lab77:{'dev' if dev else a.set}] seed {len(ms)} blocks; gated {len(base)} of {len(ms)}; arms {arms}; "
                  + "; ".join(f"{k} {len(S[k])}" for k in ARMS if k in S), flush=True); first = False
        tmp = o.with_name(o.stem + ".tmp.npz")
        if dev:
            np.savez(tmp, **{f"{p}|{arm}": L76.to64(v[i], g).cpu().numpy().astype(np.float16) for p, v in (("seed", Sd), ("R2", R2)) for i, arm in enumerate(arms)})
        else:
            arr = np.stack([L76.to64(v[i], g).float().cpu().numpy() for i in range(2) for v in (Sd, R2)]); assert np.isfinite(arr).all()
            np.savez(tmp, maps=arr.astype(np.float16), names=np.array([f"{s}|{p}" for s in ("u-", "ours") for p in ("seed", "R2")]),
                     cls=x["cls"], miss=len(ms) - len(base), area=float(x["area"]))
        os.replace(tmp, o)
        print(f"[lab77:{'dev' if dev else a.set}] {x['id']} {time.perf_counter() - t0:.1f}s", flush=True)
        rec.clear(); torch.cuda.empty_cache()


def dev(a):
    _run(a, True)


def capture(a):
    _run(a, False)


def scoreB(a):
    import multiprocessing as mp
    import torch
    torch.set_num_threads(1); od = W / "scoresB"; od.mkdir(parents=True, exist_ok=True)
    fs = sorted(f for f in (W / "mapsB").glob("*.npz") if ".tmp" not in f.name)
    with mp.Pool(a.workers) as p:
        list(p.imap_unordered(L76._score_one, [(f, str(L76.W / L76.SET / "masks"), str(od)) for f in fs]))
    print(f"scored {len(fs)} dev76 items", flush=True)


def select(a):
    X = {x["id"]: x for x in json.loads((L76.W / L76.SET / "items.json").read_text())}
    fs = sorted(f for f in (W / "scoresB").glob("*.npz") if ".tmp" not in f.name); it = [X[f.stem] for f in fs]
    Z = [np.load(f) for f in fs]; keys = [str(k) for k in Z[0]["keys"]]; C = np.stack([z["c"] for z in Z]); ki = {k: i for i, k in enumerate(keys)}
    S = json.loads((W / "sets.json").read_text()); sc = {}
    L = ["# Run 77 stage B: SDXL gate block set on dev76 (`PLAN.md`)\n",
         f"Seed: all 60 low-level blocks, t {T}, {PX} px, graph {GRAPH}. Class-macro mIoU at 0.55, no filter; score = mean of VOC and COCO. "
         "Rule C: highest score; within 0.010 of it, the earliest arm in F6, T5, T10, T20, A60, P60.\n",
         f"{len(it)} items. Run 76's SDXL arm is F6.\n", "| arm | gate blocks | seed VOC / COCO | R2 VOC | R2 COCO | score |", "|---|---:|---|---:|---:|---:|"]
    for arm in ("none",) + ARMS:
        v, c = L76.miou(C[:, ki[f"R2|{arm}"]], it, "voc"), L76.miou(C[:, ki[f"R2|{arm}"]], it, "coco"); sc[arm] = (v + c) / 2
        sv, sco = L76.miou(C[:, ki[f"seed|{arm}"]], it, "voc"), L76.miou(C[:, ki[f"seed|{arm}"]], it, "coco")
        n = {"none": 0, "P60": 60}.get(arm, len(S.get(arm, [])))
        L.append(f"| {arm} | {n} | {sv:.3f} / {sco:.3f} | {v:.3f} | {c:.3f} | {sc[arm]:.3f} |")
    nz = lambda v: -1.0 if v != v else v                  # NaN (smoke: no COCO items) ranks last
    best = max(nz(sc[k]) for k in ARMS); ch = next(k for k in ARMS if nz(sc[k]) >= best - 0.010)
    L.append(f"\n**Chosen (rule C): {ch}** (score {sc[ch]:.3f}; none {sc['none']:.3f})."
             + (" Every gated arm is below none on dev76; the benchmark NEGATE row still uses the chosen arm." if best < nz(sc["none"]) else ""))
    L.append("\nBlock ranking (dev76 stage A single-block seed score, t100, 1024): " + ", ".join(f"`{m.replace('.attentions.', '.a').replace('.transformer_blocks.', '.b').removesuffix('.attn2')}` {s:.3f}" for s, m in S["ranking"][:20]))
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"stageB{a.tag}.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
    if not a.tag:
        (W / "choice.json").write_text(json.dumps({"arm": ch, "score": sc[ch], "none": sc["none"]}))


def report(a):
    import jc_score44 as S44
    from jc_ladder70 import Set
    T55 = S44.T55; at = lambda v: v[T55] if v.ndim == 2 else v
    src = [("SD 1.5", "fixed (paper)", Path("/home/shafa/sg_comp/jc_d173")),
           ("SD 2.1-base", "own settings (run 76)", L76.W / "sd21" / "final"),
           ("SDXL", "SD 1.5 settings (run 75)", Path("/home/shafa/sg_comp/jc_d175/sdxl")),
           ("SDXL", "own settings, first-block gate (run 76)", L76.W / "sdxl" / "final"),
           ("SDXL", f"own settings, gate {json.loads((W / 'choice.json').read_text())['arm']} (run 77)", W / "final")]
    cols = [("VOC val", "voc", None), ("COCO, 20 VOC classes", "coco", True), ("COCO, 60 other classes", "coco", False)]
    VOC20 = {"aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow", "dining table", "dog", "horse",
             "motorbike", "person", "potted plant", "sheep", "sofa", "train", "tv"}
    L = ["# Run 77: SDXL gate from many blocks, benchmark rows (`PLAN.md`)\n",
         "Class-macro mIoU at 0.55 with the edge-aware filter (run 66's scorer); paired photo bootstrap for NEGATE − none.\n",
         "## 1. mIoU\n", "| Backbone | Settings | Gate | " + " | ".join(c[0] for c in cols) + " |", "|---|---|---|" + "---:|" * 3]
    D = ["\n## 2. NEGATE − none [95%]\n", "| Backbone | Settings | " + " | ".join(c[0] for c in cols) + " |", "|---|---|" + "---|" * 3]
    for nm, st, d in src:
        cells = {}
        for cn, s, sub in cols:
            Z = [np.load(f) for f in sorted((d / f"scores_real_{s}").glob("*.npz")) if ".tmp" not in f.name] if (d / f"scores_real_{s}").exists() else []
            Z = [z for z in Z if sub is None or (str(z["cls"]) in VOC20) == sub]
            if not Z:
                cells[cn] = None; continue
            Sb = Set(np.array([str(z["cls"]) for z in Z]), np.array([str(z["img"]) for z in Z]), a.boot)
            g = lambda k: np.stack([at(z[k]) for z in Z])
            cells[cn] = (Sb.miou(g("u-|R2|g")), Sb.miou(g("ours|R2|g")), Sb.delta(g("ours|R2|g"), g("u-|R2|g")), len(Z))
        f = lambda v: "--" if v is None else f"{v:.3f}"
        L.append(f"| {nm} | {st} | none | " + " | ".join(f(c[0] if c else None) for c in cells.values()) + " |")
        L.append("| | | NEGATE | " + " | ".join(f(c[1] if c else None) for c in cells.values()) + " |")
        D.append(f"| {nm} | {st} | " + " | ".join("{:+.3f} [{:+.3f}, {:+.3f}]".format(*c[2]) if c else "--" for c in cells.values()) + " |")
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result{a.tag}.md").write_text("\n".join(L + D) + "\n"); print("\n".join(L + D))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("prof")
    for c in ("dump", "dev", "capture"):
        p = sp.add_parser(c); p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1)
        p.add_argument("--limit", type=int, default=0); p.add_argument("--set", default="voc", choices=["voc", "coco"])
    p = sp.add_parser("fit"); p.add_argument("--part", type=int, default=0); p.add_argument("--nparts", type=int, default=1)
    p.add_argument("--workers", type=int, default=16); p.add_argument("--smoke", action="store_true")
    p = sp.add_parser("merge"); p.add_argument("--nparts", type=int, default=1)
    p = sp.add_parser("scoreB"); p.add_argument("--workers", type=int, default=16)
    p = sp.add_parser("select"); p.add_argument("--tag", default="")
    p = sp.add_parser("report"); p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
    a = ap.parse_args()
    {"prof": prof, "dump": dump, "fit": fit, "merge": merge, "dev": dev, "capture": capture, "scoreB": scoreB, "select": select,
     "report": report}[a.cmd](a)
