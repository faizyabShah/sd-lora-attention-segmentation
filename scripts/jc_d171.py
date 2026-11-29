#!/usr/bin/env python3
"""Run 71 (runs/71_hierarchy_both/PLAN.md): BRACE's hierarchy (V3) with / without the gate and SA-guided weights next to the
current method (one-pass graph, re-seeding, guided filter), one capture per item, all five benchmarks.

capture-real --set voc|context|coco   one t = 100 pass per item (run 66's items, word, profiles)
capture-gen  --set voc|coco           stage A: regeneration (run 66's procedure) -> seeds + V3gen (generation-time SA)
                                      stage B: one t = 100 pass over the same generated image -> D1 / R2 / V3
score: D166_WORK=$W D166_GUIDED=D1,R2,V3,V3gen D166_CRF=R2,V3,V3gen D166_CRF_SEEDS=uL,w-,wL python scripts/jc_d166.py score ...
report -> runs/71_hierarchy_both/result.md
Seeds: u- uniform, uL uniform + MK4-LR gate (gamma 1, current), w- A3 SA-guided weights (BRACE), wL A3 + gate."""
from __future__ import annotations
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
W = Path(os.environ.get("D166_WORK", "/home/shafa/sg_comp/jc_d171"))
UP = [f"up_blocks.3.attentions.{i}.transformer_blocks.0.attn1" for i in range(3)]
SEEDS = ("u-", "uL", "w-", "wL")


def onepass_maps(R, rec, S):
    """S [4, 4096] min-maxed seeds; rec holds one t = 100 pass. -> {prop: [4, 4096]} for D1, R2, V3."""
    import torch
    import jc_d166 as D66
    from src.segmentation.sg25_sa import _attention
    G = D66.graph([rec.pair_qk[m] for m in UP]); D1, R2 = D66.d1_r2(G, S); del G
    H = {g: _attention(rec.grid_qk[g], g) for g in R.SA}
    V3 = torch.stack([R.propagate(H, s.reshape(64, 64), v3=True)["V3"].reshape(-1) for s in S]); del H
    return {"D1": D1, "R2": R2, "V3": V3}


def save(o, maps, props, **extra):
    arr = np.stack([maps[p][i].float().cpu().numpy().reshape(64, 64) for i in range(len(SEEDS)) for p in props])
    assert np.isfinite(arr).all()
    names = [f"{s}|{p}" for s in SEEDS for p in props]
    tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, maps=arr.astype(np.float16), names=np.array(names), **extra); os.replace(tmp, o)


def capture_real(a):
    import torch
    from PIL import Image
    import jc_ours44 as O44, jc_d166 as D66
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
            if o.exists(): continue
            t0 = time.perf_counter(); key, word = O44.keyword(a.set, x["cls"], Wm)
            path = O44.COCO / x["path"] if a.set == "coco" else ROOT / x["path"]
            R.one_pass(pipe, rec, np.asarray(Image.open(path).convert("RGB")), f"A photograph of a {word}", word)
            Q = R.qbar(rec); res = {m: math.isqrt(q.shape[0]) for m, q in Q.items()}
            base = {m: g for m, q in Q.items() if (g := R37.g_mk4(P, key, m, q)) is not None}
            L = G36.consensus(base, {m: (1.0 if res[m] < 64 else 0.0) for m in base}) if base else {}
            gate = R37.powered(L, Q, 1.0); w_a3 = R.layer_weights(rec)
            S = torch.stack([R.make_seed(rec, w, g).float().reshape(-1) for w, g in ((w_u, None), (w_u, gate), (w_a3, None), (w_a3, gate))])
            S = D66.mmb(S); maps = {"seed": S, **onepass_maps(R, rec, S)}
            if not checked:                                  # the current-method arm must reproduce run 66 exactly
                f66 = Path("/home/shafa/sg_comp/jc_d166") / f"cap_real_{a.set}" / f"{x['id']}.npz"
                if f66.exists():
                    z = np.load(f66); n66 = [str(n) for n in z["names"]]
                    for p in ("seed", "R2"):
                        d = np.abs(z["maps"][n66.index(f"uL|{p}")].astype(np.float32).reshape(-1) - maps[p][1].cpu().numpy()).max()
                        print(f"check {x['id']} uL|{p} vs run 66: max |diff| {d:.1e}", flush=True)
                checked = True
            save(o, maps, ("seed", "D1", "R2", "V3"), cls=x["cls"], miss=len(Q) - len(base), area=float(x["area"]))
            print(f"[d171:{a.set}] {x['id']} {x['cls']} {time.perf_counter() - t0:.1f}s", flush=True)
            rec.clear(); torch.cuda.empty_cache()


def capture_gen_a(a):
    import torch
    import jc_d158 as D, jc_d166 as D66
    E = D.E; G38, G36, T, J, AB, M = E.G38, E.G36, E.T, E.J, E.AB, E.M
    rt = J.make_runtime(G36.MODEL); md = rt["modules"]; assert md[64] == UP[2]
    rt["recorder_class"].extra_sa = (md[16], md[32], UP[0], UP[1])
    FIT = torch.load(E.WORK / "fit.pt", weights_only=False); Sp = E.load_split("")
    out = W / f"capA_gen_{a.set}"; out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in E.nr.rows(a.set) if r["image_id"] in Sp][a.shard::a.num_shards]
    rows = rows[:a.limit] if a.limit else rows
    with torch.no_grad():
        for row in rows:
            iid = row["image_id"]; o = out / f"{iid}.npz"
            if o.exists(): continue
            t0 = time.perf_counter(); x = Sp[iid]; rec, sample = J.generate(rt, row, a.set); lab = AB.label(row)
            sa = {16: rec.multiscale_qk[md[16]], 32: rec.multiscale_qk[md[32]], 64: rec.sa_qk}
            Q = {m: q.to(E.DEV) for m, q in T.qbar(rec).items()}; Tw, Tu = G38.tsums(rec)
            mres = {m: math.isqrt(q.shape[0]) for m, q in Q.items()}; base = {}
            for m, q in Q.items():
                mo, C = E.profile_for(FIT, "H", iid, x, lab, m)
                if mo is not None and C is not None:
                    base[m] = M.g_multi(q, mo.to(E.DEV), C.to(E.DEV))
            lr = G36.consensus(base, {m: (1.0 if mres[m] < 64 else 0.0) for m in base}); g = G38.powered(lr, Q, E.GAMMA)
            seeds = torch.stack([G38.make_seed(Tu), G38.make_seed(Tu, g), G38.make_seed(Tw), G38.make_seed(Tw, g)]).float()
            _, V3g = G38.propagate(sa, seeds)
            S = D66.mmb(seeds.reshape(4, -1))
            save(o, {"seed": S, "V3gen": V3g.reshape(4, -1)}, ("seed", "V3gen"), cls=lab, truth=np.asarray(sample.target_mask, bool),
                 image=np.asarray(sample.generated_image, np.uint8), half=x["half"], wi=x["wi"])
            print(f"[d171:genA-{a.set}] {iid} {lab} {time.perf_counter() - t0:.1f}s", flush=True)
            J.cleanup(rt, rec, sample); del sa; torch.cuda.empty_cache()


def capture_gen_b(a):
    import torch
    import jc_ours44 as O44
    R = O44.R; pipe, rec = R.load()
    src = W / f"capA_gen_{a.set}"; out = W / f"cap_gen_{a.set}"; out.mkdir(parents=True, exist_ok=True)
    fs = sorted(f for f in src.glob("*.npz") if ".tmp" not in f.name)[a.shard::a.num_shards]
    fs = fs[:a.limit] if a.limit else fs
    with torch.no_grad():
        for f in fs:
            o = out / f.name
            if o.exists(): continue
            t0 = time.perf_counter(); z = np.load(f); names = [str(n) for n in z["names"]]; word = str(z["cls"])
            R.one_pass(pipe, rec, z["image"], f"A photograph of a {word}", word)
            S = torch.from_numpy(np.stack([z["maps"][names.index(f"{s}|seed")].astype(np.float32).reshape(-1) for s in SEEDS])).cuda()
            V3g = torch.from_numpy(np.stack([z["maps"][names.index(f"{s}|V3gen")].astype(np.float32).reshape(-1) for s in SEEDS])).cuda()
            maps = {"seed": S, "V3gen": V3g, **onepass_maps(R, rec, S)}
            save(o, maps, ("seed", "D1", "R2", "V3", "V3gen"), cls=z["cls"], truth=z["truth"], image=z["image"], half=z["half"], wi=z["wi"])
            print(f"[d171:genB-{a.set}] {f.stem} {word} {time.perf_counter() - t0:.1f}s", flush=True)
            rec.clear(); torch.cuda.empty_cache()


def report(a):
    import jc_score44 as S44
    from jc_ladder70 import Set
    T55 = S44.T55; at = lambda v: v[T55] if v.ndim == 2 else v
    def load(d):
        return {f.stem: np.load(f) for f in sorted(d.glob("*.npz")) if ".tmp" not in f.name}
    SETS = [("gen", "voc", "VOC-Sim"), ("gen", "coco", "COCO-Cap"), ("real", "voc", "PASCAL VOC"), ("real", "context", "PASCAL Context"), ("real", "coco", "COCO-Object")]
    cols = []
    for dom, s, nm in SETS:
        Z = load(W / f"scores_{dom}_{s}")
        if not Z: continue
        ids = sorted(Z); grp = [str(Z[i]["img"]) for i in ids]
        S = Set(np.array([str(Z[i]["cls"]) for i in ids]), np.array(grp), a.boot)
        get = lambda k, Z=Z, ids=ids: np.stack([at(Z[i][k]) for i in ids]) if k in Z[ids[0]].files else None
        area = np.array([float(Z[i]["area"]) for i in ids]); cols.append((nm, dom, S, get, area))
    BR = lambda dom, w: f"{w}|V3gen|crf" if dom == "gen" else f"{w}|V3|crf"
    ROWS = [("current method: gate + walk + re-seeding + filter", lambda d: "uL|R2|g"), ("current, DenseCRF instead of filter", lambda d: "uL|R2|crf"),
            ("gate + walk (one walk)", lambda d: "uL|D1|raw"), ("gate + re-seeding (raw)", lambda d: "uL|R2|raw"),
            ("gate + hierarchy, one-pass SA (raw)", lambda d: "uL|V3|raw"), ("gate + hierarchy, one-pass SA + filter", lambda d: "uL|V3|g"),
            ("gate + hierarchy, one-pass SA + DenseCRF", lambda d: "uL|V3|crf"),
            ("gate + hierarchy, generation-time SA (raw)", lambda d: "uL|V3gen|raw" if d == "gen" else None),
            ("gate + hierarchy, generation-time SA + DenseCRF", lambda d: "uL|V3gen|crf" if d == "gen" else None),
            ("**BRACE** (SA-weighted seed, hierarchy, DenseCRF)", lambda d: BR(d, "w-")), ("**BRACE + gate**", lambda d: BR(d, "wL")),
            ("SA-weighted seed + gate, current propagation + filter", lambda d: "wL|R2|g"), ("no gate: current propagation + filter", lambda d: "u-|R2|g")]
    CON = [("1. BRACE + gate − current", lambda d: (BR(d, "wL"), "uL|R2|g")), ("2. BRACE − current", lambda d: (BR(d, "w-"), "uL|R2|g")),
           ("3a. hierarchy − one walk (gate, raw, one-pass SA)", lambda d: ("uL|V3|raw", "uL|D1|raw")),
           ("3b. hierarchy − re-seeding (gate, raw, one-pass SA)", lambda d: ("uL|V3|raw", "uL|R2|raw")),
           ("3c. hierarchy + DenseCRF − current", lambda d: ("uL|V3|crf", "uL|R2|g")),
           ("3d. generation-time − one-pass hierarchy (raw)", lambda d: ("uL|V3gen|raw", "uL|V3|raw") if d == "gen" else (None, None)),
           ("4. SA-weighted − uniform seed (current propagation + filter)", lambda d: ("wL|R2|g", "uL|R2|g")),
           ("5. DenseCRF − filter on the hierarchy", lambda d: ("uL|V3|crf", "uL|V3|g"))]
    hdr = "| | " + " | ".join(c[0] for c in cols) + " |"; sep = "|---|" + "---:|" * len(cols)
    L = ["# Run 71: BRACE's hierarchy with the gate, one capture, all five benchmarks (`PLAN.md`)\n",
         "Class-macro mIoU at 0.55; paired photo / image bootstrap (" + str(a.boot) + "). Every row of a column comes from the same capture. "
         + "; ".join(f"{c[0]}: {len(c[4])} items" for c in cols) + ". One-pass SA = the t = 100 pass over the image (real photos always; generated: run 70's recipe). "
         "Generation-time SA = the 11 recorded generation calls (BRACE as published; generated only).\n", "## 1. mIoU\n", hdr, sep]
    for lab, f in ROWS:
        cells = []
        for nm, dom, S, get, _ in cols:
            k = f(dom); v = get(k) if k else None; cells.append(f"{S.miou(v):.3f}" if v is not None else "—")
        L.append(f"| {lab} | " + " | ".join(cells) + " |")
    L += ["\n## 2. Differences [95%]\n", hdr, sep]
    for lab, f in CON:
        cells = []
        for nm, dom, S, get, _ in cols:
            k1, k2 = f(dom); v1, v2 = (get(k1), get(k2)) if k1 else (None, None)
            cells.append("{:+.3f} [{:+.3f}, {:+.3f}]".format(*S.delta(v1, v2)) if v1 is not None and v2 is not None else "—")
        L.append(f"| {lab} | " + " | ".join(cells) + " |")
    L += ["\n## 3. Contrast 1 by size (BRACE + gate − current)\n"]
    for nm, dom, S, get, area in cols:
        k1, k2 = BR(dom, "wL"), "uL|R2|g"
        for g, m in (("small", area < 0.05), ("not small", area >= 0.05)):
            ix = np.where(m)[0]
            if len(ix) < 5: continue
            Z = Set(S.C[S.ci[ix]], S.G[S.gi[ix]], a.boot)
            L.append(f"- {nm}, {g} ({len(ix)}): " + "{:+.3f} [{:+.3f}, {:+.3f}]".format(*Z.delta(get(k1)[ix], get(k2)[ix])))
    (ROOT / f"runs/71_hierarchy_both/result{a.tag}.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("capture-real", "capture-gen-a", "capture-gen-b"):
        p = sp.add_parser(c); p.add_argument("--set", required=True, choices=["voc", "context", "coco"])
        p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1); p.add_argument("--limit", type=int, default=0)
    p = sp.add_parser("report"); p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
    a = ap.parse_args(); {"capture-real": capture_real, "capture-gen-a": capture_gen_a, "capture-gen-b": capture_gen_b, "report": report}[a.cmd](a)
