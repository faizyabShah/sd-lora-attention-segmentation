"""Run 113: SD 2.1 stuff words read at a later noise step, chosen per photo (runs/113_sd21_stuff_step/PLAN.md).

Lab 113 (exploratory, dev94 photos): SD 2.1's gap to SD 1.5 sits largely in Context stuff words (water, mountain, ceiling, road,
floor, sky ...). Reading SD 2.1's cross-attention at t 600 instead of t 200 helps some of these words and hurts others; letting each
photo choose the step whose attention has more mass under the (t 200) gate gave +0.048 on stuff-class dev photos and about 0
elsewhere. This run tests that rule, fixed in advance, on the real and generated test sets, in one capture with run 94 NEGATE.

Arms (SD 2.1, run 94 settings otherwise; one capture per item):
  inc-n   no gate                          (run 94)
  inc-g   run 94 NEGATE
  S       inc-g, but for stuff words the seed's cross-attention is taken at t 600 when its mass under the gate exceeds t 200's
  SF      S with the gate averaged over the photo and its mirror image (lab: +0.003 to +0.008)
Stuff words: classes that are COCO-Stuff "stuff" categories (list fixed from the COCO-Stuff labels).

eval   (GPU) --src --shard --num-shards     -> <W>/eval/cap_<dom>_<set>/<id>.npz  (run 66 format; names <arm>|seed, <arm>|R2)
score: run 66 scorer (D166_WORK=<W>/eval D166_GUIDED=R2 D166_CRF=)
report (CPU)                                -> OUT/result.md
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
W = Path(os.environ.get("SD113_WORK", str(CACHE / "jc_sd113"))); OUT = ROOT / os.environ.get("SD113_OUT", "runs/113_sd21_stuff_step")
W94 = CACHE / "jc_sd94"; BB = "sd21"; T_ALT = 600; SEED = 113
STUFF = {"building", "cabinet", "ceiling", "cloth", "curtain", "door", "fence", "floor", "flower", "food", "grass", "ground", "light",
         "mountain", "platform", "road", "rock", "shelves", "sidewalk", "sky", "snow", "table", "track", "tree", "wall", "water",
         "window", "wood"}
ARMS = ("inc-n", "inc-g", "S", "SF")


def jload(p):
    return json.loads(Path(p).read_text())


def inc():
    a = dict(jload(W94 / BB / "choice2.json")["arm"]); a["tg"] = tuple(a["tg"])
    assert a["src"] == "up16" and a["t"] == 200 and a["fam"] == "r16", a
    return a


def compute(pipe, rec, fits, img, key, word):
    """-> {arm: (seed [4096], R2 [4096])}, info"""
    import torch
    import torch.nn.functional as F
    import jc_lab76 as L76
    import jc_realvoc as R
    c = inc(); t = c["t"]; side_of = S92.side_of; pr = f"A photograph of a {word}"

    def one(im, tt, pair):
        rec.pair = set(S93.L_UP3) if pair else set()
        L76.one_pass(BB, pipe, rec, im, pr, word, tt, S92.PX)
        order = list(rec.ca_order); low = [m for m in order if side_of(m) < 64]; sel = S4.sel_modules(c["src"], low)
        CA = {m: rec.ca[m].float().clone() for m in order}
        U = {m: F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1) for m in sel}
        H = {m: rec.q[m].shape[0] for m in sel}; PQ = [rec.pair_qk[m] for m in S93.L_UP3] if pair else None
        rec.clear()
        return order, sel, CA, U, H, PQ

    with torch.no_grad():
        order, sel, CA, U, H, PQ = one(img, t, True); side = {m: side_of(m) for m in order}
        ms = [m for m in order if side[m] in S92.res_set(c["fam"])]; sides = {m: side[m] for m in ms} | {"_64": 64}
        g = {m: S4.gate_one(fits, c, t, key, m, U[m], H[m]) for m in sel}; g = {m: v for m, v in g.items() if v is not None}
        # mirrored pass (gate averaging): queries unflipped to the photo's layout
        _, _, _, Uf, _, _ = one(np.ascontiguousarray(img[:, ::-1]), t, False)
        gf = {}
        for m in g:
            s = side[m]; u = Uf[m].reshape(s, s, -1).flip(1).reshape(s * s, -1)
            gf[m] = 0.5 * (g[m] + S4.gate_one(fits, c, t, key, m, u, H[m]))
        Gm = L76.consensus(g, list(g), sides, 64) if g else None
        Gf = L76.consensus(gf, list(gf), sides, 64) if gf else None
        CAt = None
        if key in STUFF and Gm is not None:
            _, _, CAt, _, _, _ = one(img, T_ALT, False)

        def pick(G):
            if CAt is None or G is None:
                return CA, False
            q = lambda C: sum(float((C[m] * G[m]).sum() / C[m].sum().clamp(min=1e-12)) for m in ms) / len(ms)
            return (CAt, True) if q(CAt) > q(CA) else (CA, False)

        def seed(C, G):
            v = 0
            for m in ms:
                a_ = C[m] if G is None else C[m] * G[m] ** float(c["gamma"])
                v = v + F.interpolate(a_.reshape(1, 1, side[m], side[m]), size=(64, 64), mode="bilinear", align_corners=False)[0, 0]
            return S92.mm((v / len(ms)).reshape(-1))
        CS, uS = pick(Gm); CF, uF = pick(Gf)
        S = torch.stack([seed(CA, None), seed(CA, Gm), seed(CS, Gm), seed(CF, Gf)])
        Gr = S92.graph(PQ, float(c["tau"])); Rr = S92.r2(Gr, S, float(c["alpha"])); del Gr
    torch.cuda.empty_cache()
    return {a: (S[i], Rr[i]) for i, a in enumerate(ARMS)}, {"stuff": key in STUFF, "late_S": uS, "late_SF": uF}


def eval_(a):
    import jc_realvoc as R
    pipe, rec = S93.backbone(BB); fits = S4.Fits(BB, [inc()]); Wm = R.word_map()
    dom = "real" if a.src in ("voc", "context", "coco") else "gen"; s = a.src if dom == "real" else a.src[1:]
    out = W / "eval" / f"cap_{dom}_{s}"; out.mkdir(parents=True, exist_ok=True); ref = W94 / BB / "eval" / f"cap_{dom}_{s}"; nchk = 0
    for x in S92.eval_items(a):
        o = out / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); img, key, word, cls = S92.eval_image(a.src, x, Wm)
        res, info = compute(pipe, rec, fits, img, key, word)
        arr = np.stack([res[k][0].float().cpu().numpy() for k in ARMS] + [res[k][1].float().cpu().numpy() for k in ARMS]).reshape(-1, 64, 64)
        assert np.isfinite(arr).all()
        extra = {"cls": cls, **info}
        if dom == "real":
            extra["area"] = float(x["area"])
        else:
            z = np.load(x["gen"]); extra.update(truth=z["truth"], image=z["image"], half=z["half"], wi=z["wi"])
        if nchk < 5 and (ref / f"{x['id']}.npz").exists():
            zr = np.load(ref / f"{x['id']}.npz"); rn = [str(v) for v in zr["names"]]
            if "new-g|seed" in rn:     # check on the (continuous) seed; R2 re-seeds at 0.55, so tiny GPU differences can flip pixels there
                ds = float(np.abs(arr[1] - zr["maps"][rn.index("new-g|seed")].astype(np.float32)).max())
                dm = float(np.abs(arr[len(ARMS) + 1] - zr["maps"][rn.index("new-g|R2")].astype(np.float32)).max())
                print(f"  check inc-g vs stored run 94 capture: seed {ds:.1e} (R2 {dm:.1e}, info)", flush=True); nchk += 1; assert ds < 0.05
        tmp = o.with_name(o.stem + ".tmp.npz")
        np.savez(tmp, maps=arr.astype(np.float16), names=np.array([f"{k}|seed" for k in ARMS] + [f"{k}|R2" for k in ARMS]), **extra)
        os.replace(tmp, o)
        print(f"[sd113:{a.src}] {x['id']} {cls} stuff {info['stuff']} late {info['late_S']} {time.perf_counter() - t0:.1f}s", flush=True)


def report(a):
    import jc_score44 as S44
    from jc_ladder70 import Set
    from jc_real44 import VOC20
    D30, H30 = S93.split30(); THRG = [round(float(v), 3) for v in S44.THR]; th = THRG.index(0.55)
    t15 = jload(W94 / "sd15" / "choice2.json").get("thr", 0.55); i15 = THRG.index(t15)
    sets = [("real", "voc", "PASCAL VOC"), ("real", "context", "PASCAL Context"), ("real", "coco", "COCO-Object"),
            ("gen", "voc", "VOC-Sim"), ("gen", "coco", "COCO-Cap")]

    def ld(d):
        fs = sorted(f for f in d.glob("*.npz") if ".tmp" not in f.name) if d.exists() else []
        return {f.stem: np.load(f) for f in fs} if fs else None
    D = {}; late = {}
    for dom, s, nm in sets:
        Z = ld(W / "eval" / f"scores_{dom}_{s}"); Z15 = ld(W94 / "sd15" / "eval" / f"scores_{dom}_{s}")
        if Z is None or Z15 is None:
            print(f"skip {nm}"); continue
        ids = sorted(set(Z) & set(Z15)); cls = np.array([str(Z15[i]["cls"]) for i in ids]); grp = np.array([str(Z15[i]["img"]) for i in ids])
        val = {k: np.stack([Z[i][f"{k}|R2|g"][th] for i in ids]) for k in ARMS}
        val["sd15-n"] = np.stack([Z15[i]["new-n|R2|g"][i15] for i in ids]); val["sd15-g"] = np.stack([Z15[i]["new-g|R2|g"][i15] for i in ids])
        cap = {f.stem: np.load(f) for f in (W / "eval" / f"cap_{dom}_{s}").glob("*.npz") if ".tmp" not in f.name}
        st = np.array([bool(cap[i]["stuff"]) if i in cap else False for i in ids]); lt = np.array([bool(cap[i]["late_S"]) if i in cap else False for i in ids])
        late[nm] = (int(st.sum()), int(lt.sum()), len(ids))
        subs = [(nm, np.ones(len(ids), bool))]
        if nm == "PASCAL Context":
            subs += [("Context, stuff classes", st), ("Context, other classes", ~st)]
        if nm in ("COCO-Object", "PASCAL Context"):
            pre = "COCO" if nm == "COCO-Object" else "Context"
            subs += [(f"{pre}, 20 VOC classes", np.isin(cls, VOC20)), (f"{pre}, 30 held-out classes", np.isin(cls, H30))]
        for lab, sl in subs:
            if sl.sum():
                D[lab] = (Set(cls[sl], grp[sl], a.boot, seed=SEED), {k: v[sl] for k, v in val.items()}, int(sl.sum()))
    nmr = {"sd15-n": "SD 1.5 run 94, no gate", "sd15-g": "SD 1.5 run 94 NEGATE (paper)", "inc-n": "SD 2.1, no gate",
           "inc-g": "SD 2.1 run 94 NEGATE", "S": "SD 2.1 + stuff step (S)", "SF": "SD 2.1 + stuff step + mirrored gate (SF)"}
    L = ["# Run 113: SD 2.1 stuff words read at a later step (`PLAN.md`)\n",
         f"Class-macro mIoU at 0.55 (SD 1.5 at its run 94 threshold {t15:g}), guided filter; SD 2.1 arms share one capture; photo / image bootstrap ({a.boot}).\n",
         "Stuff items / items using t 600 in S / items: " + "; ".join(f"{k} {v[0]} / {v[1]} / {v[2]}" for k, v in late.items()) + "\n",
         "| | " + " | ".join(f"{k} ({v[2]})" for k, v in D.items()) + " |", "|---|" + "---:|" * len(D)]
    for k in ("sd15-n", "sd15-g", "inc-n", "inc-g", "S", "SF"):
        L.append(f"| {nmr[k]} | " + " | ".join(f"{S.miou(V[k]):.3f}" for S, V, _ in D.values()) + " |")
    comps = [("S − run 94 (SD 2.1)", "S", "inc-g"), ("SF − S", "SF", "S"), ("SF − run 94 (SD 2.1)", "SF", "inc-g"),
             ("S − SD 1.5 NEGATE", "S", "sd15-g"), ("SF − SD 1.5 NEGATE", "SF", "sd15-g")]
    L += ["\n## Differences [95%]\n", "| | " + " | ".join(D) + " |", "|---|" + "---|" * len(D)]
    for lab, x, y in comps:
        cc = []
        for S, V, _ in D.values():
            d = S.boot(V[x]) - S.boot(V[y]); cc.append(f"{S.miou(V[x]) - S.miou(V[y]):+.3f} [{np.nanpercentile(d, 2.5):+.3f}, {np.nanpercentile(d, 97.5):+.3f}]")
        L.append(f"| {lab} | " + " | ".join(cc) + " |")
    real = [k for k in ("PASCAL VOC", "PASCAL Context", "COCO-Object") if k in D]; gen = [k for k in ("VOC-Sim", "COCO-Cap") if k in D]

    def mean_(ks, x, y):
        pt = np.mean([D[k][0].miou(D[k][1][x]) - D[k][0].miou(D[k][1][y]) for k in ks])
        bd = np.mean([D[k][0].boot(D[k][1][x]) - D[k][0].boot(D[k][1][y]) for k in ks], 0)
        return pt, np.nanpercentile(bd, 2.5), np.nanpercentile(bd, 97.5)
    tests = []
    if len(real) == 3:
        tests += [("Primary: SD 2.1 S − run 94 NEGATE (same capture), mean over the three real sets", real, "S", "inc-g", 0.0, "improvement"),
                  ("Secondary 2: SD 2.1 SF − S (same capture), mean over the three real sets", real, "SF", "S", 0.0, "improvement"),
                  ("Secondary 3: SD 2.1 S − SD 1.5 run 94 NEGATE, mean over the three real sets", real, "S", "sd15-g", -0.010, "non-inferiority"),
                  ("Secondary 3b: SD 2.1 SF − SD 1.5 run 94 NEGATE, mean over the three real sets", real, "SF", "sd15-g", -0.010, "non-inferiority")]
    if "Context, stuff classes" in D:
        tests.append(("Secondary 1: SD 2.1 S − run 94 NEGATE, Context stuff classes", ["Context, stuff classes"], "S", "inc-g", 0.0, "improvement"))
    if len(gen) == 2:
        tests.append(("Secondary 4: SD 2.1 S − run 94 NEGATE, mean over VOC-Sim and COCO-Cap", gen, "S", "inc-g", -0.010, "non-inferiority"))
    for lab, ks, x, y, bar, kind in tests:
        pt, lo, hi = mean_(ks, x, y)
        L.append(f"\n**{lab} = {pt:+.3f} [{lo:+.3f}, {hi:+.3f}] → {'PASSED' if lo > bar else 'FAILED'}** ({kind}: lower bound must be > {bar:+.3f})")
    txt = "\n".join(L) + "\n"; print(txt); OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result{a.tag}.md").write_text(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("eval", "report"):
        p = sp.add_parser(c); p.add_argument("--src", choices=["voc", "context", "coco", "gvoc", "gcoco"], default="voc")
        p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1)
        p.add_argument("--limit", type=int, default=0); p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
    a = ap.parse_args()
    {"eval": eval_, "report": report}[a.cmd](a)
