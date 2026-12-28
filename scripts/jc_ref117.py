#!/usr/bin/env python3
"""Run 117 (runs/117_caption_fix/PLAN.md; env trdp): reference photos chosen with corrected caption rules.

Fix: a word's reference (positive) photos must have the word in at least 2 of their 5 captions (was 1), and compound
names no longer count for the shorter word ("hot dog" is not "dog", "toaster oven" is not "toaster", "toilet bowl" is not
"bowl", "train car" is not "car", "dirt bike" is not "bicycle", "ski slope" is not "skis", "traffic light" is not "light",
...). Absence (negative photos) stays "no caption mentions the word", with the corrected rules. Everything else is the
adopted recipe (run 94 SD 1.5: 20 positives, 480 negatives, top 5% / 1% queries, F filter, head features, K 4).

jobs  (CPU)                    new reference photos in run 90's job format                     -> <W>/jobs.json
prof  (GPU) --bb --t           run 92's profile pass over the new jobs                         -> <W>/<bb>/t<t>/prof/
pmean (GPU) --bb --t           run 93's mean-query pass over the new jobs                      -> <W>/<bb>/t<t>/pmean/
fit   (GPU) --bb --t --mods    run 93's fit, head features, p5q1F only                         -> <W>/<bb>/t<t>/fit/s2_m*.pt
The fits are read by jc_sd93.Fits / jc_sd94.Fits when SD93_WORK=<W> (jc_sd93.W92 must also point to <W>).
"""
from __future__ import annotations

import argparse, json, os, random, re, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
CACHE = Path("/home/shafa/sg_comp")
W = Path(os.environ.get("REF117_WORK", str(CACHE / "jc_ref117")))
KMIN = int(os.environ.get("REF117_KMIN", 2))          # captions that must mention a word for a positive photo
N_POS, N_NEG = 20, 480
DEVSETS = [str(CACHE / p) for p in ("jc_sd94/dev94/items.json", "lab116c/items.json", "jc_sd93/dev93/items.json",
                                     "jc_sd92/dev92/items.json", "jc_lab76/dev76/items.json")]

# compound names that must not count for the shorter word (negative look-behind / look-ahead per alternative)
FIX = {
    "dog": [r"(?<!hot )dog", "puppy", "pup"],
    "bicycle": ["bicycle", r"(?<!dirt )(?<!motor )bike", "cyclist"],
    "car": [r"(?<!train )(?<!rail )(?<!cable )(?<!trolley )(?<!subway )(?<!passenger )(?<!street )car", "taxi", "suv", "sedan"],
    "potted plant": [r"(?<!power )plant", "houseplant"],
    "tv": ["tv", "television", "monitor", r"(?<!phone )(?<!computer )(?<!laptop )(?<!cell )screen"],
    "toaster": [r"toaster(?! oven)"],
    "bowl": [r"(?<!toilet )bowl"],
    "apple": [r"apple(?! (computer|laptop|logo|monitor|keyboard|mouse|ipad|iphone|macbook|store|tv|desktop))"],
    "skis": [r"ski(?! (slope|lift|resort|lodge|area|run|hill|trail|pole|jacket|suit|mask|boot))"],
    "light": [r"(?<!traffic )(?<!stop )(?<!street )light", "lamp"],
}


def rules():
    import jc_ov42 as O, jc_ours44 as O44
    alts = {c: list(O.ALTS[c]) for c in O.CLS80}
    alts.update({w: list(O44.SYN44[w]) for w in O44.NEW})
    for w, v in FIX.items():
        assert w in alts, w
        alts[w] = v
    return {w: re.compile(r"\b(" + "|".join(v) + r")(s|es)?\b") for w, v in alts.items()}


def jobs(a):
    import jc_ov42 as O, jc_ours44 as O44
    P = rules(); CLS80, NEW = O.CLS80, O44.NEW
    assert not P["dog"].search("a man eating a hot dog") and P["dog"].search("a dog eating a hot dog")
    assert not P["bear"].search("a teddy bear on a bed") and not P["toaster"].search("a toaster oven")
    assert not P["bowl"].search("a white toilet bowl") and P["bowl"].search("a bowl of soup")
    fit40 = {int(r["img"]) for r in json.loads((O.C40.WORK / "items_train.json").read_text())}
    for f in DEVSETS:                                              # development / screening photos never become references
        fit40 |= {int(x["img"].split(":", 1)[1]) for x in json.loads(Path(f).read_text()) if x["img"].startswith("coco:")}
    caps = defaultdict(list)
    for x in json.loads((O.COCO / "annotations/captions_train2017.json").read_text())["annotations"]:
        caps[x["image_id"]].append(x["caption"].lower())
    words = list(CLS80) + list(NEW)
    cnt = {i: {w: sum(P[w].search(s) is not None for s in cs) for w in words} for i, cs in caps.items() if i not in fit40}
    # 80 COCO words (run 42 procedure: smaller pools first, a photo is a positive of one word only)
    rng = random.Random(42); used = set(); pos = {}; rank = {}
    pools = {c: sorted(i for i, m in cnt.items() if m[c] >= KMIN) for c in CLS80}
    for c in sorted(CLS80, key=lambda c: (len(pools[c]), c)):
        pool = [i for i in pools[c] if i not in used]; rng.shuffle(pool); rank[c] = pool[:N_POS]; pos[c] = sorted(rank[c]); used.update(pos[c])
    own = {i: c for c in CLS80 for i in pos[c]}; pool80 = sorted(own)
    neg42 = defaultdict(list)
    for k, c in enumerate(CLS80):
        cand = [i for i in pool80 if cnt[i][c] == 0]
        for i in random.Random(42 + k).sample(cand, min(N_NEG, len(cand))):
            neg42[i].append(c)
    # Context words (run 44 procedure)
    rng = random.Random(44); pos44 = {}
    for w in sorted(NEW, key=lambda w: (sum(m[w] >= KMIN for m in cnt.values()), w)):
        pool = sorted(i for i, m in cnt.items() if m[w] >= KMIN and i not in used)
        rng.shuffle(pool); pos44[w] = sorted(pool[:N_POS]); used.update(pos44[w])
    own.update({i: w for w in NEW for i in pos44[w]}); negpool = sorted(own)
    neg44 = defaultdict(list)
    for k, w in enumerate(NEW):
        cand = [i for i in negpool if cnt[i][w] == 0]
        for i in random.Random(4400 + k).sample(cand, min(N_NEG, len(cand))):
            neg44[i].append(w)
    # 100 ranked photos per COCO word for the reference-photo table: ranks 0-19 = the 20 references (shuffle order), ranks
    # 20-99 = further >= KMIN photos not used anywhere above (exclusive, smaller pools first, seed 4200)
    rng = random.Random(4200); used100 = set(used)
    for c in sorted(CLS80, key=lambda c: (len(pools[c]), c)):
        pool = [i for i in pools[c] if i not in used100]; rng.shuffle(pool); rank[c] = rank[c] + pool[:100 - N_POS]; used100.update(rank[c])
    prof = [{"id": f"p{i:012d}_{CLS80.index(c) + 1:02d}", "img": i, "path": f"train2017/{i:012d}.jpg", "cls": c, "rank": r_}
            for c in CLS80 for r_, i in enumerate(rank[c])]
    id42 = {(p["img"], p["cls"]): p["id"] for p in prof if p["rank"] < N_POS}
    X = []
    for i in sorted(own):
        w = own[i]
        X.append({"img": i, "path": f"train2017/{i:012d}.jpg", "own": w, "id42": id42.get((i, w)), "pos42": w if w in CLS80 else None,
                  "neg42": sorted(neg42.get(i, [])), "id44": None, "pos44": w if w in NEW else None, "neg44": sorted(neg44.get(i, []))})
    assert not ({x["img"] for x in X} & fit40)
    W.mkdir(parents=True, exist_ok=True)
    if (W / "jobs.json").exists():                                 # the profile pass already ran on these jobs: must be identical
        P0 = json.loads((W / "jobs.json").read_text()); strip = lambda L: [{k: v for k, v in x.items() if k != "id42"} for x in L]
        assert strip(P0) == strip(X), "jobs changed"
    (W / "jobs.json").write_text(json.dumps(X))
    (W / "items_prof.json").write_text(json.dumps({"items": prof, "npos": {c: sum(p["cls"] == c for p in prof) for c in CLS80}}))
    print(f"ranked photos {len(prof)}; per word min {min(sum(p['cls'] == c for p in prof) for c in CLS80)}", flush=True)
    old = json.loads((CACHE / "jc_neg90" / "jobs.json").read_text())
    print(f"jobs {len(X)} (old {len(old)}); positives per word min {min(len(v) for v in list(pos.values()) + list(pos44.values()))}; "
          f"negative pairs 80 {sum(len(v) for v in neg42.values())} / ctx {sum(len(v) for v in neg44.values())}; "
          f"photos shared with old jobs {len({x['img'] for x in X} & {int(x['img']) for x in old})}", flush=True)
    # purity of the 80 COCO words' positives (labels used only to report)
    ins = json.loads((O.COCO / "annotations/instances_train2017.json").read_text())
    cat = {c["id"]: O.C2V.get(c["name"], c["name"]) for c in ins["categories"]}; lab = defaultdict(set)
    for an in ins["annotations"]:
        lab[an["image_id"]].add(cat[an["category_id"]])
    pur = {c: sum(c in lab[i] for i in pos[c]) / len(pos[c]) for c in CLS80}
    opos = defaultdict(list)
    for x in old:
        if x["pos42"]:
            opos[x["pos42"]].append(int(x["img"]))
    opur = {c: sum(c in lab[i] for i in opos[c]) / max(len(opos[c]), 1) for c in CLS80}
    worst = sorted(CLS80, key=lambda c: pur[c])[:12]
    print(f"positive purity (labels, report only): new {sum(pur.values()) / 80:.3f} vs old {sum(opur.values()) / 80:.3f}; "
          f"worst new: " + ", ".join(f"{c} {pur[c]:.2f} (old {opur[c]:.2f})" for c in worst), flush=True)
    nc = sum(c in lab[i] for i, cs in neg42.items() for c in cs) / max(sum(len(v) for v in neg42.values()), 1)
    print(f"negatives that contain the word (labels, report only): {100 * nc:.2f}%", flush=True)


def _patch():
    import jc_sd92 as S92, jc_sd93 as S93
    S92.W90 = W; S92.W = W; S93.W = W; S93.W92 = W
    return S92, S93


def prof(a):
    S92, _ = _patch(); S92.prof(a)


def pmean(a):
    _, S93 = _patch(); S93.pmean(a)


def fit(a):
    import json as _j
    S92, S93 = _patch()
    cdir = W / a.bb; cdir.mkdir(parents=True, exist_ok=True)
    if not (cdir / "choice1.json").exists():                       # fit step = the adopted t (run 93 choice1)
        (cdir / "choice1.json").write_text((CACHE / "jc_sd93" / a.bb / "choice1.json").read_text())
    assert _j.loads((cdir / "choice1.json").read_text())["arm"]["t"] == a.t
    S93.fit_list = lambda bb, stage: [("head", "p5q1F")]
    a.stage = 2; S93.fit(a)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("jobs")
    for c in ("prof", "pmean", "fit"):
        p = sp.add_parser(c); p.add_argument("--bb", default="sd15"); p.add_argument("--t", type=int, default=100)
        p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1)
        p.add_argument("--limit", type=int, default=0); p.add_argument("--smoke", action="store_true"); p.add_argument("--mods", default="")
    a = ap.parse_args(); {"jobs": jobs, "prof": prof, "pmean": pmean, "fit": fit}[a.cmd](a)
