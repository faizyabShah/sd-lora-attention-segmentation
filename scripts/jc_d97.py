#!/usr/bin/env python3
"""Run 97 (runs/97_gate_diag/PLAN.md): why does the NEGATE gate fail on SD 3.5 Medium? Diagnostic, SD 1.5 vs SD 3.5.

Gate features = image queries of a block / cross-attention module (unit concat over heads: raw; or each head unit: head).
Each dev photo is passed three times, with "A photograph of a <w>":  own = its class word, other = a different VOC class
word (seeded), neutral = "thing". Same latent noise.

drift   per block: 1 - cos(same token, own vs other prompt) [and own vs neutral], divided by 1 - cos(two random tokens of
        the photo under the own prompt). Small = the prompt barely moves a token's features (relative to spatial spread).
AUC     per block: class prototype = mean unit feature of the class's object tokens in the OTHER photos of that class
        (leave one photo out); score = cosine(token, prototype); AUC object vs background tokens of the held-out photo.
          A  prototype from own-prompt passes, test own-prompt pass       (features carry the class at all)
          B  prototype from own-prompt passes, test other-prompt pass     (the gate's situation: an object seen under
                                                                           another word's prompt vs its own-prompt profile)
          C  prototype and test from neutral-prompt passes                (a fixed-prompt gate)
SD 1.5: t 100, 512 px, every cross-attention module below 64 x 64. SD 3.5: sigma 0.25, 512 px (run 96), every block.
"""
from __future__ import annotations

import argparse, json, os, random, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
W = Path(os.environ.get("D97_WORK", "/home/shafa/sg_comp/jc_d97"))
OUT = ROOT / os.environ.get("D97_OUT", "runs/97_gate_diag")
DEV = Path("/home/shafa/sg_comp/jc_sd94/dev94")
SEED, CAP, MINC = 97, 8, 4
CONDS = ("own", "other", "neutral")
NEUTRAL = "thing"
FEATS = ("raw", "head")
GATE15 = "8+up16"                                     # adopted SD 1.5 gate source (protocol 144)


def items(limit=0):
    X = json.loads((DEV / "items.json").read_text()); by = defaultdict(list)
    for x in X:
        by[x["name"]].append(x)
    rng = random.Random(SEED); out = []
    for c in sorted(by):
        if len(by[c]) >= MINC:
            v = sorted(by[c], key=lambda x: x["id"]); rng.shuffle(v); out += v[:CAP]
    if limit:                                                    # smoke: the first <limit> classes only
        keep = sorted({x["name"] for x in out})[:limit]; out = [x for x in out if x["name"] in keep]
    return sorted(out, key=lambda x: x["id"])


def words(x, Wm):
    import jc_ours44 as O44
    from jc_real44 import VOC20
    own = O44.keyword({"coco60d": "coco"}.get(x["col"], x["col"]), x["name"], Wm)[1]
    cand = [O44.keyword("voc", c, Wm)[1] for c in VOC20]; cand = [w for w in cand if w != own and w != x["name"]]
    return {"own": own, "other": random.Random(f"{SEED}-{x['id']}").choice(cand), "neutral": NEUTRAL}


class Model:
    def __init__(self, bb):
        import torch
        torch.set_grad_enabled(False); self.bb = bb
        if bb == "sd15":
            import jc_lab76 as L76
            import jc_sd92 as S92
            self.L76, self.PX = L76, S92.PX; self.pipe, self.rec, _ = L76.load("sd15")
            self.mods = [m for m in self.rec.ca_order if S92.side_of(m) < 64]; self.side = {m: S92.side_of(m) for m in self.mods}
        else:
            os.environ.setdefault("SD35_WORK", str(W / "sd35_unused"))
            import jc_sd35 as S
            self.S = S; self.pipe, self.rec = S.load(); self.mods = list(range(S.NB)); self.side = {b: 32 for b in self.mods}

    def feats(self, img, word):
        """-> {module: (unit raw [N, D], H)} on the GPU."""
        import torch.nn.functional as F
        if self.bb == "sd15":
            self.L76.one_pass("sd15", self.pipe, self.rec, img, f"A photograph of a {word}", word, 100, self.PX)
            Q = {m: self.rec.q[m] for m in self.mods}
        else:
            z0 = self.S.latent(self.pipe, img, 512); self.rec.mode = "full"; self.rec.clear()
            self.S.forward(self.pipe, z0, 0.25, [word]); Q = {b: self.rec.d[b]["q"] for b in self.mods}
        out = {m: (F.normalize(q.float().permute(1, 0, 2).reshape(q.shape[1], -1), dim=-1), q.shape[0]) for m, q in Q.items()}
        if self.bb == "sd35":
            self.rec.clear()
        return out


def seed_map(M, img, word):
    """the backbone's adopted seed (before gate / walk) on its native grid, plus the 64 x 64 upsample.
    SD 1.5: mean of min-maxed word cross-attention over the 8 / 16 / 64 modules (r8-16-64), t 100.
    SD 3.5: run 96's seed: sink-free text softmax (tn), CLIP tokens, block 9, sigma 0.25, 512 px."""
    import torch
    import torch.nn.functional as F
    mm = lambda v: (v - v.min()) / (v.max() - v.min() + 1e-8)
    up = lambda v, s: F.interpolate(v.reshape(1, 1, s, s), size=(64, 64), mode="bilinear", align_corners=False).reshape(-1)
    if M.bb == "sd15":
        import jc_sd92 as S92
        M.L76.one_pass("sd15", M.pipe, M.rec, img, f"A photograph of a {word}", word, 100, M.PX)
        ms = [m for m in M.rec.ca_order if S92.side_of(m) in (8, 16, 64)]
        v = torch.stack([up(mm(M.rec.ca[m].float()), S92.side_of(m)) for m in ms]).mean(0)
        nat = F.adaptive_avg_pool2d(v.reshape(1, 1, 64, 64), 16).reshape(-1)     # gate grid (16 x 16) for the top-1% read
        return v, nat, 16
    import jc_sd96 as S96
    z0 = S96.S.latent(M.pipe, img, 512); M.rec.mode = "full"; M.rec.clear()
    idx = S96.S.forward(M.pipe, z0, 0.25, [word])[0]; d = M.rec.d[9]
    nat = mm(S96.word_maps("tn", {"c": idx["clip"]}, d["q"], d["k"], d["kt"], d["oi"], d["ot"])["c"]); M.rec.clear()
    return up(nat, 32), nat, 32


def spec(a):
    """where does an ABSENT word's seed map land? (the gate's negative profiles are its top-1% tokens)"""
    import torch
    from PIL import Image
    import jc_realvoc as R
    X = items(a.limit); Wm = R.word_map(); M = Model(a.bb); od = W / a.bb; od.mkdir(parents=True, exist_ok=True); res = {}
    for x in X:
        t0 = time.perf_counter(); wd = words(x, Wm); img = np.asarray(Image.open(ROOT / x["path"]).convert("RGB")); r = {}
        for c in ("own", "other"):
            v, nat, s = seed_map(M, img, wd[c]); obj, bg = masks(x, 64); on, _ = masks(x, s)
            k = max(1, round(0.01 * nat.numel())); top = nat.topk(k).indices
            r[c] = (auc(v, obj, bg) if int(obj.sum()) >= 2 and int(bg.sum()) >= 2 else float("nan"), float(on[top].float().mean()))
        r["area"] = float(masks(x, 64)[0].float().mean()); res[x["id"]] = r
        print(f"[d97:spec:{a.bb}] {x['id']} {wd} {r} {time.perf_counter() - t0:.1f}s", flush=True)
    torch.save(res, od / "spec.pt")


def spec_report(a):
    import torch
    L = ["# Run 97 addendum: where an absent word's seed map lands (`PLAN.md`, addendum)\n",
         "Per photo: seed map for its own class word and for a different VOC word (absent). AUC = object vs background of the "
         "map; top-1% on object = share of the map's top 1% tokens (gate grid) that lie on the photo's object. Mean over photos.\n",
         "| Backbone | AUC own word | AUC absent word | top-1% on object, own | top-1% on object, absent | object area | photos |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for bb in ("sd15", "sd35"):
        f = W / bb / "spec.pt"
        if not f.exists():
            continue
        R = torch.load(f, weights_only=False); v = np.array([[r["own"][0], r["other"][0], r["own"][1], r["other"][1], r["area"]] for r in R.values()])
        L.append(f"| {bb} | " + " | ".join(f"{np.nanmean(v[:, i]):.3f}" for i in range(5)) + f" | {len(v)} |")
    txt = "\n".join(L) + "\n"; print(txt); OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result_spec{a.tag}.md").write_text(txt)


def featurize(u, H, f):
    import jc_sd93 as S93
    return u if f == "raw" else S93.heads_split(u, H)


def masks(x, side):
    import torch
    import torch.nn.functional as F
    m = np.load(DEV / "masks" / f"{x['id']}.npz"); t = torch.from_numpy(m["truth"].astype(np.float32))[None, None]
    ig = torch.from_numpy(m["ignore"].astype(np.float32))[None, None]
    ft, fi = F.adaptive_avg_pool2d(t, side).reshape(-1), F.adaptive_avg_pool2d(ig, side).reshape(-1)
    return ((ft >= 0.5) & (fi < 0.5)).cuda(), ((ft <= 0.02) & (fi < 0.5)).cuda()


def auc(s, obj, bg):
    import torch
    a, b = s[obj], s[bg]; n, m = len(a), len(b)
    r = torch.cat([a, b]).argsort().argsort().float() + 1
    return float((r[:n].sum() - n * (n + 1) / 2) / (n * m))


def run(a):
    import torch
    from PIL import Image
    import jc_realvoc as R
    X = items(a.limit); Wm = R.word_map(); M = Model(a.bb); od = W / a.bb; od.mkdir(parents=True, exist_ok=True)
    Wd = {x["id"]: words(x, Wm) for x in X}; img = lambda x: np.asarray(Image.open(ROOT / x["path"]).convert("RGB"))
    # pass 1: object sums per photo (own, neutral) and drift
    S1 = od / "pass1.pt"
    if not S1.exists():
        sums, drift, ok = {}, defaultdict(dict), []
        for x in X:
            t0 = time.perf_counter(); F3 = {c: M.feats(img(x), Wd[x["id"]][c]) for c in CONDS}; g = torch.Generator(device="cpu").manual_seed(SEED)
            mk = {s: masks(x, s) for s in set(M.side.values())}
            good = {s for s, (o, b) in mk.items() if int(o.sum()) >= 2 and int(b.sum()) >= 2}   # per grid (small objects vanish at 8 x 8)
            if not good:
                print(f"[d97:{a.bb}] skip {x['id']} (mask too small at every grid)", flush=True); continue
            ok.append(x["id"])
            for m in M.mods:
                if M.side[m] not in good:
                    continue
                obj, _ = mk[M.side[m]]
                for f in FEATS:
                    E = {c: featurize(*F3[c][m], f) for c in CONDS}; N = E["own"].shape[0]
                    i, j = torch.randint(0, N, (4096,), generator=g).cuda(), torch.randint(0, N, (4096,), generator=g).cuda()
                    dr = 1 - float((E["own"][i] * E["own"][j]).sum(-1).mean())
                    drift[(m, f)][x["id"]] = (1 - float((E["own"] * E["other"]).sum(-1).mean())) / dr, \
                                             (1 - float((E["own"] * E["neutral"]).sum(-1).mean())) / dr
                    for c in ("own", "neutral"):
                        sums[(x["id"], m, f, c)] = (E[c][obj].sum(0).cpu(), int(obj.sum()))
            print(f"[d97:{a.bb}:1] {x['id']} {x['name']} {Wd[x['id']]} {time.perf_counter() - t0:.1f}s", flush=True)
        torch.save({"sums": sums, "drift": dict(drift), "ok": ok}, S1)
    P1 = torch.load(S1, weights_only=False); ok = set(P1["ok"]); X = [x for x in X if x["id"] in ok]
    cls = defaultdict(list)
    for x in X:
        cls[x["name"]].append(x["id"])
    tot = {}
    nm = {x["id"]: x["name"] for x in X}
    for (i, m, f, c), (s, n) in P1["sums"].items():
        if i in ok:
            T = tot.setdefault((nm[i], m, f, c), [0, 0]); T[0] = T[0] + s; T[1] += n
    # pass 2: AUCs
    S2 = od / "pass2.pt"
    if not S2.exists():
        res = defaultdict(dict)
        for x in X:
            if len(cls[x["name"]]) < 2:
                continue
            t0 = time.perf_counter(); F3 = {c: M.feats(img(x), Wd[x["id"]][c]) for c in CONDS}; mk = {s: masks(x, s) for s in set(M.side.values())}
            for m in M.mods:
                obj, bg = mk[M.side[m]]
                for f in FEATS:
                    if (x["id"], m, f, "own") not in P1["sums"]:
                        continue
                    pr = {}
                    for c in ("own", "neutral"):
                        s, n = P1["sums"][(x["id"], m, f, c)]; T = tot[(x["name"], m, f, c)]
                        pr[c] = torch.nn.functional.normalize((T[0] - s).cuda().float(), dim=0)
                    E = {c: featurize(*F3[c][m], f) for c in CONDS}
                    res[(m, f)][x["id"]] = (auc(E["own"] @ pr["own"], obj, bg), auc(E["other"] @ pr["own"], obj, bg),
                                            auc(E["neutral"] @ pr["neutral"], obj, bg))
            print(f"[d97:{a.bb}:2] {x['id']} {time.perf_counter() - t0:.1f}s", flush=True)
        torch.save({"auc": dict(res), "side": M.side}, S2)
    print(f"[d97:{a.bb}] done", flush=True)


def report(a):
    import torch
    L = ["# Run 97: gate-feature diagnostic, SD 1.5 vs SD 3.5 Medium (`PLAN.md`)\n",
         "Mean over photos. drift = 1 − cos(same token, own vs other prompt) ÷ 1 − cos(random token pair); "
         "AUC object vs background of cosine to the class prototype (leave one photo out). "
         "A: own-prompt prototype, own-prompt test; B: own-prompt prototype, other-prompt test (the gate's situation); "
         "C: neutral prompt for both.\n"]
    R = {}
    for bb in ("sd15", "sd35"):
        f1, f2 = W / bb / "pass1.pt", W / bb / "pass2.pt"
        if not (f1.exists() and f2.exists()):
            continue
        P1, P2 = torch.load(f1, weights_only=False), torch.load(f2, weights_only=False); R[bb] = (P1, P2)
        L += [f"\n## {bb}\n", "| Block / module | feat | drift other | drift neutral | AUC A | AUC B | AUC C | A − B | photos |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for (m, f), d in sorted(P2["auc"].items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
            v = np.array(list(d.values())); dr = np.array([P1["drift"][(m, f)][i] for i in d])
            L.append(f"| {m} | {f} | {dr[:, 0].mean():.3f} | {dr[:, 1].mean():.3f} | {v[:, 0].mean():.3f} | {v[:, 1].mean():.3f} | "
                     f"{v[:, 2].mean():.3f} | {(v[:, 0] - v[:, 1]).mean():+.3f} | {len(v)} |")
    if len(R) == 2:
        L.append("\n## Pre-registered comparison (PLAN.md)\n")
        P1, P2 = R["sd15"]; side = P2["side"]
        g15 = [m for m in side if side[m] == 8 or (m.startswith("up_blocks.1") and side[m] == 16)]
        rows = []
        for bb, mods in (("SD 1.5 gate modules (8 + up16)", g15),):
            for f in FEATS:
                rows.append((bb, f, mods, R["sd15"]))
        P1b, P2b = R["sd35"]
        for f in FEATS:
            best = max(range(24), key=lambda b: np.mean([v[0] for v in P2b["auc"][(b, f)].values()]))
            rows.append((f"SD 3.5 best block by A (block {best})", f, [best], R["sd35"]))
            rows.append(("SD 3.5 run 96 gate blocks (1, 4, 7, 10, 13, 16)", f, [1, 4, 7, 10, 13, 16], R["sd35"]))
        common = set.intersection(*[set(Q2["auc"][(m, f)]) for _, f, mods, (_, Q2) in rows for m in mods])
        L += [f"Photos valid for every row of both models: {len(common)} (SD 1.5's 8 x 8 grid drops small objects).\n",
              "| Features | feat | drift other | AUC A | AUC B | AUC C | A − B |", "|---|---|---:|---:|---:|---:|---:|"]
        for lab, f, mods, (Q1, Q2) in rows:
            ids = sorted(common)
            v = np.array([[np.mean([Q2["auc"][(m, f)][i][k] for m in mods]) for k in range(3)] for i in ids])
            dr = np.mean([[Q1["drift"][(m, f)][i][0] for m in mods] for i in ids])
            L.append(f"| {lab} | {f} | {dr:.3f} | {v[:, 0].mean():.3f} | {v[:, 1].mean():.3f} | {v[:, 2].mean():.3f} | {(v[:, 0] - v[:, 1]).mean():+.3f} |")
    txt = "\n".join(L) + "\n"; print(txt); OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result{a.tag}.md").write_text(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("run"); p.add_argument("--bb", choices=["sd15", "sd35"], required=True); p.add_argument("--limit", type=int, default=0)
    p = sp.add_parser("report"); p.add_argument("--tag", default="")
    p = sp.add_parser("spec"); p.add_argument("--bb", choices=["sd15", "sd35"], required=True); p.add_argument("--limit", type=int, default=0)
    p = sp.add_parser("spec_report"); p.add_argument("--tag", default="")
    a = ap.parse_args(); {"run": run, "report": report, "spec": spec, "spec_report": spec_report}[a.cmd](a)
