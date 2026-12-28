"""Lab 113: quick screens for a cleaner SD 2.1 gate (exploratory; owner asked 2026-12-27 after run 112).

Small, fast loop on LAB items (70 dev94 photos; voc/context/coco). Nothing here is selected or promoted: a direction that
shows promise is written up and pre-registered as a run with fresh confirmation items.

items             -> <W>/items.json
cap   (GPU) --bb   one pass per item at the backbone's run 94 step; stores CA (all modules), unit queries of the gate
                   modules, 64 x 64 graph pairs, 16 x 16 self-attention pairs, mask            -> <W>/<bb>/cap/<id>.npz
bank  (CPU) --bb   per-word profile token banks from run 110's stored profile tokens (SD 2.1, up_blocks.1 queries, t 200)
                   -> <W>/<bb>/bank/<word>.pt  (pos tokens with their in-photo attention rank, neg tokens)
run   (GPU) --bb --variants a,b,...   gate variants -> consensus -> seed -> R2 walk -> guided filter at 0.55
                   -> <W>/<bb>/res/<variant>.npz (per item tp/fp/fn, gate AUC) and a table vs `inc`
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jc_sd92 as S92                                                     # noqa: E402
import jc_sd93 as S93                                                     # noqa: E402
import jc_sd94 as S4                                                      # noqa: E402

ROOT = S92.ROOT; CACHE = Path("/home/shafa/sg_comp"); W = Path(os.environ.get("LAB113", str(CACHE / "lab113")))
W94 = CACHE / "jc_sd94"; DEVD = W94 / "dev94"; P110 = CACHE / "jc_sd110" / "prof"
NPC = json.loads(os.environ.get("LAB113_NPC", '{"voc": 25, "context": 25, "coco": 10, "coco60d": 10}'))
TPL = ["A photograph of a {w}", "A photograph of {w}", "a photo of the {w}", "{w}", "a photo of a {w}."]; SEED = 113; GAIN = 4.0
FITC, BANKC, RBANK, QLOG = {}, {}, {}, []
# words whose class is a COCO-Stuff "stuff" category (fixed from the COCO-Stuff label list, not from any score)
STUFF = {"building", "cabinet", "ceiling", "cloth", "curtain", "door", "fence", "floor", "flower", "food", "grass", "ground", "light",
         "mountain", "platform", "road", "rock", "shelves", "sidewalk", "sky", "snow", "table", "track", "tree", "wall", "water",
         "window", "wood"}
UP1 = [f"up_blocks.1.attentions.{i}.transformer_blocks.0" for i in range(3)]
CA1 = [f"{p}.attn2" for p in UP1]; SA1 = [f"{p}.attn1" for p in UP1]


def jload(p):
    return json.loads(Path(p).read_text())


def inc(bb):
    a = dict(jload(W94 / bb / "choice2.json")["arm"]); a["tg"] = tuple(a["tg"]); return a


# ---------------------------------------------------------------- items / capture
def items(a):
    X = jload(DEVD / "items.json"); rng = np.random.default_rng(int(os.environ.get("LAB113_SEED", SEED))); out = []
    ex = os.environ.get("LAB113_EXCL")
    if ex:                                                            # check set: no photo of the first lab set
        bad = {x["img"] for x in jload(ex)}; X = [x for x in X if x["img"] not in bad]
    for c, n in NPC.items():
        P = [x for x in X if x["col"] == c]; seen = set()
        for i in rng.permutation(len(P)):
            x = P[i]
            if x["img"] in seen:
                continue
            seen.add(x["img"]); out.append(x)
            if sum(1 for y in out if y["col"] == c) == n:
                break
    W.mkdir(parents=True, exist_ok=True); (W / "items.json").write_text(json.dumps(out, indent=1)); print(len(out), "items")


def cap(a):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    import jc_lab76 as L76, jc_ours44 as O44
    import jc_realvoc as R
    c = inc(a.bb); pipe, rec = S93.backbone(a.bb); Wm = R.word_map()
    od = W / a.bb / (f"cap_{a.tag}" if a.tag else "cap"); od.mkdir(parents=True, exist_ok=True)
    flip = a.tag.startswith("f"); R.NOISE_SEED = int(a.tag[1:]) if a.tag[:1] in ("n", "f") else R.NOISE_SEED
    tstep = int(a.tag[1:]) if a.tag[:1] == "t" else c["t"]
    for x in jload(W / "items.json"):
        o = od / f"{x['id']}.npz"
        if o.exists():
            continue
        key, word = O44.keyword({"coco60d": "coco"}.get(x["col"], x["col"]), x["name"], Wm)
        word = json.loads(os.environ.get("LAB113_WORDMAP", "{}")).get(key, word)     # probe: another prompt word for this key
        img = np.asarray(Image.open(ROOT / x["path"]).convert("RGB")); mk = np.load(W / "masks" / f"{x['id']}.npz") if (W / "masks" / f"{x['id']}.npz").exists() else np.load(DEVD / "masks" / f"{x['id']}.npz")
        if a.tag == "tok":                                            # same pass as the main capture; CA over all 77 tokens
            with torch.no_grad():
                rec.pair = set(); pr = f"A photograph of a {word}"
                L76.one_pass(a.bb, pipe, rec, img, pr, word, c["t"], S92.PX)
                ids = pipe.tokenizer(pr, padding="max_length", max_length=77, truncation=True)["input_ids"]
                eos = ids.index(pipe.tokenizer.eos_token_id)
                pe, _ = pipe.encode_prompt(prompt=pr, device=R.DEV, num_images_per_prompt=1, do_classifier_free_guidance=False)
                d = {"tgt": np.array(list(rec.target)), "eos": eos}
                for m in rec.ca_order:
                    at = pipe.unet.get_submodule(m); q = rec.q[m]; H = q.shape[0]
                    k = at.to_k(pe.to(at.to_k.weight.dtype))[0].float().view(77, H, -1).transpose(0, 1)
                    pr_ = (q.float() @ k.transpose(-1, -2) * rec.scale[m]).softmax(-1).mean(0)
                    assert float((pr_[:, list(rec.target)].mean(-1) - rec.ca[m].float()).abs().max()) < 1e-3
                    d[f"full|{m}"] = pr_.cpu().numpy().astype(np.float16)
                rec.clear()
            o = W / a.bb / "cap_tok" / f"{x['id']}.npz"; np.savez(o, **d); print(f"[lab113:cap:tok] {x['id']} {word} eos {eos}", flush=True); continue
        if a.tag:                                                     # extra pass (noise seed k, optionally mirrored): CA + queries only
            with torch.no_grad():
                rec.pair = set()
                L76.one_pass(a.bb, pipe, rec, np.ascontiguousarray(img[:, ::-1]) if flip else img, f"A photograph of a {word}", word, tstep, S92.PX)
                d = {}
                for m in rec.ca_order:
                    sd = S92.side_of(m); ca = rec.ca[m].float().reshape(sd, sd)
                    d[f"ca|{m}"] = (ca.flip(1) if flip else ca).reshape(-1).cpu().numpy().astype(np.float32)
                    if sd < 64:
                        q = rec.q[m]; u = F.normalize(q.permute(1, 0, 2).reshape(q.shape[1], -1), dim=-1).reshape(sd, sd, -1)
                        d[f"u|{m}"] = (u.flip(1) if flip else u).reshape(sd * sd, -1).cpu().numpy().astype(np.float16)
                rec.clear()
            np.savez(o, **d); print(f"[lab113:cap:{a.bb}:{a.tag}] {x['id']} {word}", flush=True); continue
        with torch.no_grad():
            rec.pair = set(S93.L_UP3) | (set(SA1) if a.bb == "sd21" else set())
            L76.one_pass(a.bb, pipe, rec, img, TPL[a.tpl].format(w=word), word, c["t"], S92.PX)
            d = {"key": key, "word": word, "truth": mk["truth"], "ignore": mk["ignore"], "order": np.array(rec.ca_order)}
            for m in rec.ca_order:
                d[f"ca|{m}"] = rec.ca[m].float().cpu().numpy().astype(np.float32)
                if S92.side_of(m) < 64:
                    q = rec.q[m]; d[f"u|{m}"] = F.normalize(q.permute(1, 0, 2).reshape(q.shape[1], -1), dim=-1).cpu().numpy().astype(np.float16)
                    d[f"H|{m}"] = q.shape[0]
            for m in rec.pair:
                d[f"pq|{m}"] = rec.pair_qk[m][0].cpu().numpy(); d[f"pk|{m}"] = rec.pair_qk[m][1].cpu().numpy()
            rec.clear()
        np.savez(o, **d); print(f"[lab113:cap:{a.bb}] {x['id']} {word}", flush=True)


def bank(a):
    """word -> {'pos': [n, D] (unit concat queries), 'rank': [n] rank of the token's attention in its photo (0 = top),
    'pimg': [n] photo index, 'neg': [m, D], 'nimg': [m]} per gate module (Q0..Q2 = up_blocks.1 attn2), t 200."""
    import torch
    assert a.bb == "sd21"
    words = sorted({str(np.load(W / a.bb / "cap" / f"{x['id']}.npz")["key"]) for x in jload(W / "items.json")})
    B = {w: {i: defaultdict(list) for i in range(3)} for w in words}
    fs = sorted(P110.glob("*.npz"))
    for j, f in enumerate(fs):
        z = np.load(f)
        for k in z.files:
            kind, v, P, t = k.split(".")
            if t != "200" or not P.startswith("Q") or v not in B:
                continue
            i = int(P[1:]); x = z[k]; b = B[v][i]
            if kind == "p":
                b["pos"].append(x); b["rank"].append(np.arange(len(x))); b["pimg"].append(np.full(len(x), j))
            else:
                b["neg"].append(x); b["nimg"].append(np.full(len(x), j))
        if j % 500 == 0:
            print(f"bank {j}/{len(fs)}", flush=True)
    od = W / a.bb / "bank"; od.mkdir(parents=True, exist_ok=True)
    for w in words:
        out = {}
        for i in range(3):
            b = B[w][i]
            if not b["pos"]:
                continue
            out[CA1[i]] = {k: torch.from_numpy(np.concatenate(v)) for k, v in b.items() if v}
        torch.save(out, od / f"{w}.pt")
        print(w, {m[:24]: (tuple(v["pos"].shape), tuple(v["neg"].shape) if "neg" in v else None) for m, v in out.items()}, flush=True)


# ---------------------------------------------------------------- reference-photo re-profiling (positive selection)
def rprof(a):
    """For the lab words, re-run each positive reference photo (run 90's jobs; prompt = the word) and keep everything needed to
    re-select positives offline: unit queries of the gate modules (all tokens), their CA, the method's R2 map pooled to 16 and,
    for COCO-stuff words, the mask fraction at 16 (diagnostic only).  -> <W>/<bb>/rbank/<word>.pt"""
    import torch
    import torch.nn.functional as F
    from PIL import Image
    import jc_lab76 as L76, jc_ov42 as O, jc_ours44 as O44
    import jc_realvoc as R
    c = inc(a.bb); pipe, rec = S93.backbone(a.bb); Wm = R.word_map(); fits = S4.Fits(a.bb, [c])
    words = set()
    for d in a.sets.split(","):
        words |= {f.stem for f in (CACHE / d / a.bb / "bank").glob("*.pt")}
    lab = {}
    for ln in (ROOT / "datasets/cocostuff/labels.txt").read_text().splitlines():
        i, n = ln.split(":", 1); lab[n.strip()] = int(i) - 1
    syn = {"motorbike": "motorcycle", "aeroplane": "airplane", "sofa": "couch", "tv": "tv", "dining table": "dining table"}
    J = jload(CACHE / "jc_neg90" / "jobs.json"); od = CACHE / "lab113" / a.bb / "rbank"; od.mkdir(parents=True, exist_ok=True)
    for w in sorted(words):
        o = od / f"{w}.pt"
        if o.exists():
            continue
        ph = [x for x in J if w in (x["pos42"], x["pos44"])]; pw = w if w in O44.SYN44 else O.pword(w, Wm); out = defaultdict(list)
        lid = lab.get(syn.get(w, w))
        for x in ph:
            img = np.asarray(Image.open(O.COCO / x["path"]).convert("RGB"))
            with torch.no_grad():
                rec.pair = set(S93.L_UP3)
                L76.one_pass(a.bb, pipe, rec, img, f"A photograph of a {pw}", pw, c["t"], S92.PX)
                order = list(rec.ca_order); side = {m: S92.side_of(m) for m in order}; low = [m for m in order if side[m] < 64]
                sel = S4.sel_modules(c["src"], low); ms = [m for m in order if side[m] in S92.res_set(c["fam"])]
                U = {m: F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1) for m in sel}
                g = {m: S4.gate_one(fits, c, c["t"], w, m, U[m], rec.q[m].shape[0]) for m in sel}; g = {m: v for m, v in g.items() if v is not None}
                Gm = L76.consensus(g, list(g), {m: side[m] for m in ms} | {"_64": 64}, 64) if g else None
                sd = 0
                for m in ms:
                    vv = rec.ca[m].float() if Gm is None else rec.ca[m].float() * Gm[m]
                    sd = sd + F.interpolate(vv.reshape(1, 1, side[m], side[m]), size=(64, 64), mode="bilinear", align_corners=False)[0, 0]
                S = S92.mm((sd / len(ms)).reshape(-1))[None]; Gr = S92.graph([rec.pair_qk[m] for m in S93.L_UP3], float(c["tau"]))
                R2 = S92.r2(Gr, S, float(c["alpha"]))[0].reshape(1, 1, 64, 64); del Gr
                out["r2"].append(F.adaptive_avg_pool2d(R2, 16).reshape(-1).cpu())
                out["gate"].append((Gm["_64"].reshape(1, 1, 64, 64) if Gm is not None else torch.ones(1, 1, 64, 64, device=R2.device)))
                out["gate"][-1] = F.adaptive_avg_pool2d(out["gate"][-1], 16).reshape(-1).cpu()
                for i, m in enumerate(sel):
                    out[f"u{i}"].append(U[m].half().cpu()); out[f"ca{i}"].append(rec.ca[m].float().cpu())
                if lid is not None:
                    pth = ROOT / "datasets/cocostuff/stuffthingmaps_trainval2017" / x["path"].replace(".jpg", ".png")
                    lm = np.array(Image.open(pth)); t = torch.from_numpy((lm == lid).astype(np.float32))
                    out["gt"].append(F.adaptive_avg_pool2d(t[None, None], 16).reshape(-1))
                rec.clear()
        torch.save({k: torch.stack(v) for k, v in out.items()} | {"mods": sel}, o)
        print(f"[lab113:rprof] {w}: {len(ph)} photos, gt {'yes' if lid is not None else 'no'}", flush=True)


# ---------------------------------------------------------------- gate variants
def mk4_fit(P, N, Kn=4, ffilt=True):
    import torch.nn.functional as F
    import jc_mneg as M
    mo = P.mean(0); X = F.normalize(N, dim=1); mon = F.normalize(mo, dim=0)
    if ffilt:
        tau = float((F.normalize(P, dim=1) @ mon).median()); kk = (X @ mon) < tau; X = X[kk] if int(kk.sum()) else X
    return mo, M.cluster(X, Kn)[0]


def gate_variant(v, h, Bm, H, ctx):
    """v: variant name; h: head-split features of this photo [N, D]; Bm: bank of the word at this module (raw unit queries).
    -> gate [N] in [0, 1] or None."""
    import torch
    import torch.nn.functional as F
    if Bm is None or "neg" not in Bm:
        return None
    dev = h.device; f = lambda X: S93.heads_split(X.to(dev).float(), H)
    cache = ctx["bank"]
    if "P" not in cache:
        cache["P"] = f(Bm["pos"]); cache["N"] = f(Bm["neg"]); cache["rank"] = Bm["rank"].to(dev)
    P, N, rk = cache["P"], cache["N"], cache["rank"]
    cf = lambda fn: ctx["fit"] if "fit" in ctx else ctx.setdefault("fit", fn())
    p = v.split("-"); name = p[0]; arg = lambda i, d: float(p[i]) if len(p) > i else d
    if name == "inc":                                                 # MK4 refit from the bank (= run 110's Q16 refit)
        mo, C = cf(lambda: mk4_fit(P, N)); return S93.g_multi(h, mo, C, GAIN)
    if name == "gain":                                                # inc with another sigmoid gain
        mo, C = cf(lambda: mk4_fit(P, N)); return S93.g_multi(h, mo, C, arg(1, 4))
    if name == "top":                                                 # positives: only the top-r of each photo's top-5 % tokens
        r = arg(1, 0.4); n_ph = None
        keep = rk < max(1, round(r * 13))                             # 13 = 5 % of 256 tokens
        mo, C = cf(lambda: mk4_fit(P[keep], N)); return S93.g_multi(h, mo, C, GAIN)
    if name == "pf":                                                  # P-filter: drop positives closest to the negatives
        q = arg(1, 0.5); mn = F.normalize(N.mean(0), dim=0); s = F.normalize(P, dim=1) @ mn
        keep = s <= torch.quantile(s, q); mo, C = cf(lambda: mk4_fit(P[keep], N)); return S93.g_multi(h, mo, C, GAIN)
    if name == "mp":                                                  # multi-prototype positive: K clusters, nearest positive
        import jc_mneg as M
        K = int(arg(1, 4)); Cp, C = cf(lambda: (M.cluster(F.normalize(P, dim=1), K)[0], mk4_fit(P, N)[1]))
        sims = h @ F.normalize(Cp, dim=1).T; gs = torch.stack([S93.g_multi(h, Cp[k], C, GAIN) for k in range(Cp.shape[0])], 1)
        return gs.gather(1, sims.argmax(1, keepdim=True))[:, 0] if name == "mp" else None
    if name == "mpx":                                                 # multi-prototype positive: max gate over prototypes
        import jc_mneg as M
        K = int(arg(1, 4)); Cp, C = cf(lambda: (M.cluster(F.normalize(P, dim=1), K)[0], mk4_fit(P, N)[1]))
        return torch.stack([S93.g_multi(h, Cp[k], C, GAIN) for k in range(Cp.shape[0])], 1).max(1).values
    if name == "knn":                                                 # kNN vote among balanced pos / neg bank tokens
        k = int(arg(1, 20)); g = torch.Generator(device="cpu").manual_seed(0); n = min(P.shape[0], N.shape[0])
        Pi = P[torch.randperm(P.shape[0], generator=g)[:n].to(dev)]; Ni = N[torch.randperm(N.shape[0], generator=g)[:n].to(dev)]
        Z = F.normalize(torch.cat([Pi, Ni]), dim=1); y = torch.cat([torch.ones(n, device=dev), torch.zeros(n, device=dev)])
        idx = (F.normalize(h, dim=1) @ Z.T).topk(k, dim=1).indices; return y[idx].mean(1)
    if name in ("knnd", "knnc"):                                      # kNN similarity difference (top-k mean), sigmoid
        # knnd-k-gain-norm: norm p = this photo's std of d (round 1), b = bank std (pos and neg tokens, leave-one-out-free), n = none
        # knnc: as knnd but centred at the photo's median d
        k = int(arg(1, 20)); gn = arg(2, GAIN); nm = p[3] if len(p) > 3 else "p"; hn = F.normalize(h, dim=1)
        Pn, Nn = F.normalize(P, dim=1), F.normalize(N, dim=1)
        dd = lambda Y: (Y @ Pn.T).topk(min(k, P.shape[0]), dim=1).values.mean(1) - (Y @ Nn.T).topk(min(k, N.shape[0]), dim=1).values.mean(1)
        d = dd(hn)
        if name == "knnc":
            d = d - d.median()
        if nm == "p":
            sc = d.std()
        elif nm == "b":
            sc = cf(lambda: float(dd(torch.cat([Pn[::4], Nn[::8]])).std()))
        else:
            sc = 0.05
        return torch.sigmoid(gn * d / max(float(sc), 1e-6))
    if name == "mix":                                                 # mean of the MK4 gate and the kNN-difference gate
        k = int(arg(1, 50)); ca = ctx.setdefault("a", {"bank": ctx["bank"]}); cb = ctx.setdefault("b", {"bank": ctx["bank"]})
        return 0.5 * (gate_variant("inc", h, Bm, H, ca) + gate_variant(f"knnd-{k}", h, Bm, H, cb))
    if name == "knnn":                                                # one-sided: suppress by similarity to the nearest negatives
        k = int(arg(1, 50)); hn = F.normalize(h, dim=1); mo, C = cf(lambda: mk4_fit(P, N))
        sp = hn @ F.normalize(mo, dim=0)
        sn = (hn @ F.normalize(N, dim=1).T).topk(min(k, N.shape[0]), dim=1).values.mean(1)
        d = sp - sn; return torch.sigmoid(GAIN * d / d.std().clamp(min=1e-6))
    if name == "rp":                                                  # positives re-selected on re-profiled reference photos
        # rp-<sel>-<q>: sel ca (top q of the module's CA), r2 (top q of the method's R2), cg (top q of CA x gate),
        # gt (mask fraction > 0.5; diagnostic), all (every token)
        sel = p[1]; q = arg(2, 5) / 100
        def fitp():
            rb = ctx["rbank"]; i = rb["mods"].index(ctx["m"]); Uu = rb[f"u{i}"].to(dev).float(); n, T_, D = Uu.shape
            sc = {"ca": rb[f"ca{i}"], "r2": rb["r2"], "cg": rb[f"ca{i}"] * rb["gate"]}.get(sel)
            if sel == "gt":
                if "gt" not in rb:
                    return None
                msk = rb["gt"] > 0.5
            elif sel == "all":
                msk = torch.ones(n, T_, dtype=torch.bool)
            else:
                kq = max(1, round(q * T_)); msk = torch.zeros(n, T_, dtype=torch.bool)
                msk.scatter_(1, sc.topk(kq, dim=1).indices, True)
            Pp = f(Uu[msk.to(dev)])
            return mk4_fit(Pp, N) if Pp.shape[0] >= 5 else None
        ft = cf(fitp)
        return None if ft is None else S93.g_multi(h, ft[0], ft[1], GAIN)
    if name == "mkz":                                                 # MK4 margin, scaled by this photo's std, sigmoid
        mo, C = cf(lambda: mk4_fit(P, N)); gn = arg(1, GAIN)
        Wn = F.normalize(mo[None] - C, dim=1); pp = Wn @ mo; pm = (Wn * C).sum(1)
        z = (h @ Wn.T - (pp + pm) / 2) / (pp - pm).clamp(min=1e-6)
        z = z.gather(1, (h @ F.normalize(C, dim=1).T).argmax(1, keepdim=True))[:, 0]
        return torch.sigmoid(gn * z / z.std().clamp(min=1e-6))
    if name == "hw":                                                  # per-head MK4, heads weighted by bank separation
        top = int(arg(1, 0)); D = h.shape[1] // H

        def fit_heads():
            out = []
            for j in range(H):
                sl = slice(j * D, (j + 1) * D); Pj = F.normalize(P[:, sl], dim=1); Nj = F.normalize(N[:, sl], dim=1)
                mo, C = mk4_fit(Pj, Nj); out.append((mo, C, float(S93.g_multi(Pj, mo, C, GAIN).mean() - S93.g_multi(Nj, mo, C, GAIN).mean())))
            return out
        fh = cf(fit_heads)
        gs = torch.stack([S93.g_multi(F.normalize(h[:, j * D:(j + 1) * D], dim=1), mo, C, GAIN) for j, (mo, C, _) in enumerate(fh)], 1)
        w = torch.tensor([e[2] for e in fh], device=dev).clamp(min=0)
        if top:
            m = torch.zeros_like(w); m[w.topk(top).indices] = 1; w = m
        return (gs * w).sum(1) / w.sum().clamp(min=1e-6)
    raise ValueError(v)


# ---------------------------------------------------------------- run
def _score(job):
    import torch
    torch.set_num_threads(1)
    from PIL import Image
    import jc_d166 as D66, jc_score44 as S44
    path, maps, truth, ign = job; st = S44.st
    rgb = np.asarray(Image.open(ROOT / path).convert("RGB"), np.uint8); t = truth.astype(bool); v = ~ign.astype(bool); out = []
    for mp in maps:
        g = D66.guided(st.up(st.mm(mp.astype(np.float32)), t.shape), rgb) >= 0.55
        out.append(((g & t & v).sum(), (g & ~t & v).sum(), (~g & t & v).sum()))
    return np.array(out, np.int64)


def auc(s, y):
    import torch
    n1 = int(y.sum()); n0 = int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = torch.empty_like(s); r[s.argsort()] = torch.arange(1, s.numel() + 1, device=s.device, dtype=s.dtype)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def run(a):
    import torch
    import torch.nn.functional as F
    from multiprocessing import get_context
    import jc_lab76 as L76
    torch.manual_seed(SEED)
    c = inc(a.bb); V = ["none", "inc94", "orc"] + [v for v in a.variants.split(",") if v]
    X = jload(W / "items.json")[: a.limit or None]; rd = W / a.bb / "res"; rd.mkdir(parents=True, exist_ok=True)
    todo = [v for v in V if a.force or not (rd / f"{v}.npz").exists()]
    fits = S4.Fits(a.bb, [c]) if any(v.startswith("inc94") for v in todo) else None
    maps = {v: [] for v in todo}; aucs = {v: [] for v in todo}; t0 = time.perf_counter(); banks = {}
    for x in X:
        z = np.load(W / a.bb / "cap" / f"{x['id']}.npz"); key = str(z["key"]); order = [str(m) for m in z["order"]]
        side = {m: S92.side_of(m) for m in order}; low = [m for m in order if side[m] < 64]; sel = S4.sel_modules(c["src"], low)
        ms = [m for m in order if side[m] in S92.res_set(c["fam"])]
        CA = {m: torch.from_numpy(z[f"ca|{m}"]).cuda() for m in order}
        Hh = {m: int(z[f"H|{m}"]) for m in sel}; U = {m: torch.from_numpy(z[f"u|{m}"]).cuda().float() for m in sel}
        h = {m: S93.heads_split(U[m], Hh[m]) for m in sel}
        T = torch.from_numpy(z["truth"].astype(np.float32)).cuda(); Vm = torch.from_numpy((~z["ignore"].astype(bool)).astype(np.float32)).cuda()
        fr = lambda s: F.adaptive_avg_pool2d(T[None, None], s).reshape(-1); vr = lambda s: F.adaptive_avg_pool2d(Vm[None, None], s).reshape(-1)
        sides = {m: side[m] for m in ms} | {"_64": 64}
        SA = {}
        for m in sel:
            sa = m.replace("attn2", "attn1")
            if f"pq|{sa}" in z.files:
                q_, k_ = torch.from_numpy(z[f"pq|{sa}"]).cuda().float(), torch.from_numpy(z[f"pk|{sa}"]).cuda().float()
                SA[m] = torch.softmax(q_ @ k_.transpose(1, 2) / math.sqrt(q_.shape[-1]), -1).mean(0)
        if key not in banks:
            p = W / a.bb / "bank" / f"{key}.pt"; banks = {key: torch.load(p, weights_only=False) if p.exists() else {}}
        s0 = 0
        for m in ms:
            s0 = s0 + F.interpolate(CA[m].reshape(1, 1, side[m], side[m]), size=(64, 64), mode="bilinear", align_corners=False)[0, 0]
        act = S92.mm((s0 / len(ms)).reshape(-1)); act = act >= torch.quantile(act, 0.7)
        S = []; POST = {}; EX = {}
        CA00, h0 = CA, h
        for v in todo:
            # test-time averaging: name&<passes>:<what>, passes n (noise 1-3) / f (mirror) / nf; what c (seed CA), g (gate), cg
            amp = v.split("&")[1] if "&" in v else ""; tags, what = [], ""
            if amp:
                ps, what = amp.split(":"); tags = (["n1", "n2", "n3"] if "n" in ps else []) + (["f0"] if "f" in ps else [])
                for tg in tags:
                    if tg not in EX:
                        EX[tg] = np.load(W / a.bb / f"cap_{tg}" / f"{x['id']}.npz")
            if "~" in v:                                             # seed CA from another capture step (cap_t<step>), gate unchanged
                tg_ = v.split("~")[1]
                if tg_ not in EX:
                    EX[tg_] = np.load(W / a.bb / f"cap_{tg_}" / f"{x['id']}.npz")
                md_ = v.split("~")[1][len(tg_):] if False else ""
                Ct = {m: torch.from_numpy(EX[tg_][f"ca|{m}"]).cuda() for m in order}
                rule = v.split("~")[2] if v.count("~") > 1 else "all"        # all | s (stuff words only) | b (blend, all) | sb (blend, stuff only)
                st = key in STUFF; CT = None
                if rule.startswith("q"):                                  # per photo: pick the step with more CA mass under the gate
                    CA0 = CA00; CT = Ct
                elif rule == "all" or (rule == "s" and st):
                    CA0 = Ct
                elif rule == "b" or (rule == "sb" and st):
                    CA0 = {m: 0.5 * (CA00[m] + Ct[m]) for m in order}
                else:
                    CA0 = CA00
            elif "^" in v:                                             # seed CA from another token choice (cap_tok)
                tk = v.split("^")[1]
                if "tok" not in EX:
                    EX["tok"] = np.load(W / a.bb / "cap_tok" / f"{x['id']}.npz")
                zt = EX["tok"]; tw = [int(i) for i in zt["tgt"]]; eo = int(zt["eos"])
                cols = {"eos": [eo], "weos": tw + [eo], "all": list(range(1, eo)), "alleos": list(range(1, eo + 1)),
                        "ctx": [i for i in range(1, eo) if i not in tw], "word": tw}[tk]
                CA0 = {m: torch.from_numpy(zt[f"full|{m}"]).cuda().float()[:, cols].mean(-1) for m in order}
            else:
                CA0 = CA00
            CA = CA0 if "c" not in what else {m: (CA0[m] + sum(torch.from_numpy(EX[tg][f"ca|{m}"]).cuda() for tg in tags)) / (1 + len(tags)) for m in order}
            hs = [h0] + ([{m: S93.heads_split(torch.from_numpy(EX[tg][f"u|{m}"]).cuda().float(), Hh[m]) for m in sel} for tg in tags] if "g" in what else [])
            v_ = v.split("&")[0].split("^")[0].split("~")[0]
            Gm = None
            if v_.split("%")[0] == "orc":
                Gm = {m: fr(s).clamp(0, 1) for m, s in sides.items()}
            elif v_.split("%")[0].split("@")[0] == "inc94":           # the stored run 94 gate (any backbone), optional modifier
                md = (v_.split("%")[0].split("@") + [""])[1]
                g = {m: S4.gate_one(fits, c, c["t"], key, m, U[m], Hh[m]) for m in sel}; g = {m: x_ for m, x_ in g.items() if x_ is not None}
                if md.startswith("fl"):
                    g = {m: (x_ / (int(md[2:]) / 100)).clamp(max=1) for m, x_ in g.items()}
                Gm = L76.consensus(g, list(g), sides, 64) if g else None
            elif v_.split("%")[0] != "none":
                base, mod = (v_.split("%")[0].split("@") + [""])[:2]; g = {}
                for m in sel:
                    ctx = FITC.setdefault((key, m, base), {"bank": BANKC.setdefault((key, m), {}), "m": m})
                    if base.startswith("rp") and "rbank" not in ctx:
                        rp_ = CACHE / "lab113" / a.bb / "rbank" / f"{key}.pt"
                        if not rp_.exists():
                            continue
                        ctx["rbank"] = RBANK.setdefault(key, torch.load(rp_, weights_only=False))
                    hm = h[m]
                    if mod.startswith("sa"):                             # features diffused by the block's own 16 x 16 self-attention
                        hm = S93.heads_split(torch.nn.functional.normalize(SA[m] @ U[m], dim=-1), Hh[m])
                        if mod == "sa2":
                            hm = S93.heads_split(torch.nn.functional.normalize(SA[m] @ (SA[m] @ U[m]), dim=-1), Hh[m])
                    gg = gate_variant(base, hm, banks[key].get(m), Hh[m], ctx)
                    if gg is not None and len(hs) > 1:
                        gg = (gg + sum(gate_variant(base, hh[m], banks[key].get(m), Hh[m], ctx) for hh in hs[1:])) / len(hs)
                    if gg is not None:
                        if mod == "rn":                                  # per-photo rank (quantile) of the gate
                            gg = (gg.argsort().argsort().float() + 0.5) / gg.numel()
                        elif mod == "mm":
                            gg = S92.mm(gg)
                        elif mod.startswith("fl"):                       # gate floor: values above tau count as fully kept
                            gg = (gg / (int(mod[2:]) / 100)).clamp(max=1)
                        elif mod.startswith("hi"):                       # hinge: below tau suppressed linearly, above kept
                            tq = int(mod[2:]) / 100; gg = ((gg - tq) / (1 - tq)).clamp(min=0) if False else torch.where(gg >= tq, torch.ones_like(gg), gg / tq)
                        g[m] = gg
                Gm = L76.consensus(g, list(g), sides, 64) if g else None
            vg, cov = (v_.split("%") + [""])[:2]
            gam = 2.0 if vg.endswith("@g2") else 0.5 if vg.endswith("@g05") else float(c["gamma"])
            mz = [m for m in order if side[m] in S92.res_set("r16-64")] if cov == "famB" else ms
            if cov == "famB":
                for m in mz:
                    if Gm is not None and m not in Gm:
                        Gm[m] = F.interpolate(Gm["_64"].view(1, 1, 64, 64), size=(side[m], side[m]), mode="area").reshape(-1)
            if "~" in v and v.count("~") > 1 and v.split("~")[2].startswith("q") and CT is not None and Gm is not None:
                qf = lambda C: sum(float((C[m] * Gm[m]).sum() / C[m].sum().clamp(min=1e-12)) for m in mz) / len(mz)
                q0, q1 = qf(CA), qf(CT); rq = v.split("~")[2]
                if rq == "q" and q1 > q0:
                    CA = CT
                elif rq == "qs" and q1 > q0 and key in STUFF:
                    CA = CT
                elif rq == "qw":                                           # soft: weights by gate mass
                    w1 = q1 / max(q0 + q1, 1e-12); CA = {m: (1 - w1) * CA[m] + w1 * CT[m] for m in CA}
                QLOG.append((v, x["id"], q0, q1))
            s = 0
            for m in mz:
                vv = CA[m] if (Gm is None or vg.endswith("@post")) else CA[m] * Gm[m] ** gam
                s = s + F.interpolate(vv.reshape(1, 1, side[m], side[m]), size=(64, 64), mode="bilinear", align_corners=False)[0, 0]
            s = S92.mm((s / len(mz)).reshape(-1))
            if cov == "p07":
                s = s ** 0.7
            elif cov == "fill" and Gm is not None:
                s0n = S92.mm((s0 / len(ms)).reshape(-1))
                s = S92.mm(s + 0.5 * Gm["_64"] * (s0n >= 0.05).float())
            S.append(s); CA = CA0
            POST[v] = Gm["_64"] if Gm is not None else None
            if Gm is not None:
                f64, v64 = fr(64), vr(64); pin = (f64 > 0.5) & (v64 > 0.5); keep = pin | ((f64 < 0.1) & (v64 > 0.5))
                aucs[v].append(auc(Gm["_64"][keep & act], pin[keep & act]))
            else:
                aucs[v].append(float("nan"))
        PQ = [(torch.from_numpy(z[f"pq|{m}"]), torch.from_numpy(z[f"pk|{m}"])) for m in S93.L_UP3]
        Gr = S92.graph(PQ, float(c["tau"])); Rr = S92.r2(Gr, torch.stack(S), float(c["alpha"])); del Gr
        for i, v in enumerate(todo):
            if v.endswith("@post") and POST.get(v) is not None:
                Rr[i] = S92.mm(Rr[i] * POST[v])
            maps[v].append(Rr[i].reshape(64, 64).float().cpu().numpy().astype(np.float16))
    print(f"maps {time.perf_counter() - t0:.0f}s", flush=True)
    jobs = [(x["path"], [maps[v][i] for v in todo], np.load(W / a.bb / "cap" / f"{x['id']}.npz")["truth"],
             np.load(W / a.bb / "cap" / f"{x['id']}.npz")["ignore"]) for i, x in enumerate(X)]
    with get_context("fork").Pool(a.workers) as p:
        R_ = list(p.map(_score, jobs))
    for j, v in enumerate(todo):
        np.savez(rd / f"{v}.npz", c=np.stack([r[j] for r in R_]), auc=np.array(aucs[v]), ids=np.array([x["id"] for x in X]))
    table(a)


def table(a):
    X = jload(W / "items.json")[: a.limit or None]; rd = W / a.bb / "res"; cls = np.array([x["cls"] for x in X])
    V = ["none", "inc94", "orc"] + [v for v in a.variants.split(",") if v]
    R = {v: np.load(rd / f"{v}.npz") for v in V if (rd / f"{v}.npz").exists()}
    iou = lambda c: c[:, 0] / np.maximum(c.sum(1), 1)

    def cm(c):
        return float(np.mean([c[cls == k, 0].sum() / max(c[cls == k].sum(), 1) for k in np.unique(cls)]))
    ref = a.ref; rng = np.random.default_rng(0); B = rng.integers(0, len(X), (2000, len(X)))
    print(f"\n{a.bb}: {len(X)} items | class-macro mIoU, mean item IoU, Δ item IoU vs {a.ref} [95% boot], wins/losses, gate AUC (active)")
    for v in V:
        if v not in R:
            continue
        c = R[v]["c"]; d = iou(c) - iou(R[ref]["c"]); bd = d[B].mean(1)
        print(f"  {v:22s} cm {cm(c):.4f}  item {iou(c).mean():.4f}  Δ {d.mean():+.4f} [{np.percentile(bd, 2.5):+.4f}, {np.percentile(bd, 97.5):+.4f}]"
              f"  w/l {int((d > 0.005).sum()):2d}/{int((d < -0.005).sum()):2d}  auc {np.nanmean(R[v]['auc']):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for cm_ in ("items", "cap", "bank", "run", "table", "rprof"):
        p = sp.add_parser(cm_); p.add_argument("--bb", default="sd21"); p.add_argument("--variants", default="")
        p.add_argument("--limit", type=int, default=0); p.add_argument("--workers", type=int, default=8); p.add_argument("--force", action="store_true")
        p.add_argument("--ref", default="inc"); p.add_argument("--tag", default=""); p.add_argument("--sets", default="lab113,lab113chk"); p.add_argument("--tpl", type=int, default=0)
    a = ap.parse_args()
    {"items": items, "cap": cap, "bank": bank, "run": run, "table": table, "rprof": rprof}[a.cmd](a)
