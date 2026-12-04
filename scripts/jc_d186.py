#!/usr/bin/env python3
"""Run 86 (runs/86_ovam_token/PLAN.md; env trdp): NEGATE with OVAM's optimized token on the generated benchmarks.

capture-gen --set voc|coco   one regeneration per image, exactly run 66's capture_gen (same split, H profiles, gate, walk),
             plus the token column: OVAM's released VOC token (configs/ovam/tokens_VOC.npy, the token form of runs 15/33:
             keys [<SoT>, token], softmax over those two keys, conditional query, head mean, uniform mean over the 31 calls
             of the 11 selected modules, as the word column's Tu). Seeds:
               u-  word, no gate     uL  word, gate (= paper 2 / run 66)
               t-  token, no gate    tL  token, same gate
             each -> R2 (run 66 code).                                  -> <W>/cap_gen_<set>/<iid>.npz (run 66's format)
score        run 66's scorer: D166_WORK=<W> D166_GUIDED=R2 D166_CRF= ... score --dom gen --set ...
report       -> runs/86_ovam_token/result{tag}.md
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("D166_WORK", "/home/shafa/sg_comp/jc_d186")
import jc_d166 as D66  # noqa: E402

W = D66.W
W66 = Path("/home/shafa/sg_comp/jc_d166")
OUT = ROOT / "runs/86_ovam_token"
TOKENS = ROOT / "configs/ovam/tokens_VOC.npy"
SEEDS = ("u-", "uL", "t-", "tL")
PROPS = ("seed", "R2")


def token_states(pipe, released, classname):
    """[1, 2, 768] = (<SoT> output, released token); as jc_ladder.token_states (runs 15 / 33)."""
    import torch
    tok = torch.from_numpy(np.asarray(released[classname.replace(" ", "-")], np.float32)).to(pipe.device)
    with torch.inference_mode():
        empty = pipe.tokenizer("", return_tensors="pt").input_ids.to(pipe.device)
        sot = pipe.text_encoder(empty)[0][0, 0].float()
    return torch.stack((sot, tok))[None]


def token_sums(pipe, rec, states):
    """per module: uniform mean over the recorded calls of the head-mean token probability (softmax over [<SoT>, token])."""
    import torch
    Tt, kc = {}, {}
    for step, name, q, kst, mask, scale in rec.ca_store:
        if name not in kc:
            mod = pipe.unet.get_submodule(name); st = states.to(mod.to_k.weight.dtype)
            if getattr(mod, "norm_cross", None):
                st = mod.norm_encoder_hidden_states(st)
            kc[name] = mod.to_k(st).reshape(1, 2, mod.heads, -1).permute(0, 2, 1, 3)[0].float()   # [heads, 2, d]
        p = (q.float() @ kc[name].transpose(-1, -2) * scale).softmax(-1)[..., 1].mean(0)
        Tt[name] = Tt.get(name, 0) + p / 31
    return Tt


def capture_gen(a):
    import torch
    import jc_d158 as D
    E = D.E; G38, G36, T, J, AB, M = E.G38, E.G36, E.T, E.J, E.AB, E.M
    rt = J.make_runtime(G36.MODEL); md = rt["modules"]; assert md[64] == D66.UP[2]
    rt["recorder_class"].extra_sa = (md[16], md[32], D66.UP[0], D66.UP[1])
    FIT = torch.load(E.WORK / "fit.pt", weights_only=False); Sp = E.load_split("")
    released = np.load(TOKENS, allow_pickle=True).item()
    out = W / f"cap_gen_{a.set}"; out.mkdir(parents=True, exist_ok=True); checked = False
    rows = [r for r in E.nr.rows(a.set) if r["image_id"] in Sp][a.shard::a.num_shards]
    rows = rows[:a.limit] if a.limit else rows
    with torch.no_grad():
        for row in rows:
            iid = row["image_id"]; o = out / f"{iid}.npz"
            if o.exists():
                continue
            t0 = time.perf_counter(); x = Sp[iid]; rec, sample = J.generate(rt, row, a.set); lab = AB.label(row)
            pairs = list(rec.multiscale_qk[D66.UP[0]]) + list(rec.multiscale_qk[D66.UP[1]]) + list(rec.sa_qk); assert len(pairs) == 33
            Q = {m: q.to(E.DEV) for m, q in T.qbar(rec).items()}; Tw, Tu = G38.tsums(rec)
            Tt = token_sums(rt["pipe"], rec, token_states(rt["pipe"], released, lab)); assert set(Tt) == set(Tu), (set(Tt) ^ set(Tu))
            mres = {m: math.isqrt(q.shape[0]) for m, q in Q.items()}; base = {}
            for m, q in Q.items():
                mo, C = E.profile_for(FIT, "H", iid, x, lab, m)
                if mo is not None and C is not None:
                    base[m] = M.g_multi(q, mo.to(E.DEV), C.to(E.DEV))
            lr = G36.consensus(base, {m: (1.0 if mres[m] < 64 else 0.0) for m in base}); gp = G38.powered(lr, Q, E.GAMMA)
            seeds = torch.stack([G38.make_seed(Tu), G38.make_seed(Tu, gp), G38.make_seed(Tt), G38.make_seed(Tt, gp)]).float()
            S = D66.mmb(seeds.reshape(len(SEEDS), -1)); G = D66.graph(pairs); _, R2 = D66.d1_r2(G, S); del G
            maps = {"seed": S, "R2": R2}
            if not checked:
                f66 = W66 / f"cap_gen_{a.set}" / f"{iid}.npz"
                if f66.exists():
                    z = np.load(f66); n66 = [str(n) for n in z["names"]]
                    for s in ("u-", "uL"):
                        for p in PROPS:
                            d = np.abs(z["maps"][n66.index(f"{s}|{p}")].astype(np.float32).reshape(-1) - maps[p][SEEDS.index(s)].cpu().numpy()).max()
                            print(f"check {iid} {s}|{p} vs run 66: max |diff| {d:.1e}", flush=True)
                    print(f"check {iid} image vs run 66: max |diff| {int(np.abs(z['image'].astype(int) - np.asarray(sample.generated_image, np.int64)).max())}", flush=True)
                checked = True
            arr = np.stack([maps[p][i].float().cpu().numpy().reshape(64, 64) for i in range(len(SEEDS)) for p in PROPS])
            assert np.isfinite(arr).all()
            tmp = o.with_name(o.stem + ".tmp.npz")
            np.savez(tmp, maps=arr.astype(np.float16), names=np.array([f"{s}|{p}" for s in SEEDS for p in PROPS]), cls=lab,
                     truth=np.asarray(sample.target_mask, bool), image=np.asarray(sample.generated_image, np.uint8), half=x["half"], wi=x["wi"])
            os.replace(tmp, o)
            print(f"[d186:gen-{a.set}] {iid} {lab} {time.perf_counter() - t0:.1f}s", flush=True)
            J.cleanup(rt, rec, sample); del pairs; torch.cuda.empty_cache()


def report(a):
    import jc_score44 as S44
    from jc_ladder70 import Set
    T55 = S44.T55; at = lambda v: v[T55] if v.ndim == 2 else v
    cols = []
    for s, nm in (("voc", "VOC-Sim"), ("coco", "COCO-Cap")):
        fs = sorted(f for f in (W / f"scores_gen_{s}").glob("*.npz") if ".tmp" not in f.name)
        if not fs: continue
        Z = [np.load(f) for f in fs]
        for sub, sel in (("", None), (", word in prompt", True), (", word not in prompt", False)):
            if s == "voc" and sel is not None: continue
            ZZ = [z for z in Z if sel is None or bool(z["wi"]) == sel]
            if not ZZ: continue
            S = Set(np.array([str(z["cls"]) for z in ZZ]), np.array([str(z["img"]) for z in ZZ]), a.boot)
            cols.append((nm + sub, S, (lambda k, ZZ=ZZ: np.stack([at(z[k]) for z in ZZ])), len(ZZ)))
    L = ["# Run 86: NEGATE with OVAM's optimized token (`PLAN.md`)\n",
         f"Class-macro mIoU at 0.55 after R2, raw and with the edge-aware filter; paired image bootstrap ({a.boot}); "
         "one regeneration per image, word and token columns from the same generation. " + "; ".join(f"{c[0]}: {c[3]} images" for c in cols) + ".\n",
         "## 1. mIoU\n", "| Query | Gate | Read-out | " + " | ".join(c[0] for c in cols) + " |", "|---|---|---|" + "---:|" * len(cols)]
    for q, sn, sg in (("class word", "u-", "uL"), ("OVAM token", "t-", "tL")):
        for gl, s in (("no", sn), ("yes", sg)):
            for ro, lab in (("R2|g", "R2 + filter (method)"), ("R2|raw", "R2 raw")):
                L.append(f"| {q} | {gl} | {lab} | " + " | ".join(f"{S.miou(get(f'{s}|{ro}')):.3f}" for _, S, get, _ in cols) + " |")
    L += ["\n## 2. Differences [95%] (R2 + filter)\n", "| Contrast | " + " | ".join(c[0] for c in cols) + " |", "|---|" + "---|" * len(cols)]
    for lab, x, y in (("token − word, both gated (NEGATE with the token − NEGATE)", "tL", "uL"), ("token − word, no gate", "t-", "u-"),
                      ("gate gain with the token (tL − t-)", "tL", "t-"), ("gate gain with the word (uL − u-)", "uL", "u-")):
        L.append(f"| {lab} | " + " | ".join("{:+.3f} [{:+.3f}, {:+.3f}]".format(*S.delta(get(f"{x}|R2|g"), get(f"{y}|R2|g"))) for _, S, get, _ in cols) + " |")
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result{a.tag}.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("capture-gen"); p.add_argument("--set", required=True, choices=["voc", "coco"])
    p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1); p.add_argument("--limit", type=int, default=0)
    p = sp.add_parser("report"); p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
    a = ap.parse_args(); {"capture-gen": capture_gen, "report": report}[a.cmd](a)
