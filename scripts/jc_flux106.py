#!/usr/bin/env python3
"""Run 106 (runs/106_flux_goca_base/PLAN.md): GoCA's read-out as the Flux base map, NEGATE's gate and walk on top.

V100 (16 GB) port: FLUX.1-dev in bf16 with block-level group offload (weights stream from CPU, one block at a time).
One pass per item and sigma records, at every one of the 57 blocks, the head-mean joint-softmax image->text map and
image->image map (post-RoPE, as GoCA), the raw attention output of the reference block s8 (GoCA's block 27), run 100's
text-only seeds, the walk graph's q/k (d0-18) and the gate features at s0.

Read-outs (all followed by run 100's R2 walk, guided filter and threshold 0.55):
  ours    run 100's seed: text-only softmax, single blocks 0-18, min-max mean
  gfull   GoCA: 57 blocks weighted by <softmax(o_ref o_ref^T / sqrt d), image->image map>, clamp, per-pixel sum-1 over
          the 512 tokens, word = mean of its tokens, divided by the special-token mass (eos, pad, lone '▁'), blur 5, min-max
  gunif   as gfull with uniform block weights
  gnores  as gfull without the special-token division
Gates (fixed, no re-fit): g103 = run 103's chosen gate (s0 q walk F k4 g1), g105 = run 105's (s0 o ctx F k2 g0.5).

emb | dev --stage 3 | score | select | cap --src | sem --src | report | compare
"""
from __future__ import annotations

import argparse, json, math, os, shutil, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import jc_r100 as A                                                       # noqa: E402
import jc_flux100 as B                                                    # noqa: E402
import jc_flux101 as F1                                                   # noqa: E402
import jc_flux103 as F3                                                   # noqa: E402

CACHE = Path("/home/shafa/sg_comp")
W = Path(os.environ.get("FX106_WORK", str(CACHE / "jc_flux106")))
OUT = ROOT / os.environ.get("FX106_OUT", "runs/106_flux_goca_base")
W103, W105 = CACHE / "jc_flux103", CACHE / "jc_flux105"
OFFLOAD = os.environ.get("FX106_OFFLOAD", "1") == "1"
SIGMAS = (0.5, 0.15)
ROS = ("ours", "gfull", "gunif", "gnores")
GATES = ("none", "g103", "g105")
REF = "s8"                                                               # GoCA's 'vit-block27' (19 double blocks first)
ALLB = [f"d{i}" for i in range(19)] + [f"s{i}" for i in range(38)]
SEED = 106


def _gate_arm(g):
    return json.loads(((W103 if g == "g103" else W105) / "choice4.json").read_text())["arm"]


def name(x):
    return B.name(x) + f"|{x['ro']}|{x['gate']}"


def arms_for(stage):
    base = F1.base_arm()
    A_ = [(dict(base, sigma=s, ro=r, gate=g), g != "none") for s in SIGMAS for r in ROS for g in GATES]
    A_.sort(key=lambda t: not (t[0]["sigma"] == 0.5 and t[0]["ro"] == "ours" and t[0]["gate"] == "none"))  # reference first
    return A_


def eval_arms():
    c = F1.choice(3)["arm"]
    return [dict(c, gate="none"), c]


def emb_(a):
    W.mkdir(parents=True, exist_ok=True); shutil.copy(W105 / "emb.pt", W / "emb.pt"); print("[flux106:emb] copied run 105's emb.pt")


# ---------------------------------------------------------------- model
class Rec(F3.Rec):
    def __init__(self):
        super().__init__(); self.cross, self.selfm, self.ref = {}, {}, None

    def clear(self):
        super().clear(); self.cross, self.selfm, self.ref = {}, {}, None


def make_proc(rec, bname):
    import torch
    import torch.nn.functional as F
    from diffusers.models.transformers.transformer_flux import _get_qkv_projections, apply_rotary_emb, dispatch_attention_fn
    TXT = B.TXT

    def proc(attn, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None):
        q, k, v, eq, ek, ev = _get_qkv_projections(attn, hidden_states, encoder_hidden_states)
        q, k, v = (t.unflatten(-1, (attn.heads, -1)) for t in (q, k, v))
        q, k = attn.norm_q(q), attn.norm_k(k)
        if attn.added_kv_proj_dim is not None:
            eq, ek, ev = (t.unflatten(-1, (attn.heads, -1)) for t in (eq, ek, ev))
            eq, ek = attn.norm_added_q(eq), attn.norm_added_k(ek)
            q, k, v = torch.cat([eq, q], 1), torch.cat([ek, k], 1), torch.cat([ev, v], 1)
        gate = rec.on and bname in rec.gq
        if gate:
            with torch.no_grad():
                qp = q[0, TXT:].float(); rec.g[bname] = F.normalize(qp.reshape(qp.shape[0], -1), dim=-1)
        if image_rotary_emb is not None:
            q = apply_rotary_emb(q, image_rotary_emb, sequence_dim=1); k = apply_rotary_emb(k, image_rotary_emb, sequence_dim=1)
        out = dispatch_attention_fn(q, k, v, attn_mask=attention_mask)
        if gate:
            with torch.no_grad():
                op = out[0, TXT:].float(); rec.go[bname] = F.normalize(op.reshape(op.shape[0], -1), dim=-1)
        if rec.on:
            with torch.no_grad():
                D = q.shape[-1]; qi = q[0, TXT:].transpose(0, 1).float()
                kt = k[0, :TXT].transpose(0, 1).float(); ki = k[0, TXT:].transpose(0, 1).float()
                st = torch.bmm(qi, kt.transpose(1, 2)) / math.sqrt(D)
                si = torch.bmm(qi, ki.transpose(1, 2)) / math.sqrt(D)
                lse = torch.logaddexp(torch.logsumexp(st, -1), torch.logsumexp(si, -1))
                w = rec.widx
                tn = torch.softmax(st, -1)[..., w].sum(-1).mean(0)
                pt = torch.exp(st - lse[..., None])
                rec.seed[bname] = {"tn": tn, "jt": pt[..., w].sum(-1).mean(0)}
                rec.cross[bname] = pt.mean(0).half(); del pt
                rec.selfm[bname] = torch.exp(si - lse[..., None]).mean(0).half(); del si
                if bname == REF:
                    rec.ref = out[0, TXT:].float().reshape(out.shape[1] - TXT, -1)
                if bname in rec.keep:
                    rec.d[bname] = {"q": qi.to(torch.bfloat16), "k": ki.to(torch.bfloat16),
                                    "o": out[0, TXT:].transpose(0, 1).to(torch.bfloat16)}
                del st
        out = out.flatten(2, 3).to(q.dtype)
        if encoder_hidden_states is not None:
            e, h = out.split_with_sizes([encoder_hidden_states.shape[1], out.shape[1] - encoder_hidden_states.shape[1]], dim=1)
            return attn.to_out[1](attn.to_out[0](h)), attn.to_add_out(e)
        return out
    return proc


def load():
    import torch
    from diffusers import FluxPipeline
    from transformers import T5TokenizerFast
    pipe = FluxPipeline.from_pretrained(B.REPO, torch_dtype=torch.bfloat16, text_encoder=None, text_encoder_2=None, tokenizer=None)
    # stream blocks from CPU only on small GPUs (V100 16 GB); an A100 holds the whole model (same kernels, faster)
    if OFFLOAD and torch.cuda.get_device_properties(0).total_memory < 30 * 2**30:
        pipe.vae.to("cuda")
        pipe.transformer.enable_group_offload(onload_device=torch.device("cuda"), offload_device=torch.device("cpu"),
                                              offload_type="block_level", num_blocks_per_group=1, use_stream=True)
    else:
        pipe.to("cuda")
    pipe.tok2 = T5TokenizerFast.from_pretrained(B.REPO, subfolder="tokenizer_2")
    rec = Rec(); tr = pipe.transformer
    for i, b in enumerate(tr.transformer_blocks):
        b.attn.set_processor(make_proc(rec, f"d{i}"))
    for i, b in enumerate(tr.single_transformer_blocks):
        b.attn.set_processor(make_proc(rec, f"s{i}"))
    B._EMB = torch.load(W / "emb.pt", weights_only=False)
    return pipe, rec


# ---------------------------------------------------------------- read-outs
_SPEC = {}


def special_idx(tok, word):
    if word not in _SPEC:
        ids = tok(f"A photograph of a {word}", padding="max_length", max_length=B.TXT, truncation=True)["input_ids"]
        wi = set(B.word_index(tok, word)); sp = {tok.pad_token_id, tok.eos_token_id, tok.convert_tokens_to_ids("▁")}
        _SPEC[word] = [i for i, t in enumerate(ids) if t in sp and i not in wi]
    return _SPEC[word]


def goca_seeds(rec, widx, spec):
    """-> {'gfull', 'gunif', 'gnores'}: [4096] maps (GoCA's layer weighting / special-token rescaling / blur / min-max)."""
    import torch
    import torchvision.transforms.functional as TF
    import jc_sd92 as S92
    o = rec.ref; Aref = torch.softmax(o @ o.T / math.sqrt(o.shape[1]), -1)
    wts = torch.stack([(Aref * rec.selfm[b].float()).sum() for b in ALLB]).clamp(min=0)
    C = torch.stack([rec.cross[b] for b in ALLB])                                    # [57, 4096, 512] fp16
    out = {}
    for nm, ww, resc in (("gfull", wts, True), ("gunif", torch.ones_like(wts), True), ("gnores", wts, False)):
        ww = ww / ww.sum(); Ag = torch.einsum("l,lnt->nt", ww, C.float()).clamp(min=0)
        Ag = Ag / Ag.sum(-1, keepdim=True).clamp_min(1e-12)
        s = Ag[:, widx].mean(-1)
        if resc:
            s = s / Ag[:, spec].sum(-1).clamp_min(1e-12)
        s = TF.gaussian_blur(s.reshape(1, B.GRID, B.GRID), kernel_size=5).reshape(-1)
        out[nm] = S92.mm(s)
    rec.wts = wts
    return out


_GF = {}


def gate_map(rec, key, g):
    import jc_sd93 as S93
    import torch
    x = _gate_arm(g)
    if g not in _GF:
        fk = (x["feat"], "walk", x["fit"]) if g == "g103" else (x["feat"], "ctx", x["fit"])
        d = torch.load(((W103 if g == "g103" else W105) / "fit" / "s0.pt"), weights_only=False)["fits"][fk]
        _GF[g] = {k: v.cuda() for k, v in d["mo"].items()}, {k: v.cuda() for k, v in d["neg"].items()}
    mo, ng = _GF[g][0].get((key, "s0")), _GF[g][1].get((key, "s0"))
    if mo is None or ng is None:
        return None, x
    return S93.g_multi(F3.feat(rec, "s0", x["feat"]), mo, ng, float(x["gain"])).clamp(0, 1), x


def compute(pipe, rec, img, key, word, arms):
    """-> ({name: (seed, R2)}, gated arms without a fit); one pass per sigma for every arm."""
    import torch
    import jc_sd92 as S92
    res, miss = {}, 0
    for sig in sorted({x["sigma"] for x in arms}):
        As = [x for x in arms if x["sigma"] == sig]; c = As[0]
        F1.forward(pipe, rec, img, word, sig, B.BG[c["gb"]], ("s0",))
        seeds = {"ours": S92.mm(torch.stack([S92.mm(rec.seed[b][c["typ"]]) for b in B.BG[c["sb"]]]).mean(0))}
        if any(x["ro"] != "ours" for x in As):
            seeds.update(goca_seeds(rec, rec.widx, special_idx(pipe.tok2, word)))
        gm = {g: gate_map(rec, key, g) for g in {x["gate"] for x in As} if g != "none"}
        S = []
        for x in As:
            s = seeds[x["ro"]]
            if x["gate"] != "none":
                gv, ga = gm[x["gate"]]
                if gv is None:
                    miss += 1
                else:
                    s = s * gv ** float(ga["gamma"])
            S.append(S92.mm(s))
        S = torch.stack(S); G = B.build_graph(rec, c["gs"], c["gb"], c["tau"]); R = B.r2(G, S); del G
        for i, x in enumerate(As):
            res[name(x)] = (S[i], R[i])
        rec.clear(); torch.cuda.empty_cache()
    return res, miss


# ---------------------------------------------------------------- reports
def _retitle(p, kind):
    if not p.exists():
        return
    t = p.read_text().replace("Run 101", "Run 106").replace("run 101 stage", "run 106 stage")
    if kind == "stage":
        t = t.replace("gate blocks x feature x filter (gain 4, gamma 1)", "read-out x sigma x gate (V100, one capture)")
    p.write_text(t)


def compare(a):
    """descriptive: run 106 Flux rows − run 105 Flux rows (separate captures: A100 vs V100, different base)."""
    rng = np.random.default_rng(SEED); L = ["\n## Descriptive: run 106 − run 105 (separate captures, A100 vs V100)\n",
                                            "| Set | photos | 105 no gate | 106 no gate | 105 NEGATE | 106 NEGATE | Δ no gate | Δ NEGATE |",
                                            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s in A.SETS:
        fs = sorted(f for f in (W / f"sem_{s}").glob("*.npz") if ".tmp" not in f.name and (W105 / f"sem_{s}" / f.name).exists())
        if not fs:
            continue
        Z = np.stack([np.concatenate([np.load(W105 / f"sem_{s}" / f.name)["c"], np.load(f)["c"]]) for f in fs])
        m = A.miou(Z.sum(0))[:, A.I55]
        L.append(f"| {s} | {len(fs)} | {100 * m[0]:.1f} | {100 * m[2]:.1f} | {100 * m[1]:.1f} | {100 * m[3]:.1f} | "
                 f"{100 * (m[2] - m[0]):+.1f} | {100 * (m[3] - m[1]):+.1f} |")
    p = OUT / "result.md"; txt = "\n".join(L) + "\n"; print(txt)
    if p.exists():
        p.write_text(p.read_text() + txt)


def ro_table(a):
    """dev: read-out comparison (ungated and each gate) at each sigma, from stage 3 scores (same capture)."""
    import jc_sd94 as S94
    X = B.dev_items(); per = {}
    for f in sorted((W / "s3" / "scores").glob("*.npz")):
        z = np.load(f); per[f.stem] = {str(k): c for k, c in zip(z["keys"], z["c"])}
    it = [x for x in X if x["id"] in per]; E = S94.Cols(it, a.boot); I = S94.I55
    arms = [x for x, _ in arms_for(3)]; C = {name(x): np.stack([per[i["id"]][name(x)] for i in it]) for x in arms}
    ref = name(arms[0]); br = E.boot(C[ref][:, I])
    L = ["\n## Dev read-out table (same capture; class-macro mIoU at 0.55, mean of columns; Δ vs run 100's seed at σ 0.5, no gate)\n",
         "| σ | read-out | no gate | + g103 | + g105 |", "|---:|---|---:|---:|---:|"]
    for s in SIGMAS:
        for r in ROS:
            cells = []
            for g in GATES:
                k = name(dict(F1.base_arm(), sigma=s, ro=r, gate=g)); v = E.score(C[k][:, I])
                lo = float(np.percentile(E.boot(C[k][:, I]) - br, 2.5))
                cells.append(f"{v:.4f} ({v - E.score(C[ref][:, I]):+.4f}, LB {lo:+.4f})")
            L.append(f"| {s:g} | {r} | " + " | ".join(cells) + " |")
    txt = "\n".join(L) + "\n"; print(txt); p = OUT / "stage3.md"
    if p.exists():
        p.write_text(p.read_text() + txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("emb", "dev", "score", "select", "rotable", "cap", "sem", "report", "compare"))
    ap.add_argument("--stage", type=int, default=3); ap.add_argument("--src", choices=A.SETS)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args(); W.mkdir(parents=True, exist_ok=True)
    F1.W, F1.OUT = W, OUT                                    # cap checks the ungated map vs run 100 (A100): descriptive
    F1.name, F1.arms_for, F1.compute, F1.eval_arms, F1.load = name, arms_for, compute, eval_arms, load
    cmd = {"emb": emb_, "dev": F1.dev, "score": F1.score, "select": F1.select, "rotable": ro_table, "cap": F1.cap,
           "sem": F1.sem, "report": F1.report, "compare": compare}[a.cmd]
    cmd(a)
    if a.cmd == "select":
        _retitle(OUT / f"stage{a.stage}.md", "stage")
    if a.cmd == "report":
        _retitle(OUT / "result.md", "report")


if __name__ == "__main__":
    main()
