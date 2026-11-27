"""Run 52 lab helpers: load the raw-attention dumps, build maps, score them (class-macro mIoU at 0.55, photo bootstrap)."""
from __future__ import annotations

import json, math, os, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
W = Path(os.environ.get("LAB52_WORK", "/home/shafa/sg_comp/jc_lab52"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
THR, SMALL = 0.55, 0.05
ERS_ENT, ERS_IT = 0.2, 10          # iSeg's COCO settings (jc_swap47.CFG["coco"])


def mmt(v):
    v = v.float(); return (v - v.min()) / (v.max() - v.min()).clamp_min(1e-12)


def up64(t):
    s = math.isqrt(t.shape[-1])
    if s == 64:
        return t.reshape(*t.shape[:-1], 4096)
    sh = t.shape[:-1]
    return F.interpolate(t.reshape(-1, 1, s, s).float(), size=(64, 64), mode="bilinear", align_corners=False).reshape(*sh, 4096)


class Item:
    """one item's dump (prompts T, F) on DEV, its truth masks, and cached self-attention matrices."""

    def __init__(self, x, s):
        self.x = x; self.id = x["id"]; self.small = x["area"] < SMALL
        self.d = torch.load(W / s / "dump" / f"{x['id']}.pt", map_location=DEV, weights_only=False)
        z = np.load(W / s / "masks" / f"{x['id']}.npz")
        self.t, self.valid, self.other = z["truth"], ~z["ignore"], z["other"]
        self._H = {}

    def ca(self, P, tok=None):
        """[11, 4096] head-mean cross-attention to the target tokens (or `tok`), upsampled to 64 x 64."""
        p = self.d[P]; tg = p["sel"][self.x["cls"]] if tok is None else tok
        return torch.stack([up64(p["ca"][m][:, tg].float().mean(-1)) for m in p["order"]])

    def gate(self, P):
        p = self.d[P]
        if p["ga"] is None:
            return None
        return torch.stack([up64(p["ga"][m].float()) for m in p["order"]])

    def seed(self, P, gated=True):
        """our seed: uniform mean over the 11 modules of (CA x gate) at 64 x 64 (= make_seed), min-maxed."""
        p = self.d[P]; tg = p["sel"][self.x["cls"]]; s = 0
        for m in p["order"]:
            t = p["ca"][m][:, tg].float().mean(-1)
            if gated and p["ga"] is not None:
                t = t * p["ga"][m].float()
            s = s + up64(t)
        return mmt(s)

    def H(self, P, res=64):
        k = (P, res)
        if k not in self._H:
            q, kk = self.d[P]["qk"][res]; q, kk = q.float(), kk.float()
            self._H[k] = torch.softmax(torch.bmm(q, kk.transpose(1, 2)) / math.sqrt(q.shape[-1]), dim=-1)
        return self._H[k]

    def V0(self, P, v, steps=2):
        H = self.H(P); x = v[None].expand(H.shape[0], -1)
        for _ in range(steps):
            x = torch.bmm(H, x.unsqueeze(-1)).squeeze(-1)
        return x.mean(0)

    def ers(self, P, v, ent=ERS_ENT, it=ERS_IT, heads=(1, 2)):
        q, k = self.d[P]["ers"]; q, k = q.float(), k.float()
        A = torch.stack([(q[h] @ k[h].T * (q.shape[-1] ** -0.5)).softmax(-1) for h in heads]).mean(0)
        T = A / torch.amax(A, dim=-2, keepdim=True)
        T = T + torch.where(T == 0, 0, ent * torch.log10(torch.e * T)); T = torch.clamp(T, min=0)
        T = T / T.sum(dim=-1, keepdim=True)
        x = v.reshape(-1, 1) - v.min(); x = x / x.sum()
        for _ in range(it):
            x = T @ x; x = x - x.amin(); x = x / x.sum()
        return x[:, 0]

    def score(self, m, thr=THR):
        """tp, fp, fn of the min-maxed map at thr (bilinear to the mask size, min-max again: jc_iseg50.score_photo)."""
        m = mmt(m.reshape(64, 64))
        u = F.interpolate(m[None, None], size=self.t.shape, mode="bilinear", align_corners=False)[0, 0]
        u = mmt(u).cpu().numpy() >= thr; v = self.valid
        return int((u & self.t & v).sum()), int((u & ~self.t & v).sum()), int((~u & self.t & v).sum()), \
            int((u & self.other & v).sum())


def load_set(s, limit=0):
    X = json.loads((W / s / "items.json").read_text())
    X = [x for x in X if (W / s / "dump" / f"{x['id']}.pt").exists()]
    if limit:
        X = X[:limit]
    return X


class Board:
    """records of (map name, item) -> counts; class-macro mIoU and paired photo bootstrap deltas."""

    def __init__(self, X, boot=2000):
        self.X = {x["id"]: x for x in X}; self.r = defaultdict(dict)
        self.photos = sorted({x["img"] for x in X}); self.pi = {p: i for i, p in enumerate(self.photos)}
        self.Wb = np.random.default_rng(0).multinomial(len(self.photos), [1 / len(self.photos)] * len(self.photos),
                                                       size=boot).astype(np.float64)

    def add(self, name, xid, c):
        self.r[name][xid] = c

    def mats(self, name, sub=None):
        ids = [i for i in self.r[name] if sub is None or sub(self.X[i])]
        cls = sorted({self.X[i]["cls"] for i in ids}); ci = {c: j for j, c in enumerate(cls)}
        T = np.zeros((len(self.photos), len(cls))); U = np.zeros_like(T)
        for i in ids:
            tp, fp, fn = self.r[name][i][:3]; p, j = self.pi[self.X[i]["img"]], ci[self.X[i]["cls"]]
            T[p, j] += tp; U[p, j] += tp + fp + fn
        return T, U

    def miou(self, name, sub=None):
        T, U = self.mats(name, sub)
        if T.size == 0:
            return float("nan")
        cs = U.sum(0) > 0; return float((T.sum(0)[cs] / U.sum(0)[cs]).mean())

    def delta(self, a, b, sub=None):
        Ta, Ua = self.mats(a, sub); Tb, Ub = self.mats(b, sub)
        if Ta.size == 0:
            return (float("nan"),) * 3
        def m(T, U, w):
            t, u = w @ T, w @ U; ok = u > 0
            return np.where(ok, t / np.maximum(u, 1e-9), np.nan)
        d = np.nanmean(m(Ta, Ua, self.Wb), 1) - np.nanmean(m(Tb, Ub, self.Wb), 1)
        return self.miou(a, sub) - self.miou(b, sub), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))

    def line(self, a, ref):
        f = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
        sm, ns = (lambda x: x["area"] < SMALL), (lambda x: x["area"] >= SMALL)
        return (f"{a:28s} {self.miou(a):.3f}  Δ {f(self.delta(a, ref))}  small {f(self.delta(a, ref, sm))}  "
                f"not-small {f(self.delta(a, ref, ns))}")
