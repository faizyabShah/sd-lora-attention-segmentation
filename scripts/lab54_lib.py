"""Run 54 lab helpers (runs/54_lab/PREREG.md): load run 54's dumps, build maps, score (class-macro mIoU at 0.55 with the
class key (column, class), paired photo bootstrap, per-column breakdown)."""
from __future__ import annotations

import json, math, os, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from lab52_lib import mmt, up64, Board as B52, THR, SMALL  # noqa: E402

W = Path(os.environ.get("LAB54_WORK", "/home/shafa/sg_comp/jc_lab54"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
COLS = ("voc", "context", "coco")


class Item:
    def __init__(self, x, s):
        self.x = x; self.id = x["id"]; self.col = x["col"]; self.small = x["area"] < SMALL
        self.d = torch.load(W / s / "dump" / f"{x['id']}.pt", map_location=DEV, weights_only=False)
        z = np.load(W / s / "masks" / f"{x['id']}.npz")
        self.t, self.valid, self.other = z["truth"], ~z["ignore"], z["other"]
        self.order = self.d["order"]; self.tg = self.d["tg"]; self._H = {}

    def ca(self, m, tok=None):
        return self.d["ca77"][m][:, self.tg if tok is None else tok].float().mean(-1)

    def seed(self, gate="ga", mods=None, ca=None, raw=False):
        """our seed: mean over modules of (target CA x gate), at 64 x 64, min-maxed (= jc_realvoc.make_seed, uniform)."""
        g = self.d[gate] if gate else None; s = 0
        for m in (mods or self.order):
            t = self.ca(m) if ca is None else ca(m)
            if g is not None:
                t = t * g[m].float()
            s = s + up64(t)
        return s if raw else mmt(s)

    def qk(self, res=64):
        q, k = self.d["qk"][res]; return q.float(), k.float()

    def logits(self, res=64):
        k = ("L", res)
        if k not in self._H:
            q, kk = self.qk(res); self._H[k] = torch.bmm(q, kk.transpose(1, 2)) / math.sqrt(q.shape[-1])
        return self._H[k]

    def H(self, res=64, tau=1.0):
        k = (res, tau)
        if k not in self._H:
            self._H[k] = torch.softmax(self.logits(res) / tau, -1)
        return self._H[k]

    def V0(self, s, steps=2, tau=1.0):
        H = self.H(64, tau); x = s.reshape(1, -1).expand(H.shape[0], -1)
        for _ in range(steps):
            x = torch.bmm(H, x.unsqueeze(-1)).squeeze(-1)
        return x.mean(0)

    def rwr(self, s, tau=0.6, a=0.95, nit=60, H=None, headwise=True):
        H = self.H(64, tau) if H is None else H
        if H.dim() == 2:
            H = H[None]
        x = s.reshape(1, -1).expand(H.shape[0], -1).contiguous(); r = torch.zeros_like(x)
        for n in range(1, nit + 1):
            x = torch.bmm(H, x.unsqueeze(-1)).squeeze(-1); r += (a ** n) * x
        return r.mean(0)

    def counts(self, m, thr=THR):
        m = mmt(m.reshape(64, 64))
        u = F.interpolate(m[None, None], size=self.t.shape, mode="bilinear", align_corners=False)[0, 0]
        u = mmt(u).cpu().numpy() >= thr; v = self.valid
        return int((u & self.t & v).sum()), int((u & ~self.t & v).sum()), int((~u & self.t & v).sum()), \
            int((u & self.other & v).sum())

    score = counts


def load_set(s, limit=0, cols=COLS):
    X = [x for x in json.loads((W / s / "items.json").read_text()) if x["col"] in cols]
    X = [x for x in X if (W / s / "dump" / f"{x['id']}.pt").exists()]
    return X[:limit] if limit else X


class Board(B52):
    def line(self, a, ref):
        f = lambda t: f"{t[0]:+.3f}"
        fc = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
        sm, ns = (lambda x: x["area"] < SMALL), (lambda x: x["area"] >= SMALL)
        cols = "  ".join(f"{c[:3]} {f(self.delta(a, ref, lambda x, c=c: x['col'] == c))}" for c in COLS)
        return (f"{a:30s} {self.miou(a):.3f}  Δ {fc(self.delta(a, ref))}  sm {f(self.delta(a, ref, sm))}  "
                f"ns {f(self.delta(a, ref, ns))}  | {cols}")


def run(X, s, fns, ref="V0", progress=False):
    """fns: {name: f(item) -> 64 x 64 map}; returns a Board."""
    B = Board(X)
    with torch.no_grad():
        for i, x in enumerate(X):
            it = Item(x, s)
            for k, f in fns.items():
                B.add(k, x["id"], it.counts(f(it)))
            del it
            if progress and i % 50 == 0:
                print(i, flush=True)
    return B


def show(B, names, ref="V0"):
    for k in names:
        print(B.line(k, ref), flush=True)
