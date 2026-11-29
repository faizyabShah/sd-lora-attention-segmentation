"""Run 59 lab helpers (runs/59_lab_walk/PREREG.md): development = run 54-56 dev + conf + conf2; reference D1."""
from __future__ import annotations

import math, os, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab54_lib import Item, Board, load_set, mmt, up64, SMALL, COLS, DEV  # noqa: E402,F401

DEVSETS = tuple(os.environ.get("LAB_SETS", "dev,conf,conf2").split(","))   # run 68: env override for conf4
UP = [f"up_blocks.3.attentions.{i}.transformer_blocks.0.attn1" for i in range(3)]


def load_dev(limit=0):
    X = []
    for s in DEVSETS:
        for x in load_set(s):
            x = dict(x); x["_set"] = s; X.append(x)
    return X[:limit] if limit else X


def item(x):
    return Item(x, x["_set"])


def att(it, m, tau=1.0, kind="qk"):
    q, k = (t.float() for t in it.d["pair"][m])
    if kind == "qq":
        k = q
    elif kind == "kk":
        q = k
    return torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (tau * math.sqrt(q.shape[-1])), -1)


def graph(it, tau=0.6, mods=UP, kind="qk"):
    G = 0
    for m in mods:
        G = G + att(it, m, tau, kind)
    return G / len(mods)


def walk(G, s, a=0.9, nit=60, T=False):
    """head-wise sum_{n=1..nit} a^n G^n s (or (G^T)^n), head mean. s [4096] or [B, 4096] -> same leading shape."""
    one = s.dim() == 1
    S = s.reshape(-1, 4096).float()
    H = G.transpose(1, 2) if T else G
    x = S.T[None].expand(H.shape[0], -1, -1).contiguous(); r = torch.zeros_like(x)
    for n in range(1, nit + 1):
        x = torch.bmm(H, x); r += (a ** n) * x
    r = r.mean(0).T
    return r[0] if one else r


def d1(it, s, G=None):
    return walk(graph(it) if G is None else G, s)


def pr(B, name, sub=None):
    """pooled precision, recall and share of false-positive pixels on other labelled classes."""
    tp = fp = fn = ot = 0
    for i, c in B.r[name].items():
        if sub is None or sub(B.X[i]):
            tp += c[0]; fp += c[1]; fn += c[2]; ot += c[3]
    return tp / max(tp + fp, 1), tp / max(tp + fn, 1), ot / max(fp, 1)
