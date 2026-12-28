#!/usr/bin/env python3
"""Paper 2 figures (env lab1: matplotlib) from scripts/paper2_data.py outputs in /home/shafa/sg_comp/paper2fig.

sheet      contact sheets of the candidate examples (for choosing; not in the paper)
figs       paper2/figures/*.pdf: teaser, qualitative, lowres, openvocab, threshold, gallery
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm

ROOT = Path(__file__).resolve().parents[1]
D = Path("/home/shafa/sg_comp/paper2fig"); FIG = ROOT / "paper2/figures"
VOC20 = {"aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow", "dining table", "dog", "horse",
         "motorbike", "person", "potted plant", "sheep", "sofa", "train", "tv"}
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.5, "pdf.fonttype": 42,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5})
TW = 4.8   # LNCS text width in inches (122 mm)
C_OURS, C_NONE, C_GT = "#1f5fa8", "#c0504d", "#2e8b57"


def ex(k):
    z = np.load(D / "ex" / f"{k}.npz"); return {n: z[n] for n in z.files}


def crop(e, side=None):
    """Centre square crop of every image-sized array (keeps the object box inside)."""
    H, W = e["rgb"].shape[:2]; s = min(H, W)
    ys, xs = np.nonzero(e["truth"]); cy = int(np.clip(ys.mean() if len(ys) else H / 2, s / 2, H - s / 2)); cx = int(np.clip(xs.mean() if len(xs) else W / 2, s / 2, W - s / 2))
    y0, x0 = cy - s // 2, cx - s // 2
    return {k: (v[y0:y0 + s, x0:x0 + s] if isinstance(v, np.ndarray) and v.ndim >= 2 and v.shape[:2] == (H, W) else v) for k, v in e.items()}


def overlay(rgb, m, color, a=0.55):
    out = rgb.astype(np.float32) / 255; c = np.array(matplotlib.colors.to_rgb(color))
    if m is not None:
        out[m] = (1 - a) * out[m] + a * c
    return out


def heat(rgb, h, a=0.6):
    g = rgb.astype(np.float32).mean(-1, keepdims=True) / 255; g = np.repeat(g, 3, -1) * 0.5 + 0.25
    return (1 - a) * g + a * cm.inferno(np.clip(h.astype(np.float32), 0, 1))[..., :3]


def iou(m, e):
    v = e["valid"]; t = e["truth"]; m = m & v; return (m & t).sum() / max((m | t).sum(), 1)


def show(ax, img, title=None, sub=None):
    ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.3)
    if title:
        ax.set_title(title, fontsize=7, pad=2)
    if sub is not None:
        ax.text(0.97, 0.03, sub, transform=ax.transAxes, ha="right", va="bottom", fontsize=6, color="white",
                bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.6))


# ---------------------------------------------------------------- contact sheets
def sheet(a):
    sel = json.loads((D / "sel.json").read_text()); out = D / "sheets"; out.mkdir(exist_ok=True)
    for g, d in sel.items():
        for t, rows in d.items():
            if not rows:
                continue
            f, axs = plt.subplots(len(rows), 7, figsize=(10, 1.5 * len(rows)))
            axs = np.atleast_2d(axs)
            for i, r in enumerate(rows):
                e = crop(ex(r["id"]))
                cols = [(e["rgb"], f"{r['id']} {r['cls']}"), (overlay(e["rgb"], e["truth"], C_GT), "GT"),
                        (heat(e["rgb"], e["u-_seed"]), "seed none"), (heat(e["rgb"], e["ours_seed"]), "seed ours"),
                        (overlay(e["rgb"], e["ours_R2_mask"], C_OURS), f"ours {r['ours|R2|g']:.2f}"),
                        (overlay(e["rgb"], e.get("nerve_mask"), "orange"), f"nerve {r['nerve']:.2f}"),
                        (overlay(e["rgb"], e.get("iseg_mask"), "purple"), f"iseg {r['iseg']:.2f}")]
                for j, (im, ti) in enumerate(cols):
                    show(axs[i, j], im, ti)
            f.tight_layout(); f.savefig(out / f"{g}_{t}.png", dpi=60); plt.close(f)
            print(out / f"{g}_{t}.png")


# ---------------------------------------------------------------- paper figures
def teaser(ids):
    rows = [crop(ex(k)) for k in ids]
    f, axs = plt.subplots(len(rows), 5, figsize=(TW, TW / 5 * len(rows) + 0.25), gridspec_kw={"wspace": 0.03, "hspace": 0.05})
    heads = ["Photo, class word", "Cross-attention", "After the gate", "Ours", "Ground truth"]
    for i, e in enumerate(rows):
        word = str(e["cls"])
        cols = [(e["rgb"] / 255, None), (heat(e["rgb"], e["u-_seed"]), None), (heat(e["rgb"], e["ours_seed"]), None),
                (overlay(e["rgb"], e["ours_R2_mask"], C_OURS), f"{100 * iou(e['ours_R2_mask'], e):.0f}"),
                (overlay(e["rgb"], e["truth"], C_GT), None)]
        for j, (im, sub) in enumerate(cols):
            show(axs[i, j], im, heads[j] if i == 0 else None, sub)
        axs[i, 0].text(0.03, 0.97, f"“{word}”", transform=axs[i, 0].transAxes, ha="left", va="top", fontsize=7,
                       color="black", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    f.savefig(FIG / "teaser.pdf", bbox_inches="tight", pad_inches=0.01); plt.close(f)


def qualitative(ids, name, with_seed=False):
    rows = [crop(ex(k)) for k in ids]
    heads = ["Photo", "Ground truth", "NERVE", "iSeg", "No gate", "Ours"]
    f, axs = plt.subplots(len(rows), len(heads), figsize=(TW, TW / len(heads) * len(rows) + 0.2), gridspec_kw={"wspace": 0.03, "hspace": 0.05})
    for i, e in enumerate(rows):
        nm = lambda k: e.get(k)
        cols = [(e["rgb"] / 255, None), (overlay(e["rgb"], e["truth"], C_GT), None),
                (overlay(e["rgb"], nm("nerve_mask"), "#e08a1e"), f"{100 * iou(nm('nerve_mask'), e):.0f}" if nm("nerve_mask") is not None else "--"),
                (overlay(e["rgb"], nm("iseg_mask"), "#8a4fbf"), f"{100 * iou(nm('iseg_mask'), e):.0f}" if nm("iseg_mask") is not None else "--"),
                (overlay(e["rgb"], e["u-_R2_mask"], C_NONE), f"{100 * iou(e['u-_R2_mask'], e):.0f}"),
                (overlay(e["rgb"], e["ours_R2_mask"], C_OURS), f"{100 * iou(e['ours_R2_mask'], e):.0f}")]
        for j, (im, sub) in enumerate(cols):
            show(axs[i, j], im, heads[j] if i == 0 else None, sub)
        axs[i, 0].text(0.03, 0.97, f"“{e['cls']}”", transform=axs[i, 0].transAxes, ha="left", va="top", fontsize=6.5,
                       bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    f.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.01); plt.close(f)


def lowres():
    # runs/39 (development analysis on PASCAL VOC train): AUROC object vs far background of each module's own gate.
    mods = ["d0.0", "d0.1", "d2.0", "d2.1", "mid", "u1.0", "u1.1", "u1.2", "u3.0", "u3.1", "u3.2"]
    res = [64, 64, 16, 16, 8, 16, 16, 16, 64, 64, 64]
    auc = [0.587, 0.480, 0.783, 0.850, 0.951, 0.950, 0.928, 0.918, 0.488, 0.494, 0.434]
    lo = [0.578, 0.475, 0.774, 0.843, 0.944, 0.945, 0.922, 0.913, 0.482, 0.488, 0.429]
    hi = [0.595, 0.485, 0.791, 0.859, 0.956, 0.955, 0.935, 0.923, 0.494, 0.500, 0.439]
    f, ax = plt.subplots(figsize=(TW, 1.55))
    col = ["#9aa5b1" if r == 64 else C_OURS for r in res]
    x = np.arange(len(mods))
    ax.bar(x, auc, color=col, width=0.7, yerr=[np.array(auc) - lo, np.array(hi) - auc], error_kw={"elinewidth": 0.5, "capsize": 1})
    ax.axhline(0.965, color=C_OURS, lw=0.8, ls="--"); ax.text(10.45, 0.975, "consensus of low-res. gates 0.97", ha="right", va="bottom", fontsize=6, color=C_OURS)
    ax.axhline(0.5, color="black", lw=0.5, ls=":"); ax.text(10.45, 0.51, "chance", ha="right", va="bottom", fontsize=6)
    ax.set_xticks(x); ax.set_xticklabels([f"{m}\n{r}×{r}" for m, r in zip(mods, res)], fontsize=5.5)
    ax.set_ylim(0.35, 1.05); ax.set_ylabel("AUROC (object vs.\nfar background)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    f.savefig(FIG / "gate_resolution.pdf", bbox_inches="tight", pad_inches=0.01); plt.close(f)


def openvocab():
    T = json.loads((D / "tables.json").read_text())["gain74"]
    none = T["u-|R2|g"]; cls = sorted(none)
    g = {k: np.array([T[k][c] - none[c] for c in cls]) for k in ("L5|R2|g", "L20|R2|g", "L100|R2|g")}
    o = np.argsort(-g["L20|R2|g"]); seen = np.array([c in VOC20 for c in cls])[o]
    f, ax = plt.subplots(figsize=(TW, 1.75)); x = np.arange(len(cls))
    ax.bar(x, 100 * g["L20|R2|g"][o], color=np.where(seen, C_OURS, "#9aa5b1"), width=0.8)
    ax.scatter(x, 100 * g["L5|R2|g"][o], s=2.5, marker="v", color="black", lw=0, label="5 photos", zorder=3)
    ax.scatter(x, 100 * g["L100|R2|g"][o], s=2.5, marker="^", color="#d17a00", lw=0, label="100 photos", zorder=3)
    ax.axhline(0, color="black", lw=0.4)
    ax.set_xticks(x); ax.set_xticklabels(np.array(cls)[o], rotation=90, fontsize=4.2)
    ax.set_ylabel("IoU gain over\nno gate (points)"); ax.set_xlim(-0.8, len(cls) - 0.2)
    from matplotlib.patches import Patch
    h = [Patch(color=C_OURS, label="20 VOC classes (20 photos)"), Patch(color="#9aa5b1", label="60 other classes (20 photos)")]
    hs, ls = ax.get_legend_handles_labels()
    ax.legend(handles=h + hs, fontsize=5.5, frameon=False, loc="upper right", ncol=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    f.savefig(FIG / "openvocab_classes.pdf", bbox_inches="tight", pad_inches=0.01); plt.close(f)


def threshold():
    T = json.loads((D / "tables.json").read_text()); thr = np.array(T["thr"])
    f, axs = plt.subplots(1, 3, figsize=(TW, 1.45), sharey=False)
    for ax, (k, ti) in zip(axs, [("curve_voc_all", "PASCAL VOC val"), ("curve_coco_voc", "COCO, 20 VOC classes"), ("curve_coco_held30", "COCO, 30 held-out classes")]):
        c = T[k]
        ax.plot(thr, 100 * np.array(c["ours|R2|g"]), color=C_OURS, lw=1, label="ours")
        ax.plot(thr, 100 * np.array(c["u-|R2|g"]), color=C_NONE, lw=1, label="no gate")
        ax.axvline(0.55, color="black", lw=0.5, ls=":")
        ax.set_title(ti, fontsize=7, pad=2); ax.set_xlabel("threshold")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].set_ylabel("mIoU (%)"); axs[0].legend(fontsize=6, frameon=False)
    f.tight_layout(pad=0.2); f.savefig(FIG / "threshold.pdf", bbox_inches="tight", pad_inches=0.01); plt.close(f)


def figs(a):
    FIG.mkdir(parents=True, exist_ok=True); P = json.loads(a.pick)
    teaser(P["teaser"]); qualitative(P["qual"], "qualitative"); qualitative(P["gallery"], "supp_gallery"); qualitative(P["fail"], "supp_failures")
    lowres(); openvocab(); threshold(); print("figures written", flush=True)


def thumbs(a):
    """PNG thumbnails for the TikZ method figure (one example)."""
    e = crop(ex(a.id)); out = FIG / "method"; out.mkdir(parents=True, exist_ok=True)
    for nm, im in (("photo", e["rgb"] / 255), ("seed", heat(e["rgb"], e["u-_seed"])), ("gated", heat(e["rgb"], e["ours_seed"])),
                   ("walk", heat(e["rgb"], e["ours_R2"])), ("mask", overlay(e["rgb"], e["ours_R2_mask"], C_OURS))):
        plt.imsave(out / f"{nm}.png", np.clip(im, 0, 1)[::2, ::2])
    print("thumbs", a.id, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("sheet"); p = sp.add_parser("figs"); p.add_argument("--pick", required=True)
    p = sp.add_parser("thumbs"); p.add_argument("--id", required=True)
    a = ap.parse_args(); {"sheet": sheet, "figs": figs, "thumbs": thumbs}[a.cmd](a)
