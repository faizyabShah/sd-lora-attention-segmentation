#!/usr/bin/env python3
"""Run 119: SD 2.1, SDXL and the plug-in table redone with the run 117 reference photos (corrected caption rules), same
code and settings as runs 94 / 107 / 115; only the reference photos change.

sd21-prof  (GPU) --shard --num-shards   run 92 profile pass + run 93 mean-query pass, SD 2.1 t200, new photos -> <REF>/sd21/t200/
sd21-fit   (GPU) --mods                 run 93 head p5q1F fits (the SD 2.1 gate's fits)                       -> <REF>/sd21/t200/fit/
sd21-eval  (GPU) --src --shard --num-shards  run 94 eval (new-n / new-g arms) with these fits                  -> <W21>/sd21/eval/
xl-prof    (GPU) --shard --num-shards   run 107 profile pass, new photos                                       -> <WXL>/prof/
xl-fit     (CPU/GPU) --mods             run 107 fits                                                           -> <WXL>/fit/
xl-eval    (GPU) --src --shard --num-shards  run 107 eval                                                       -> <WXL>/eval/
gate       (GPU) --src --shard --num-shards  run 115 gate dump with the run 118 fits (check vs run 118 ours|seed) -> <WG>/gate/
Scoring: jc_d166.py score (D166_WORK=<eval dir> D166_GUIDED=R2 D166_CRF=); plug-in methods: run 115's scripts with
LAB85_GATE=<WG> LAB85_W66=jc_d118.
"""
from __future__ import annotations

import argparse, os, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
CACHE = Path("/home/shafa/sg_comp")
REF = Path(os.environ.get("REF117_WORK", str(CACHE / "jc_ref117")))
W21 = Path(os.environ.get("BB119_SD21", str(CACHE / "jc_sd119")))
WXL = Path(os.environ.get("BB119_XL", str(CACHE / "jc_xl119")))
WG = Path(os.environ.get("BB119_GATE", str(CACHE / "jc_gate119")))


def _ref():
    import jc_sd92 as S92, jc_sd93 as S93
    S92.W90 = REF; S92.W = REF; S93.W = REF; S93.W92 = REF
    return S92, S93


def sd21_prof(a):
    import jc_sd92 as S92, jc_sd93 as S93
    _ref(); a.bb, a.t = "sd21", 200
    S92.prof(a); S93.pmean(a)


def sd21_fit(a):
    import jc_ref117 as R17
    a.bb, a.t = "sd21", 200; R17.fit(a)


def _sd21_setup():
    import jc_sd94 as S4
    _ref()
    S4.W = W21; d = W21 / "sd21" / "t200"; d.mkdir(parents=True, exist_ok=True)
    if not (W21 / "sd21" / "choice2.json").exists():
        shutil.copy(CACHE / "jc_sd94/sd21/choice2.json", W21 / "sd21/choice2.json")
    if not (d / "fit").exists():                                   # run 94's whitened / logistic files (unused by the arm);
        os.symlink(CACHE / "jc_sd94/sd21/t200/fit", d / "fit")     # the head MK4 used by the arm comes from <REF> (run 93 path)
    return S4


def sd21_eval(a):
    S4 = _sd21_setup(); a.bb = "sd21"; S4.eval_(a)


def _xl():
    import jc_xl107 as X
    _ref(); X.W = WXL; WXL.mkdir(parents=True, exist_ok=True)
    for f in ("choice1.json", "choice2.json", "choice3.json"):
        if not (WXL / f).exists():
            shutil.copy(CACHE / "jc_xl107" / f, WXL / f)
    return X


def xl_prof(a):
    _xl().prof(a)


def xl_fit(a):
    _xl().fit(a)


def xl_eval(a):
    _xl().eval_(a)


def gate(a):
    import jc_d118  # noqa: F401  (redirects run 114's code to the run 117 photos and run 118's captures)
    import jc_gate115 as G
    G.W = WG; G.gate(a)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("sd21-prof", "sd21-fit", "sd21-eval", "xl-prof", "xl-fit", "xl-eval", "gate"):
        p = sp.add_parser(c); p.add_argument("--src", default="voc"); p.add_argument("--shard", type=int, default=0)
        p.add_argument("--num-shards", type=int, default=1); p.add_argument("--limit", type=int, default=0)
        p.add_argument("--smoke", action="store_true"); p.add_argument("--mods", default=""); p.add_argument("--t", type=int, default=0)
        p.add_argument("--bb", default="sd21"); p.add_argument("--stage", type=int, default=0)
    a = ap.parse_args()
    {"sd21-prof": sd21_prof, "sd21-fit": sd21_fit, "sd21-eval": sd21_eval, "xl-prof": xl_prof, "xl-fit": xl_fit,
     "xl-eval": xl_eval, "gate": gate}[a.cmd](a)
