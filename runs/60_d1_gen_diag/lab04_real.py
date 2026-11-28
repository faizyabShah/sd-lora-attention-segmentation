"""Run 60 lab 04 (development, in-sample): same temperature grid and graph entropies on run 59's real dev photos."""
import sys, json, math; sys.path.insert(0, "scripts")
import torch
from lab59_lib import *
TAUS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2)
X = load_dev(); out = []
with torch.no_grad():
    for i, x in enumerate(X):
        it = item(x); s = it.seed(); r = {"id": x["id"], "set": x["_set"], "C": {}, "H": {}}
        for tau in TAUS:
            G = graph(it, tau=tau); r["H"][tau] = float(-(G * (G + 1e-12).log()).sum(-1).mean() / math.log(4096))
            r["C"][tau] = [int(c) for c in it.counts(walk(G, s))]; del G
        out.append(r); del it; torch.cuda.empty_cache()
        if i % 100 == 0: print(i, flush=True)
Path("/home/shafa/sg_comp/tmp/r60/lab04_real.json").write_text(json.dumps(out))
