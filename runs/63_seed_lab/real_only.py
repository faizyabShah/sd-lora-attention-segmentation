import sys, json; sys.path.insert(0, "scripts")
from pathlib import Path
from lab59_lib import load_dev, Board
from lab54_lib import SMALL
R = {}
for f in Path("/home/shafa/sg_comp/tmp/r63").glob("lab10_real_*.json"): R.update(json.load(open(f)))
names = [k for k in next(iter(R.values())) if "|" in k]; B = Board([x for x in load_dev() if x["id"] in R])
for i, r in R.items():
    for k in names: B.add(k, i, tuple(r[k]))
for p in ("V0", "D1", "R2"):
    for s in ("base", "noSOT", "content", "contEOT", "pm", "pm-noSOT", "sqrt", "rank"):
        print(B.line(f"{s}|{p}", "base|V0"), flush=True)
