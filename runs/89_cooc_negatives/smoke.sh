#!/bin/bash
set -e
cd /home/shafa/sd-lora-attention-segmentation
source /home/shafa/sg_comp/tmp/r52/env.sh
export CO89_WORK=/home/shafa/sg_comp/jc_co89_smoke D166_GUIDED=R2 D166_CRF=
python scripts/jc_co89.py dump --classes bicycle,motorbike --check
python scripts/jc_co89.py fit
python - <<'PY'
import json; f='/home/shafa/sg_comp/jc_co89_smoke/dev_items.json'; X=json.load(open(f))
X=[x for x in X if x['cls'] in ('bicycle','motorbike')][:3]+[x for x in X if x['cls']=='person'][:1]; json.dump(X,open(f,'w')); print([x['id'] for x in X])
PY
python scripts/jc_co89.py capture-dev
D166_WORK=$CO89_WORK/dev python scripts/jc_d166.py score --dom gen --set coco --workers 2
python scripts/jc_co89.py report-dev --tag _smoke --boot 50
cp $CO89_WORK/selected_smoke.json $CO89_WORK/selected.json
for s in voc coco; do python scripts/jc_co89.py capture-real --set $s --arm A3 --limit 2; D166_WORK=$CO89_WORK/conf python scripts/jc_d166.py score --dom real --set $s --workers 2; done
python scripts/jc_co89.py report --tag _smoke --boot 50
