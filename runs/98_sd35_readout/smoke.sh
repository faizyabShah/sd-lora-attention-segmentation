#!/bin/bash
# Run 98 smoke: every step on a few items, separate work dir.
set -eo pipefail
source /home/shafa/sg_comp/tmp/r52/env.sh
cd /home/shafa/sd-lora-attention-segmentation
export SD35_WORK=/home/shafa/sg_comp/jc_sd98_smoke SD35_OUT=runs/98_sd35_readout/smoke
P="python scripts/jc_sd98.py"
nvidia-smi --query-gpu=name,memory.total --format=csv
$P emb
$P check
$P dev --stage 1 --limit 4; $P score --stage 1 --workers 8; $P select --stage 1 --boot 200
for src in voc coco context gvoc gcoco; do $P eval --src $src --limit 3; done
for st in "real voc" "real coco" "real context" "gen voc" "gen coco"; do
  set -- $st
  D166_WORK=$SD35_WORK/eval D166_GUIDED=R2 D166_CRF= python scripts/jc_d166.py score --dom $1 --set $2 --workers 4
done
$P report --boot 200 --tag _smoke
echo SMOKE DONE
