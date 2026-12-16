#!/bin/bash
# Run 96 smoke: every step on a few items, separate work dir.
set -eo pipefail
source /home/shafa/sg_comp/tmp/r52/env.sh
cd /home/shafa/sd-lora-attention-segmentation
export SD35_WORK=/home/shafa/sg_comp/jc_sd96_smoke SD35_OUT=runs/96_sd35_b9/smoke SD35_NEGCAP=50
P="python scripts/jc_sd96.py"
nvidia-smi --query-gpu=name,memory.total --format=csv
$P emb
for s in 1 2; do $P dev --stage $s --limit 4; $P score --stage $s --workers 8; $P select --stage $s --boot 200; done
$P prof --smoke --limit 8
$P fit --smoke
for s in 3 4; do $P dev --stage $s --limit 4; $P score --stage $s --workers 8; $P select --stage $s --boot 200; done
for src in voc coco context gvoc gcoco; do $P eval --src $src --limit 3; done
for st in "real voc" "real coco" "real context" "gen voc" "gen coco"; do
  set -- $st
  D166_WORK=$SD35_WORK/eval D166_GUIDED=R2 D166_CRF= python scripts/jc_d166.py score --dom $1 --set $2 --workers 4
done
$P report --boot 200 --tag _smoke
du -sh $SD35_WORK/prof
echo SMOKE DONE
