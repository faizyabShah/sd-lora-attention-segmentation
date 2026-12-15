#!/bin/bash
# Run 94 smoke: every step on a few items, separate work dir (runs 92 / 93 read-only), both backbones.
set -eo pipefail
source /home/shafa/sg_comp/tmp/r52/env.sh
cd /home/shafa/sd-lora-attention-segmentation
export SD94_WORK=/home/shafa/sg_comp/jc_sd94_smoke SD94_OUT=runs/94_sd21_gatefix/smoke
P="python scripts/jc_sd94.py"
$P items --smoke
for bb in sd21 sd15; do
  for t in 50 100 200; do $P fit --bb $bb --t $t --smoke; done
  for s in 1 2; do
    $P dev --bb $bb --stage $s --limit 6
    $P score --bb $bb --stage $s --workers 8
    $P select --bb $bb --stage $s --boot 200
  done
  for src in voc coco context gvoc gcoco; do $P eval --bb $bb --src $src --limit 3; done
  for st in "real voc" "real coco" "real context" "gen voc" "gen coco"; do
    set -- $st
    D166_WORK=$SD94_WORK/$bb/eval D166_GUIDED=R2 D166_CRF= python scripts/jc_d166.py score --dom $1 --set $2 --workers 4
  done
done
$P report --boot 200 --tag _smoke
echo SMOKE DONE
