#!/bin/bash
# Run 93 smoke: every step on a few items, separate work dir (run 92 profiles read-only), both backbones.
set -eo pipefail
source /home/shafa/sg_comp/tmp/r52/env.sh
cd /home/shafa/sd-lora-attention-segmentation
export SD93_WORK=/home/shafa/sg_comp/jc_sd93_smoke SD93_OUT=runs/93_sd21_beat15/smoke
P="python scripts/jc_sd93.py"
$P items --smoke
for spec in sd21:50 sd15:100; do
  bb=${spec%%:*}; t=${spec##*:}
  $P dev --bb $bb --stage 1 --t $t
  $P score --bb $bb --stage 1 --workers 8
  $P select --bb $bb --stage 1 --boot 200
  $P pmean --bb $bb --smoke
  for s in 2 3 4 5 6; do
    if [ $s -le 3 ]; then $P fit --bb $bb --stage $s --smoke; fi
    $P dev --bb $bb --stage $s
    $P score --bb $bb --stage $s --workers 8
    $P select --bb $bb --stage $s --boot 200
  done
  for src in voc coco context gvoc; do $P eval --bb $bb --src $src --limit 3; done
  for st in "real voc" "real coco" "real context" "gen voc"; do
    set -- $st
    D166_WORK=$SD93_WORK/$bb/eval D166_GUIDED=R2 D166_CRF= python scripts/jc_d166.py score --dom $1 --set $2 --workers 4
  done
done
$P report --boot 200 --tag _smoke
echo SMOKE DONE
