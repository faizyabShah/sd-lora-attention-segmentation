#!/bin/bash
# Run 92 smoke: every step on a few items, separate work dir, both backbones at their incumbent t.
set -eo pipefail
source /home/shafa/sg_comp/tmp/r52/env.sh
export SD92_WORK=/home/shafa/sg_comp/jc_sd92_smoke SD92_OUT=runs/92_sd21_settings/smoke
P="python scripts/jc_sd92.py"
$P items --smoke
for spec in sd21:50 sd15:100; do
  bb=${spec%%:*}; t=${spec##*:}
  $P prof --bb $bb --t $t --smoke
  $P fit --bb $bb --t $t --smoke --cfgs base
  $P dev --bb $bb --stage 1 --t $t
  $P score --bb $bb --stage 1 --workers 4
  $P select --bb $bb --stage 1 --boot 200
  $P fit --bb $bb --smoke --cfgs all
  for s in 2 3; do
    $P dev --bb $bb --stage $s
    $P score --bb $bb --stage $s --workers 4
    $P select --bb $bb --stage $s --boot 200
  done
  for src in voc context gvoc; do $P eval --bb $bb --src $src --limit 3; done
  for st in "real voc" "real context" "gen voc"; do
    set -- $st
    D166_WORK=$SD92_WORK/$bb/eval D166_GUIDED=R2 D166_CRF= python scripts/jc_d166.py score --dom $1 --set $2 --workers 4
  done
done
$P report --boot 200 --tag _smoke
echo SMOKE DONE
