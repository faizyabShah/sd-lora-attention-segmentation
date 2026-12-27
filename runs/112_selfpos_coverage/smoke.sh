#!/bin/bash
# Run 112 smoke: dev on a few items, score, select (forced adoption to exercise eval), eval 3 items of VOC and VOC-Sim, report.
cd /home/shafa/sd-lora-attention-segmentation
T='source /home/shafa/sg_comp/tmp/r52/env.sh'; P='python scripts/jc_sd112.py'; WK=/home/shafa/sg_comp/jc_sd112_smoke
E="export SD112_WORK=$WK SD112_OUT=runs/112_selfpos_coverage/smoke SD112_SMOKE_ADOPT=1"
B='for bb in sd21 sd15; do '$P' dev --bb $bb --shard 0 --num-shards 300 && '$P' score --bb $bb --workers 8 && '$P' select --bb $bb --boot 200'
B+=' && for s in voc gvoc; do '$P' eval --bb $bb --src $s --limit 3; done'
B+=' && D166_WORK='$WK'/$bb/eval D166_GUIDED=R2 D166_CRF= python scripts/jc_d166.py score --dom real --set voc --workers 8'
B+=' && D166_WORK='$WK'/$bb/eval D166_GUIDED=R2 D166_CRF= python scripts/jc_d166.py score --dom gen --set voc --workers 8; done'
sbatch --parsable -p gpu --gres=gpu:1 -c 8 --mem 40G -t 1:30:00 --exclude neumann,euclid -n 1 --chdir $PWD -J x12_smoke \
  -o /home/shafa/sg_comp/tmp/r112/x12_smoke_%j.log --wrap "$T && $E && $B && $P report --boot 200"
