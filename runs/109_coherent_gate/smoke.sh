#!/bin/bash
# Run 109 smoke: every stage on a few items per backbone (separate work dir), one GPU job.
cd /home/shafa/sd-lora-attention-segmentation
T='source /home/shafa/sg_comp/tmp/r52/env.sh'; L=/home/shafa/sg_comp/tmp/r109
E='export X109_WORK=/home/shafa/sg_comp/jc_x109_smoke X109_OUT=runs/109_coherent_gate/smoke'
P='python scripts/jc_x109.py'; S='--shard 0 --num-shards 365'
CMD="$T && $E"
for bb in sd21 sd15 sdxl; do
  D166="D166_WORK=/home/shafa/sg_comp/jc_x109_smoke/$bb/eval D166_GUIDED=R2 D166_CRF= python scripts/jc_d166.py score --workers 8"
  CMD="$CMD && $P dev --bb $bb $S && $P score --bb $bb --workers 8 && $P select --bb $bb --boot 200 && \
$P eval --bb $bb --src voc --limit 3 && $P eval --bb $bb --src gvoc --limit 2 && \
if [ -d /home/shafa/sg_comp/jc_x109_smoke/$bb/eval/cap_real_voc ]; then $D166 --dom real --set voc && $D166 --dom gen --set voc; fi"
done
CMD="$CMD && $P report --boot 200"
sbatch --parsable -p gpu --gres=gpu:1 -c 8 --mem 96G -t 3:00:00 --exclude neumann,euclid -n 1 --chdir $PWD -J x9_smoke -o $L/x9_smoke_%j.log --wrap "$CMD"
