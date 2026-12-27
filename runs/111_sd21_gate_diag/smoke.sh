#!/bin/bash
cd /home/shafa/sd-lora-attention-segmentation
T='source /home/shafa/sg_comp/tmp/r52/env.sh'; P='python scripts/jc_sd111.py'
E='export SD111_WORK=/home/shafa/sg_comp/jc_sd111_smoke SD111_OUT=runs/111_sd21_gate_diag/smoke'
sbatch --parsable -p gpu --gres=gpu:1 -c 8 --mem 40G -t 1:00:00 --exclude neumann,euclid -n 1 --chdir $PWD -J x11_smoke \
  -o /home/shafa/sg_comp/tmp/r111/x11_smoke_%j.log --wrap "$T && $E && for bb in sd21 sd15; do $P dev --bb \$bb --shard 0 --num-shards 300 && $P score --bb \$bb --workers 8; done && $P report --boot 200"
