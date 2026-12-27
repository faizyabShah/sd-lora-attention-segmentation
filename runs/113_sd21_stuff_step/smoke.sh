#!/bin/bash
cd /home/shafa/sd-lora-attention-segmentation
T='source /home/shafa/sg_comp/tmp/r52/env.sh'; P='python scripts/jc_sd113.py'; WK=/home/shafa/sg_comp/jc_sd113_smoke
E="export SD113_WORK=$WK SD113_OUT=runs/113_sd21_stuff_step/smoke"
B="for s in context gvoc; do $P eval --src \$s --limit 6 --num-shards 500; done"
B+=" && D166_WORK=$WK/eval D166_GUIDED=R2 D166_CRF= python scripts/jc_d166.py score --dom real --set context --workers 8"
B+=" && D166_WORK=$WK/eval D166_GUIDED=R2 D166_CRF= python scripts/jc_d166.py score --dom gen --set voc --workers 8"
sbatch --parsable -p gpu --gres=gpu:1 -c 8 --mem 40G -t 1:00:00 --exclude neumann,euclid -n 1 --chdir $PWD -J x13_smoke \
  -o /home/shafa/sg_comp/tmp/r113/x13_smoke_%j.log --wrap "$T && $E && $B && $P report --boot 200"
