#!/bin/bash
# Run 110 smoke: every stage on a few items (separate work dir), one GPU job. Numbers are plumbing only.
cd /home/shafa/sd-lora-attention-segmentation
T='source /home/shafa/sg_comp/tmp/r52/env.sh'; L=/home/shafa/sg_comp/tmp/r110; SW=/home/shafa/sg_comp/jc_sd110_smoke
E="export SD110_WORK=$SW SD110_OUT=runs/110_sd21_feature_gate/smoke SD110_SMOKE_ADOPT=1"
P='python scripts/jc_sd110.py'
D166="D166_WORK=$SW/eval D166_GUIDED=R2 D166_CRF= python scripts/jc_d166.py score --workers 8"
CMD="$T && $E && $P prof --limit 80 && $P fit --limit 80 && $P dev --shard 0 --num-shards 365 && $P score --workers 8 && \
$P select --boot 200 && $P eval --src voc --limit 3 && $P eval --src gvoc --limit 2 && \
$D166 --dom real --set voc && $D166 --dom gen --set voc && $P report --boot 200"
sbatch --parsable -p gpu --gres=gpu:1 -c 8 --mem 96G -t 3:00:00 --exclude neumann,euclid -n 1 --chdir $PWD -J x10_smoke -o $L/x10_smoke_%j.log --wrap "$CMD"
