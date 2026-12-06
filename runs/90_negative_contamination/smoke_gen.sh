#!/bin/bash
# Run 90 Amendment 2 smoke: gen-pass on 2 images per set, limited gen-fit, 2 images per set through capture, scoring, report.
set -e
T='source /home/shafa/sg_comp/tmp/r52/env.sh'
S='export NEG90_WORK=/home/shafa/sg_comp/jc_neg90_smoke D166_WORK=/home/shafa/sg_comp/jc_neg90_smoke/gen D166_GUIDED=R2 D166_CRF='
L=/home/shafa/sg_comp/tmp/r90; P=scripts/jc_neg90.py
sbatch --parsable -p gpu --gres=gpu:1 -c 8 --mem 48G -t 2:00:00 -J r90-smokegen -o $L/smoke_gen.%j.log --chdir /home/shafa/sd-lora-attention-segmentation --wrap "$T && $S && \
for s in voc coco; do python $P gen-pass --set \$s --limit 2; done && python $P gen-fit --limit 6 --tag _smoke --workers 8 && \
for s in voc coco; do python $P capture-gen --set \$s --limit 2 --tag _smoke && python scripts/jc_d166.py score --dom gen --set \$s --workers 8; done && \
python $P report-gen --tag _smoke --boot 50"
