#!/bin/bash
# Run 90 Amendment 1 smoke: all-word pass on 2+2 photos, F refit, 2 items per set through capture, scoring and report.
set -e
T='source /home/shafa/sg_comp/tmp/r52/env.sh'
S='export NEG90_WORK=/home/shafa/sg_comp/jc_neg90_smoke D166_WORK=/home/shafa/sg_comp/jc_neg90_smoke/conf D166_GUIDED=R2 D166_CRF='
L=/home/shafa/sg_comp/tmp/r90; P=scripts/jc_neg90.py
sbatch --parsable -p gpu --gres=gpu:1 -c 8 --mem 48G -t 2:00:00 -J r90-smokeconf -o $L/smoke_conf.%j.log --wrap "$T && $S && \
python $P pass --all --limit 2 && python $P fit-all --limit 2 --tag _smoke && \
for s in context voc coco; do python $P capture-real --set \$s --limit 2 --tag _smoke && python scripts/jc_d166.py score --dom real --set \$s --workers 8; done && \
python $P report-conf --tag _smoke --boot 50"
