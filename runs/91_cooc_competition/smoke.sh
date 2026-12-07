#!/bin/bash
# Run 91 smoke: full cooc, limited C3 fit (40 photos), 8 development items through capture, scoring and report.
set -e
T='source /home/shafa/sg_comp/tmp/r52/env.sh'
S='export CO91_WORK=/home/shafa/sg_comp/jc_co91_smoke D166_WORK=/home/shafa/sg_comp/jc_co91_smoke/dev D166_GUIDED=R2 D166_CRF='
L=/home/shafa/sg_comp/tmp/r91; P=scripts/jc_cooc91.py
sbatch --parsable -p gpu --gres=gpu:1 -c 8 --mem 48G -t 2:00:00 -J r91-smoke -o $L/smoke.%j.log --chdir /home/shafa/sd-lora-attention-segmentation --wrap "$T && $S && \
python $P cooc && python $P fit --limit 40 --tag _smoke && python $P capture --limit 8 --fit-tag _smoke && \
python $P score --limit 8 --workers 8 && python $P report --tag _smoke --boot 50"
