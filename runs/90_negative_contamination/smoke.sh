#!/bin/bash
# Run 90 smoke: jobs, pass on 2+2 photos, measure, fit, Context train items, capture of 4 items, score, report.
set -e
T='source /home/shafa/sg_comp/tmp/r52/env.sh'
S='export NEG90_WORK=/home/shafa/sg_comp/jc_neg90_smoke D166_WORK=/home/shafa/sg_comp/jc_neg90_smoke/dev D166_GUIDED=R2 D166_CRF='
L=/home/shafa/sg_comp/tmp/r90
sbatch --parsable -p gpu --gres=gpu:1 -c 8 --mem 48G -t 2:00:00 -J r90-smoke -o $L/smoke.%j.log --wrap "$T && $S && \
python scripts/jc_neg90.py pass --limit 2 && \
python scripts/jc_neg90.py measure --limit 2 --tag _smoke && python scripts/jc_neg90.py fit --limit 2 --tag _smoke && \
python scripts/jc_neg90.py items && python scripts/jc_neg90.py capture --limit 4 --fit-tag _smoke && \
python scripts/jc_neg90.py score --workers 8 && python scripts/jc_neg90.py report --fit-tag _smoke --tag _smoke --boot 50"
