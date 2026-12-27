#!/bin/bash
# run 114 smoke (plumbing only): small dumps, smoke fits, 3 items per set, score, report
cd /home/shafa/sd-lora-attention-segmentation
E='source /home/shafa/sg_comp/tmp/r52/env.sh && export D114_WORK=/home/shafa/sg_comp/jc_d114_smoke D114_OUT=runs/114_paper2_tables/smoke'
P='python scripts/jc_d114.py'; WK=/home/shafa/sg_comp/jc_d114_smoke; SC="D166_WORK=$WK D166_GUIDED=V0,R2 D166_CRF=V0,R2 D166_CRF_SEEDS=ours"
B="$P ctxdump --limit 40 && $P prof100 --limit 30 && $P fit --smoke"
B+=" && for s in voc coco gvoc gcoco; do $P eval --src \$s --limit 3 --num-shards 300; done"
B+=" && for d in real:voc real:coco gen:voc gen:coco; do $SC python scripts/jc_d166.py score --dom \${d%%:*} --set \${d##*:} --workers 8; done && $P report --boot 200"
sbatch --parsable -p gpu --gres=gpu:1 -w renyi -c 8 --mem 60G -t 2:00:00 -n 1 --chdir $PWD -J x14_smoke -o /home/shafa/sg_comp/tmp/r114/x14_smoke_%j.log --wrap "$E && $B"
