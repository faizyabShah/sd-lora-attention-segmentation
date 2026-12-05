#!/bin/bash
# Run 89 full: stage 1 (development) always; stage 2 jobs start after it and exit at once unless stage 1 passed (PLAN rule).
set -e
L=/home/shafa/sg_comp/tmp/r89; T='source /home/shafa/sg_comp/tmp/r52/env.sh && cd /home/shafa/sd-lora-attention-segmentation'
V='export CO89_WORK=/home/shafa/sg_comp/jc_co89 D166_GUIDED=R2 D166_CRF='
G="-p gpu --gres=gpu:1 -c 4 --mem 48G -t 11:30:00 -x renyi"; C="-p cpu -c 16 --mem 64G -t 11:30:00"
D=$(sbatch --parsable $G -J r89-dump -o $L/dump.%j.log --wrap "$T && $V && python scripts/jc_co89.py dump --check")
F=$(sbatch --parsable -p cpu -c 4 --mem 32G -t 2:00:00 -d afterok:$D -J r89-fit -o $L/fit.%j.log --wrap "$T && $V && python scripts/jc_co89.py fit")
CD=""
for i in 0 1; do CD="$CD:$(sbatch --parsable $G -d afterok:$F -J r89-dev-$i -o $L/dev_$i.%j.log --wrap "$T && $V && python scripts/jc_co89.py capture-dev --shard $i --num-shards 2")"; done
R1=$(sbatch --parsable $C -d afterok$CD -J r89-rep-dev -o $L/rep_dev.%j.log --wrap "$T && $V && D166_WORK=\$CO89_WORK/dev python scripts/jc_d166.py score --dom gen --set coco --workers 16 && python scripts/jc_co89.py report-dev")
GATE='X=$(python -c "import json;d=json.load(open(\"$CO89_WORK/selected.json\"));print(d[\"arm\"] if d[\"pass\"] else \"\")") && if [ -z "$X" ]; then echo "stage 1 did not pass: stage 2 not run"; exit 0; fi'
CR=""
for spec in "voc 0 1" "coco 0 2" "coco 1 2"; do set -- $spec
  CR="$CR:$(sbatch --parsable $G -d afterok:$R1 -J r89-$1-$2 -o $L/conf_$1_$2.%j.log --wrap "$T && $V && $GATE && python scripts/jc_co89.py capture-real --set $1 --arm \$X --shard $2 --num-shards $3")"
done
R2=$(sbatch --parsable $C -d afterok$CR -J r89-report -o $L/report.%j.log --wrap "$T && $V && $GATE && for s in voc coco; do D166_WORK=\$CO89_WORK/conf python scripts/jc_d166.py score --dom real --set \$s --workers 16; done && python scripts/jc_co89.py report")
echo "dump $D fit $F dev$CD report-dev $R1 | stage 2$CR report $R2"
