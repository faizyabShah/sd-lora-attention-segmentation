#!/bin/bash
# Run 107 smoke: every stage on a few items (separate work dir), one GPU job.
cd /home/shafa/sd-lora-attention-segmentation
T='source /home/shafa/sg_comp/tmp/r52/env.sh'; L=/home/shafa/sg_comp/tmp/r107
E='export XL107_WORK=/home/shafa/sg_comp/jc_xl107_smoke XL107_OUT=runs/107_sdxl_match15/smoke'
P='python scripts/jc_xl107.py'; S='--shard 0 --num-shards 243'
SC() { echo "$P score --stage $1 --workers 8 && $P select --stage $1 --boot 200"; }
D166='D166_WORK=/home/shafa/sg_comp/jc_xl107_smoke/eval D166_GUIDED=R2 D166_CRF= python scripts/jc_d166.py score --workers 8'
CMD="$T && $E && $P dev --stage 1 $S && $(SC 1) && $P prof --smoke && $P fit --smoke && $P dev --stage 2 $S && $(SC 2) && \
$P dev --stage 3 $S && $(SC 3) && $P eval --src voc --limit 3 && $P eval --src gvoc --limit 2 && \
$D166 --dom real --set voc && $D166 --dom gen --set voc && $P report --boot 200"
sbatch --parsable -p gpu --gres=gpu:1 -c 8 --mem 64G -t 3:00:00 --exclude neumann,euclid -n 1 --chdir $PWD -J x7_smoke -o $L/x7_smoke_%j.log --wrap "$CMD"
