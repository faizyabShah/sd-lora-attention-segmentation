#!/bin/bash
# Run 108 smoke: every stage on a few items (separate work dir), one GPU job.
cd /home/shafa/sd-lora-attention-segmentation
T='source /home/shafa/sg_comp/tmp/r52/env.sh'; L=/home/shafa/sg_comp/tmp/r108
E='export XL108_WORK=/home/shafa/sg_comp/jc_xl108_smoke XL108_OUT=runs/108_sdxl_lab/smoke'
P='python scripts/jc_xl108.py'; S='--shard 0 --num-shards 243'
SC() { echo "$P score --stage $1 --workers 8 && $P select --stage $1 --boot 200"; }
D166='D166_WORK=/home/shafa/sg_comp/jc_xl108_smoke/eval D166_GUIDED=R2 D166_CRF= python scripts/jc_d166.py score --workers 8'
CMD="$T && $E && $P items --smoke && $P hcap && $P hfit && $P dev --stage A $S && $(SC A) && $P prof --smoke && $P gfit --smoke && \
$P dev --stage B $S && $(SC B) && $P eval --src voc --limit 3 && $P eval --src gvoc --limit 2 && \
$D166 --dom real --set voc && $D166 --dom gen --set voc && $P report --boot 200"
sbatch --parsable -p gpu --gres=gpu:1 -c 8 --mem 64G -t 3:00:00 --exclude neumann,euclid -n 1 --chdir $PWD -J x8_smoke -o $L/x8_smoke_%j.log --wrap "$CMD"
