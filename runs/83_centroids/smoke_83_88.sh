#!/bin/bash
# Smoke tests for runs 83-88 (separate *_smoke work dirs; full refit of run 83 into the real dir).
set -e
L=/home/shafa/sg_comp/tmp/r83
T='source /home/shafa/sg_comp/tmp/r52/env.sh'
E='source ~/.bashrc && export BRACE_CACHE_DIR=/home/shafa/sg_comp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 && cd /home/shafa/sd-lora-attention-segmentation'
G="-p gpu --gres=gpu:1 -c 4 --mem 48G -t 2:00:00"
SC='export D166_GUIDED=R2 D166_CRF='
# run 83: full refit (CPU, real dir), then smoke capture
R=$(sbatch --parsable -p cpu -c 16 --mem 64G -t 4:00:00 -J r83-refit -o $L/refit.%j.log --wrap "$T && export D166_WORK=/home/shafa/sg_comp/jc_d183 && python scripts/jc_d183.py refit --workers 16")
S83=$(sbatch --parsable $G -d afterok:$R -J r83-smoke -o $L/smoke83.%j.log --wrap "$T && export D166_WORK=/home/shafa/sg_comp/jc_d183_smoke && $SC && for s in voc coco; do python scripts/jc_d183.py capture-real --set \$s --limit 2 && python scripts/jc_d166.py score --dom real --set \$s --workers 2; done && python scripts/jc_d183.py report --tag _smoke --boot 50")
# run 84
S84=$(sbatch --parsable $G -J r84-smoke -o $L/smoke84.%j.log --wrap "$T && export D166_WORK=/home/shafa/sg_comp/jc_d184_smoke && $SC && for s in voc coco; do python scripts/jc_d184.py capture-real --set \$s --limit 2 && python scripts/jc_d166.py score --dom real --set \$s --workers 2 && python scripts/jc_d184.py analyze --set \$s --workers 2; done && python scripts/jc_d184.py report --tag _smoke --boot 50 && python scripts/jc_d184.py percls --tag _smoke")
# run 86 (renyi preferred)
S86=$(sbatch --parsable $G -J r86-smoke -o $L/smoke86.%j.log --wrap "$T && export D166_WORK=/home/shafa/sg_comp/jc_d186_smoke && $SC && for s in voc coco; do python scripts/jc_d186.py capture-gen --set \$s --limit 2 && python scripts/jc_d166.py score --dom gen --set \$s --workers 2; done && python scripts/jc_d186.py report --tag _smoke --boot 50")
# runs 87/88
B='export BB87_WORK=/home/shafa/sg_comp/jc_bb87_smoke'
GI=$(sbatch --parsable -p cpu -c 2 --mem 16G -t 1:00:00 -J r87-items -o $L/items87.%j.log --wrap "$T && $B && python scripts/jc_bb87.py goca-items")
SEEDS=""
for bb in sd15 sd21 sdxl; do
  SEEDS="$SEEDS:$(sbatch --parsable $G -x neumann -J r87-s-$bb -o $L/smoke87_seeds_$bb.%j.log --wrap "$T && $B && for s in voc coco gvoc gcoco; do python scripts/jc_bb87.py seeds --bb $bb --src \$s --limit 2; done")"
done
WALK=""
for bb in sd15 sd21 sdxl; do
  WALK="$WALK:$(sbatch --parsable $G -x neumann -d afterok$SEEDS -J r87-w-$bb -o $L/smoke87_walk_$bb.%j.log --wrap "$T && $B && for s in voc coco gvoc gcoco; do python scripts/jc_bb87.py walk --bb $bb --src \$s --limit 2; done && export D166_WORK=/home/shafa/sg_comp/jc_bb87_smoke/$bb && $SC && python scripts/jc_d166.py score --dom real --set voc --workers 2 && python scripts/jc_d166.py score --dom real --set coco --workers 2 && python scripts/jc_d166.py score --dom gen --set voc --workers 2 && python scripts/jc_d166.py score --dom gen --set coco --workers 2")"
done
GC=""
for bb in sd15 sd21 sdxl; do
  GC="$GC:$(sbatch --parsable $G -x neumann -d afterok:$GI -J r87-g-$bb -o $L/smoke87_goca_$bb.%j.log --wrap "$E && conda activate /home/sidna/miniconda3/envs/goca && $B && for s in voc coco gvoc gcoco; do python scripts/jc_goca87.py --bb $bb --src \$s --limit 2; done && conda activate trdp && export D166_WORK=/home/shafa/sg_comp/jc_bb87_smoke/goca_$bb && $SC && python scripts/jc_d166.py score --dom real --set voc --workers 2 && python scripts/jc_d166.py score --dom real --set coco --workers 2 && python scripts/jc_d166.py score --dom gen --set voc --workers 2 && python scripts/jc_d166.py score --dom gen --set coco --workers 2")"
done
R87=$(sbatch --parsable -p cpu -c 4 --mem 32G -t 1:00:00 -d afterok$WALK$GC -J r87-rep-smoke -o $L/smoke87_report.%j.log --wrap "$T && $B && python scripts/jc_bb87_report.py report87 --tag _smoke --boot 50 && for s in voc coco gvoc gcoco; do python scripts/jc_bb87_report.py diag88 --src \$s --workers 2; done && python scripts/jc_bb87_report.py report88 --tag _smoke --boot 50")
# run 85
P='export LAB85_WORK=/home/shafa/sg_comp/jc_base85_smoke'
D85=$(sbatch --parsable $G -J r85-dseg -o $L/smoke85_dseg.%j.log --wrap "$E && conda activate /home/sidna/miniconda3/envs/diffseg && $P && for s in voc context coco; do python scripts/jc_diffseg85.py --set \$s --limit 2; done")
I85=$(sbatch --parsable $G -J r85-iseg -o $L/smoke85_iseg.%j.log --wrap "$E && conda activate iseg && $P && for s in voc context coco; do python scripts/jc_iseg85.py --set \$s --limit 2; done")
N85=$(sbatch --parsable $G -J r85-nerve -o $L/smoke85_nerve.%j.log --wrap "$E && conda activate /home/sidna/miniconda3/envs/nerve && $P && for s in voc context coco; do python scripts/jc_nerve85.py --set \$s --limit 2; done")
R85=$(sbatch --parsable -p cpu -c 4 --mem 32G -t 1:00:00 -d afterany:$D85:$I85:$N85 -J r85-rep-smoke -o $L/smoke85_report.%j.log --wrap "$T && $P && for s in voc context coco; do python scripts/jc_score85.py score --set \$s --workers 4; done && export D166_WORK=/home/shafa/sg_comp/jc_base85_smoke/nervewalk && $SC && for s in voc context coco; do python scripts/jc_d166.py score --dom real --set \$s --workers 2; done && python scripts/jc_score85.py report --tag _smoke --boot 50")
echo "refit $R s83 $S83 s84 $S84 s86 $S86 items $GI seeds $SEEDS walk $WALK goca $GC rep87 $R87 | 85: $D85 $I85 $N85 rep $R85"
