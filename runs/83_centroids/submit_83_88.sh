#!/bin/bash
# Full runs 83-88 (after smoke). Every job < 12 h, resumable (existing outputs are skipped).
# GPU placement: run 86 and run 87's SD 1.5 jobs on renyi (A100, as run 66); run 83 on V100 (as run 73);
# SD 2.1 / SDXL on V100 (as runs 76 / 79); the rest on any GPU except where noted.
set -e
L=/home/shafa/sg_comp/tmp/r83/full; mkdir -p $L
T='source /home/shafa/sg_comp/tmp/r52/env.sh'
E='source ~/.bashrc && export BRACE_CACHE_DIR=/home/shafa/sg_comp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 && cd /home/shafa/sd-lora-attention-segmentation'
G="-p gpu --gres=gpu:1 -c 4 --mem 48G -t 11:30:00"
C="-p cpu -c 16 --mem 64G -t 11:30:00"
SC='export D166_GUIDED=R2 D166_CRF='
V100="-x renyi"; A100="-w renyi"
DEP83=${DEP83:-268194}   # run 83 smoke (waits for the refit)

# ---- run 83: centroid count ----
W='export D166_WORK=/home/shafa/sg_comp/jc_d183'
J83=""
for spec in "voc 0 1" "coco 0 2" "coco 1 2"; do set -- $spec
  J83="$J83:$(sbatch --parsable $G $V100 -d afterok:$DEP83 -J r83-$1-$2 -o $L/r83_$1_$2.%j.log --wrap "$T && $W && python scripts/jc_d183.py capture-real --set $1 --shard $2 --num-shards $3")"
done
R83=$(sbatch --parsable $C -d afterok$J83 -J r83-score -o $L/r83_score.%j.log --wrap "$T && $W && $SC && for s in voc coco; do python scripts/jc_d166.py score --dom real --set \$s --workers 16; done && python scripts/jc_d183.py report")

# ---- run 84: gate-gap diagnosis ----
W='export D166_WORK=/home/shafa/sg_comp/jc_d184'
J84=""
for spec in "voc 0 1" "coco 0 2" "coco 1 2"; do set -- $spec
  J84="$J84:$(sbatch --parsable $G $V100 -J r84-$1-$2 -o $L/r84_$1_$2.%j.log --wrap "$T && $W && python scripts/jc_d184.py capture-real --set $1 --shard $2 --num-shards $3")"
done
R84=$(sbatch --parsable $C -d afterok$J84 -J r84-score -o $L/r84_score.%j.log --wrap "$T && $W && $SC && for s in voc coco; do python scripts/jc_d166.py score --dom real --set \$s --workers 16 && python scripts/jc_d184.py analyze --set \$s --workers 16; done && python scripts/jc_d184.py report && python scripts/jc_d184.py percls")

# ---- run 86: OVAM token (renyi, as run 66) ----
W='export D166_WORK=/home/shafa/sg_comp/jc_d186'
J86=""
for s in voc coco; do
  J86="$J86:$(sbatch --parsable $G $A100 -J r86-$s -o $L/r86_$s.%j.log --wrap "$T && $W && python scripts/jc_d186.py capture-gen --set $s")"
done
R86=$(sbatch --parsable $C -d afterok$J86 -J r86-score -o $L/r86_score.%j.log --wrap "$T && $W && $SC && for s in voc coco; do python scripts/jc_d166.py score --dom gen --set \$s --workers 16; done && python scripts/jc_d186.py report")

# ---- runs 87 / 88: backbones, generated columns, GoCA, SDXL gap ----
B='export BB87_WORK=/home/shafa/sg_comp/jc_bb87'
GI=$(sbatch --parsable -p cpu -c 2 --mem 16G -t 1:00:00 -J r87-items -o $L/r87_items.%j.log --wrap "$T && $B && python scripts/jc_bb87.py goca-items")
place() { [ "$1" = sd15 ] && echo "$A100" || echo "$V100"; }
SEEDS=""
for bb in sd15 sd21 sdxl; do
  SEEDS="$SEEDS:$(sbatch --parsable $G $(place $bb) -J r87-s-$bb-a -o $L/r87_seeds_${bb}_a.%j.log --wrap "$T && $B && for s in voc gvoc gcoco; do python scripts/jc_bb87.py seeds --bb $bb --src \$s; done")"
  SEEDS="$SEEDS:$(sbatch --parsable $G $(place $bb) -J r87-s-$bb-c -o $L/r87_seeds_${bb}_c.%j.log --wrap "$T && $B && python scripts/jc_bb87.py seeds --bb $bb --src coco")"
done
WALK=""; SCORE87=""
for bb in sd15 sd21 sdxl; do
  wa=$(sbatch --parsable $G $(place $bb) -d afterok$SEEDS -J r87-w-$bb-a -o $L/r87_walk_${bb}_a.%j.log --wrap "$T && $B && for s in voc gvoc gcoco; do python scripts/jc_bb87.py walk --bb $bb --src \$s; done")
  wc=$(sbatch --parsable $G $(place $bb) -d afterok$SEEDS -J r87-w-$bb-c -o $L/r87_walk_${bb}_c.%j.log --wrap "$T && $B && python scripts/jc_bb87.py walk --bb $bb --src coco")
  WALK="$WALK:$wa:$wc"
  SCORE87="$SCORE87:$(sbatch --parsable $C -d afterok:$wa:$wc -J r87-sc-$bb -o $L/r87_score_$bb.%j.log --wrap "$T && export D166_WORK=/home/shafa/sg_comp/jc_bb87/$bb && $SC && for s in voc coco; do python scripts/jc_d166.py score --dom real --set \$s --workers 16 && python scripts/jc_d166.py score --dom gen --set \$s --workers 16; done")"
done
for bb in sd15 sd21 sdxl; do
  gj=$(sbatch --parsable $G -d afterok:$GI -J r87-g-$bb -o $L/r87_goca_$bb.%j.log --wrap "$E && conda activate /home/sidna/miniconda3/envs/goca && $B && for s in voc coco gvoc gcoco; do python scripts/jc_goca87.py --bb $bb --src \$s; done")
  SCORE87="$SCORE87:$(sbatch --parsable $C -d afterok:$gj -J r87-gsc-$bb -o $L/r87_gscore_$bb.%j.log --wrap "$T && export D166_WORK=/home/shafa/sg_comp/jc_bb87/goca_$bb && $SC && for s in voc coco; do python scripts/jc_d166.py score --dom real --set \$s --workers 16 && python scripts/jc_d166.py score --dom gen --set \$s --workers 16; done")"
done
R87=$(sbatch --parsable $C -d afterok$SCORE87 -J r87-report -o $L/r87_report.%j.log --wrap "$T && $B && python scripts/jc_bb87_report.py report87 && for s in voc coco gvoc gcoco; do python scripts/jc_bb87_report.py diag88 --src \$s --workers 16; done && python scripts/jc_bb87_report.py report88")

# ---- run 85: gate inside DiffSegmenter / iSeg / NERVE; NERVE's walk from NEGATE's seeds ----
P='export LAB85_WORK=/home/shafa/sg_comp/jc_base85'
J85=""
for spec in "voc 0 1" "context 0 4" "context 1 4" "context 2 4" "context 3 4" "coco 0 2" "coco 1 2"; do set -- $spec
  J85="$J85:$(sbatch --parsable $G $V100 -J r85-ds-$1-$2 -o $L/r85_dseg_$1_$2.%j.log --wrap "$E && conda activate /home/sidna/miniconda3/envs/diffseg && $P && python scripts/jc_diffseg85.py --set $1 --shard $2 --num-shards $3")"
done
for s in voc context coco; do
  J85="$J85:$(sbatch --parsable $G $V100 -J r85-is-$s -o $L/r85_iseg_$s.%j.log --wrap "$E && conda activate iseg && $P && python scripts/jc_iseg85.py --set $s")"
done
for spec in "voc 0 1" "context 0 3" "context 1 3" "context 2 3" "coco 0 3" "coco 1 3" "coco 2 3"; do set -- $spec
  J85="$J85:$(sbatch --parsable $G $V100 -J r85-nv-$1-$2 -o $L/r85_nerve_$1_$2.%j.log --wrap "$E && conda activate /home/sidna/miniconda3/envs/nerve && $P && python scripts/jc_nerve85.py --set $1 --shard $2 --num-shards $3")"
done
R85=$(sbatch --parsable $C -d afterok$J85 -J r85-report -o $L/r85_report.%j.log --wrap "$T && $P && for s in voc context coco; do python scripts/jc_score85.py score --set \$s --workers 16; done && export D166_WORK=/home/shafa/sg_comp/jc_base85/nervewalk && $SC && for s in voc context coco; do python scripts/jc_d166.py score --dom real --set \$s --workers 16; done && python scripts/jc_score85.py report")

echo "83: capture$J83 report $R83"
echo "84: capture$J84 report $R84"
echo "86: capture$J86 report $R86"
echo "87/88: items $GI seeds$SEEDS walk$WALK scores$SCORE87 report $R87"
echo "85: jobs$J85 report $R85"
