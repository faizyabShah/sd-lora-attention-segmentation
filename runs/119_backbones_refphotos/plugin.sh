#!/bin/bash
# run 115 full: methods after the gate dump (276822-276825); NERVE also after run 114's eval (its seeds);
# report after run 114's scoring (our walk on the same seeds). Any GPU node; jobs resumable.
set -eo pipefail
GATES=${GATES:-276822:276823:276824:276825}; EVAL114=${EVAL114:-276802}; SCORE114=${SCORE114:-276803}
L=/home/shafa/sg_comp/tmp/r119; cd /home/shafa/sd-lora-attention-segmentation
T='source /home/shafa/sg_comp/tmp/r52/env.sh'
E='source ~/.bashrc && export BRACE_CACHE_DIR=/home/shafa/sg_comp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 && cd /home/shafa/sd-lora-attention-segmentation'
P='export LAB85_WORK=/home/shafa/sg_comp/jc_base119 LAB85_GATE=/home/shafa/sg_comp/jc_gate119 LAB85_W66=/home/shafa/sg_comp/jc_d118 LAB85_SEEDS=n,ours LAB85_OUT=runs/119_backbones_refphotos'
G="-p gpu --gres=gpu:1 -c 4 --mem 48G -t 11:30:00 -x neumann"
J=""
for spec in "voc 0 1" "context 0 4" "context 1 4" "context 2 4" "context 3 4" "coco 0 2" "coco 1 2"; do set -- $spec
  J="$J:$(sbatch --parsable $G -d afterok:$GATES -J m119-ds-$1-$2 -o $L/m119_dseg_$1_$2.%j.log --wrap "$E && conda activate /home/sidna/miniconda3/envs/diffseg && $P && python scripts/jc_diffseg85.py --set $1 --shard $2 --num-shards $3")"
done
for s in voc context coco; do
  J="$J:$(sbatch --parsable $G -d afterok:$GATES -J m119-is-$s -o $L/m119_iseg_$s.%j.log --wrap "$E && conda activate iseg && $P && python scripts/jc_iseg85.py --set $s")"
done
for spec in "voc 0 1" "context 0 3" "context 1 3" "context 2 3" "coco 0 3" "coco 1 3" "coco 2 3"; do set -- $spec
  J="$J:$(sbatch --parsable $G -d afterok:$GATES:$EVAL114 -J m119-nv-$1-$2 -o $L/m119_nerve_$1_$2.%j.log --wrap "$E && conda activate /home/sidna/miniconda3/envs/nerve && $P && python scripts/jc_nerve85.py --set $1 --shard $2 --num-shards $3")"
done
R=$(sbatch --parsable -p cpu -c 16 --mem 64G -t 11:30:00 -n 1 -d afterok$J:$SCORE114 -J r119-report -o $L/r119_report.%j.log --wrap "$T && $P && for s in voc context coco; do python scripts/jc_score85.py score --set \$s --workers 16; done && export D166_WORK=/home/shafa/sg_comp/jc_base119/nervewalk D166_GUIDED=R2 D166_CRF= && for s in voc context coco; do python scripts/jc_d166.py score --dom real --set \$s --workers 16; done && python scripts/jc_score85.py report")
echo "methods$J report $R"
