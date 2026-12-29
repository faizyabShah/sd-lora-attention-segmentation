#!/bin/bash
# Run 120 (PLAN.md). Smoke first (2 images per driver, separate work dir); full jobs only after it succeeds.
set -eo pipefail
L=/home/shafa/sg_comp/tmp/r120; mkdir -p $L; cd /home/shafa/sd-lora-attention-segmentation
T='source /home/shafa/sg_comp/tmp/r52/env.sh'
E='source ~/.bashrc && export BRACE_CACHE_DIR=/home/shafa/sg_comp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 && cd /home/shafa/sd-lora-attention-segmentation'
G="-p gpu --gres=gpu:1 -c 4 --mem 48G -t 11:30:00 -x neumann"
C="-p cpu -n 1 -c 16 --mem 64G -t 11:30:00"
DS='conda activate /home/sidna/miniconda3/envs/diffseg'; IS='conda activate iseg'; CL='conda activate clipseg'
NV='conda activate /home/sidna/miniconda3/envs/nerve'; R='python scripts/jc_r120.py'

# --- smoke: every GPU driver on 2 VOC-Sim images, then score them
S=/home/shafa/sg_comp/jc_r120_smoke; SM="export R120_WORK=$S"
SMOKE=$(sbatch --parsable $G -J r120-smoke -o $L/smoke.%j.log --wrap "$T && $SM && $R prep && \
 ($E && $DS && $SM && $R run --method diffseg --set vocsim --limit 2) && \
 ($E && $IS && $SM && $R run --method iseg --set vocsim --limit 2) && \
 ($E && $CL && $SM && for r in sclip clearclip naclip proxyclip; do $R run --method clip:\$r --set vocsim --limit 2; done) && \
 ($E && $NV && $SM && $R run --method nerve --set vocsim --shard 0 --num-shards 245) && \
 $R score-gen --limit 4 --workers 4 && python -c \"import numpy as np,glob; fs=sorted(glob.glob('$S/scores_gen_vocsim/*.npz')); print([np.load(f).files for f in fs])\"")
echo "smoke $SMOKE"

# --- A. generated: drivers on both sets (after the smoke)
P=$(sbatch --parsable $C -d afterok:$SMOKE -J r120-prep -o $L/prep.%j.log --wrap "$T && $R prep")
J=""
for s in vocsim cococap; do
  J="$J:$(sbatch --parsable $G -d afterok:$P -J r120-ds-$s -o $L/ds_$s.%j.log --wrap "$E && $DS && $R run --method diffseg --set $s")"
  J="$J:$(sbatch --parsable $G -d afterok:$P -J r120-is-$s -o $L/is_$s.%j.log --wrap "$E && $IS && $R run --method iseg --set $s")"
  J="$J:$(sbatch --parsable $G -d afterok:$P -J r120-cl-$s -o $L/cl_$s.%j.log --wrap "$E && $CL && for r in sclip clearclip naclip proxyclip; do $R run --method clip:\$r --set $s; done")"
  J="$J:$(sbatch --parsable $G -d afterok:$P -J r120-nv-$s -o $L/nv_$s.%j.log --wrap "$E && $NV && $R run --method nerve --set $s")"
done

# --- OVDiff: rebuild VOC prototypes (README steps as run 44), then predict on both sets
OW=/home/shafa/sg_comp/jc_real44; OD=/home/shafa/sg_comp/jc_r120; K=voc44; O=$OD/ovdiff_out/$K
OE="source ~/.bashrc && conda activate ovdiff && export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 RUN44_PHOTOS_$K=$OD/vocsim/ovdiff/photos_$K.json && cd $OW/ovdiff_repo"
OS=$(sbatch --parsable $G -d afterok:$P -J r120-ovs -o $L/ovs.%A_%a.log --array=0-3 --wrap "$OE && python sample_support_set.py --bs 2 $K $O")
OP=$(sbatch --parsable $G -d afterok:$OS -J r120-ovp -o $L/ovp.%j.log --wrap "$OE && set -e && \
 python gen_vit_features.py --model_key clip_ViT-B/16 --layer -2 $K $O && python gen_vit_features.py --model_key dino_vitb8 $K $O && \
 python gen_proto_vit.py $K $O --feature_path_prefix dino/dino_vitb8_8_0 dino_vitb8_cfbgv3_bpp_k32_n32_s43_off0 && \
 python gen_proto_vit.py $K $O --feature_path_prefix clip/clip_vit-b_16_16_-2_0 clipb16_-2_cfbgv3_bpp_k32_n32_s43_off0 && \
 python gen_proto_sd.py $K $O sd_k32_n32_s43_off0")
for s in vocsim cococap; do
  J="$J:$(sbatch --parsable $G -d afterok:$OP -J r120-ovq-$s -o $L/ovq_$s.%A_%a.log --array=0-1 --wrap "$OE && export RUN44_PHOTOS_$K=$OD/$s/ovdiff/photos_$K.json && \
 python predict.py $K $OD/$s/ovdiff/pred --nonlocal --no_overwrite --prots '$O/{dataset}_sd_k32_n32_s43_off0_0,6:13,15+_t200_proto.pt' \
 '$O/{dataset}_clipb16_-2_cfbgv3_bpp_k32_n32_s43_off0_proto.pt' '$O/{dataset}_dino_vitb8_cfbgv3_bpp_k32_n32_s43_off0_proto.pt'")"
done

# --- B. plug-in DAAM / OVAM (CPU, stored maps x run 119 gates), then scoring and report
PL=$(sbatch --parsable $C -J r120-plug -o $L/plug.%j.log --wrap "$T && for s in voc context coco; do $R score-plug --set \$s; done")
REP=$(sbatch --parsable $C -d afterok$J:$PL -J r120-report -o $L/report.%j.log --wrap "$T && $R score-gen && $R report")
echo "prep $P gen$J ovdiff $OS $OP plug $PL report $REP" | tee $L/jobs.txt
