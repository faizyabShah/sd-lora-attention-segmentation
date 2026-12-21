#!/bin/bash
# Run 101 full chain: profiles (renyi A100, 4 shards) -> fits (any GPU, one per block) -> dev stage 3 -> select -> dev stage 4
# -> select -> capture (renyi) -> sem + usual counts (CPU) -> report. emb.pt copied from the smoke (all 113 words were in run 100's).
set -eo pipefail
cd /home/shafa/sd-lora-attention-segmentation
T='source /home/shafa/sg_comp/tmp/r52/env.sh'; P='python scripts/jc_flux101.py'; L=/home/shafa/sg_comp/tmp/r101
G="-p gpu --gres=gpu:1 -w renyi -c 4 --mem 96G -t 8:00:00 -n 1 --chdir $PWD"
GA="-p gpu --gres=gpu:1 --exclude neumann,euclid -c 4 --mem 64G -t 4:00:00 -n 1 --chdir $PWD"
C="-p cpu -c 24 --mem 96G -t 11:30:00 -n 1 --chdir $PWD"
sb() { local dep=$1 name=$2 res=$3; shift 3; sbatch --parsable $res ${dep:+-d afterok:$dep} -J $name -o $L/${name}_%j.log --wrap "$T && $*"; }
join() { local IFS=:; echo "$*"; }
PR=(); for k in 0 1 2 3; do PR+=($(sb "" fx1_prof "$G" "$P prof --shard $k --num-shards 4")); done
FI=(); for b in d3 d8 d13 d18 s9 s28; do FI+=($(sb "$(join ${PR[@]})" fx1_fit "$GA" "$P fit --blocks $b")); done
prev=$(join ${FI[@]})
for s in 3 4; do
  D=(); for k in 0 1; do D+=($(sb "$prev" fx1_dev$s "$G" "$P dev --stage $s --shard $k --num-shards 2")); done
  prev=$(sb "$(join ${D[@]})" fx1_sel$s "$C" "$P score --stage $s --workers 22 && $P select --stage $s")
done
SM=()
for spec in voc:1 context:2 coco:1; do
  s=${spec%%:*}; n=${spec##*:}; E=()
  for ((k=0; k<n; k++)); do E+=($(sb "$prev" fx1_cap_$s "$G" "$P cap --src $s --shard $k --num-shards $n")); done
  SM+=($(sb "$(join ${E[@]})" fx1_sem_$s "$C" "$P sem --src $s --workers 22"))
done
RP=$(sb "$(join ${SM[@]})" fx1_report "$C" "$P report"); echo report $RP
