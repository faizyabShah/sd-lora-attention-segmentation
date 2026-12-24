#!/bin/bash
# Run 106 full chain on the V100 nodes (erdos, wald; Flux streamed from CPU): dev (both sigmas, 24 arms, 4 shards) -> score
# + select + read-out table -> capture (voc 2, context 4, coco 3 shards) -> sem + usual counts (CPU) -> report + compare.
set -eo pipefail
cd /home/shafa/sd-lora-attention-segmentation
T='source /home/shafa/sg_comp/tmp/r52/env.sh'; P='python scripts/jc_flux106.py'; L=/home/shafa/sg_comp/tmp/r106
G="-p gpu --gres=gpu:1 --exclude neumann,renyi,euclid -c 4 --mem 44G -t 12:00:00 -n 1 --chdir $PWD"
C="-p cpu -c 24 --mem 96G -t 11:30:00 -n 1 --chdir $PWD"
sb() { local dep=$1 name=$2 res=$3; shift 3; sbatch --parsable $res ${dep:+-d afterok:$dep} -J $name -o $L/${name}_%j.log --wrap "$T && $*"; }
join() { local IFS=:; echo "$*"; }
EM=$(sb "" fx6_emb "$C" "$P emb")
D=(); for k in 0 1 2 3; do D+=($(sb "$EM" fx6_dev "$G" "$P dev --stage 3 --shard $k --num-shards 4")); done
prev=$(sb "$(join ${D[@]})" fx6_sel "$C" "$P score --stage 3 --workers 22 && $P select --stage 3 && $P rotable")
SM=()
for spec in voc:2 context:4 coco:3; do
  s=${spec%%:*}; n=${spec##*:}; E=()
  for ((k=0; k<n; k++)); do E+=($(sb "$prev" fx6_cap_$s "$G" "$P cap --src $s --shard $k --num-shards $n")); done
  SM+=($(sb "$(join ${E[@]})" fx6_sem_$s "$C" "$P sem --src $s --workers 22"))
done
RP=$(sb "$(join ${SM[@]})" fx6_report "$C" "$P report && $P compare"); echo report $RP
