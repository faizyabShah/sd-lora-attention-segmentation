#!/bin/bash
# Run 105 full chain: profiles (renyi A100, 2 shards) -> fits (any GPU, one per block) -> dev stage 3 -> select -> dev stage 4
# -> select -> capture (renyi) -> sem + usual counts (CPU) -> report + compare.
set -eo pipefail
cd /home/shafa/sd-lora-attention-segmentation
T='source /home/shafa/sg_comp/tmp/r52/env.sh'; P='python scripts/jc_flux105.py'; L=/home/shafa/sg_comp/tmp/r101
G="-p gpu --gres=gpu:1 -w renyi -c 4 --mem 96G -t 12:00:00 -n 1 --chdir $PWD"
GA="-p gpu --gres=gpu:1 --exclude neumann,euclid -c 4 --mem 96G -t 4:00:00 -n 1 --chdir $PWD"
C="-p cpu -c 24 --mem 96G -t 11:30:00 -n 1 --chdir $PWD"
sb() { local dep=$1 name=$2 res=$3; shift 3; sbatch --parsable $res ${dep:+-d afterok:$dep} -J $name -o $L/${name}_%j.log --wrap "$T && $*"; }
join() { local IFS=:; echo "$*"; }
PR=(); for k in 0 1; do PR+=($(sb "" fx5_prof "$G" "$P emb && $P prof --shard $k --num-shards 2")); done
FI=(); for b in d14 d16 d18 s0; do FI+=($(sb "$(join ${PR[@]})" fx5_fit "$GA" "$P fit --blocks $b")); done
AU=(); for k in 0 1; do AU+=($(sb "$(join ${FI[@]})" fx5_auc "$G" "$P auc --shard $k --num-shards 2")); done
sb "$(join ${AU[@]})" fx5_aucrep "$C" "$P aucreport" >/dev/null
prev=$(join ${FI[@]})
for s in 3 4; do
  D=(); for k in 0 1; do D+=($(sb "$prev" fx5_dev$s "$G" "$P dev --stage $s --shard $k --num-shards 2")); done
  prev=$(sb "$(join ${D[@]})" fx5_sel$s "$C" "$P score --stage $s --workers 22 && $P select --stage $s")
done
SM=()
for spec in voc:1 context:2 coco:1; do
  s=${spec%%:*}; n=${spec##*:}; E=()
  for ((k=0; k<n; k++)); do E+=($(sb "$prev" fx5_cap_$s "$G" "$P cap --src $s --shard $k --num-shards $n")); done
  SM+=($(sb "$(join ${E[@]})" fx5_sem_$s "$C" "$P sem --src $s --workers 22"))
done
RP=$(sb "$(join ${SM[@]})" fx5_report "$C" "$P report && $P compare"); echo report $RP
