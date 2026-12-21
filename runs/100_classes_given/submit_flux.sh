#!/bin/bash
# Run 100 part B full chain (FLUX.1-dev, renyi A100 only): dev stage 1 -> score -> select -> dev stage 2 -> score -> select
# -> capture chosen arm on eval photos -> semantic scoring per set -> report. emb.pt copied from the smoke (same word list).
set -eo pipefail
cd /home/shafa/sd-lora-attention-segmentation
T='source /home/shafa/sg_comp/tmp/r52/env.sh'; P='python scripts/jc_flux100.py'; L=/home/shafa/sg_comp/tmp/r100
G="-p gpu --gres=gpu:1 -w renyi -c 4 --mem 96G -t 8:00:00 -n 1 --chdir $PWD"
C="-p cpu -c 24 --mem 96G -t 11:30:00 -n 1 --chdir $PWD"
sb() { local dep=$1 name=$2 res=$3; shift 3; sbatch --parsable $res ${dep:+-d afterok:$dep} -J $name -o $L/${name}_%j.log --wrap "$T && $*"; }
join() { local IFS=:; echo "$*"; }
prev=""
for s in 1 2; do
  D=(); for k in 0 1; do D+=($(sb "$prev" fx_dev$s "$G" "$P dev --stage $s --shard $k --num-shards 2")); done
  prev=$(sb "$(join ${D[@]})" fx_sel$s "$C" "$P score --stage $s --workers 22 && $P select --stage $s")
done
SM=()
for spec in voc:1 context:2 coco:1; do
  s=${spec%%:*}; n=${spec##*:}; E=()
  for ((k=0; k<n; k++)); do E+=($(sb "$prev" fx_cap_$s "$G" "$P cap --src $s --shard $k --num-shards $n")); done
  SM+=($(sb "$(join ${E[@]})" fx_sem_$s "$C" "$P sem --src $s --workers 22"))
done
RP=$(sb "$(join ${SM[@]})" fx_report "$C" "$P report"); echo report $RP
