#!/bin/bash
# run 119: SD 2.1, SDXL and the plug-in table with the run 117 reference photos (scripts/jc_bb119.py). Queued chain; afterok.
set -eo pipefail
cd /home/shafa/sd-lora-attention-segmentation
T='source /home/shafa/sg_comp/tmp/r52/env.sh'; P='python scripts/jc_bb119.py'; L=/home/shafa/sg_comp/tmp/r119
G="-p gpu --gres=gpu:1 -c 4 --mem 64G -t 12:00:00 -x neumann -n 1 --chdir $PWD"
C="-p cpu -c 32 --mem 96G -t 11:30:00 -n 1 --chdir $PWD"
C1="-p cpu -c 4 --mem 48G -t 11:30:00 -n 1 --chdir $PWD"
sb() { local dep=$1 name=$2 res=$3; shift 3; sbatch --parsable $res ${dep:+-d afterok:$dep} -J $name -o $L/${name}_%j.log --wrap "$T && $*"; }
join() { local IFS=:; echo "$*"; }
EV() {  # $1 dep, $2 tag, $3 cmd, $4 score dir
  local SC=(); for spec in voc:2 context:8 coco:4 gvoc:1 gcoco:1; do
    local src=${spec%%:*} n=${spec##*:} E=() dom set_
    for ((k=0; k<n; k++)); do E+=($(sb "$1" x19${2}_$src "$G" "$P $3 --src $src --shard $k --num-shards $n")); done
    case $src in g*) dom=gen; set_=${src#g};; *) dom=real; set_=$src;; esac
    SC+=($(sb "$(join ${E[@]})" x19${2}sc_$src "$C" "D166_WORK=$4 D166_GUIDED=R2 D166_CRF= python scripts/jc_d166.py score --dom $dom --set $set_ --workers 30"))
  done; join ${SC[@]}; }
# SD 2.1
PR=(); for k in 0 1 2 3; do PR+=($(sb "" x19p21 "$G" "$P sd21-prof --shard $k --num-shards 4")); done
F21=$(sb "$(join ${PR[@]})" x19f21 "$G" "$P sd21-fit")
S21=$(EV "$F21" 21 sd21-eval /home/shafa/sg_comp/jc_sd119/sd21/eval); echo "sd21 score $S21"
# SDXL
PX=(); for k in 0 1 2 3; do PX+=($(sb "" x19pxl "$G" "$P xl-prof --shard $k --num-shards 4")); done
FX=(); for mods in 0,1,2 3,4,5 6,7,8 9,10,11; do FX+=($(sb "$(join ${PX[@]})" x19fxl "$C1" "$P xl-fit --mods $mods")); done
SXL=$(EV "$(join ${FX[@]})" xl xl-eval /home/shafa/sg_comp/jc_xl119/eval); echo "sdxl score $SXL"
sb "$S21:$SXL" x19bb "$C1" "python runs/114_paper2_tables/other60/backbones.py > runs/119_backbones_refphotos/backbones.txt"
# plug-in table (run 115's scripts, gates from the run 118 fits)
GT=(); for spec in "voc 0 1" "context 0 4" "context 1 4" "context 2 4" "context 3 4" "coco 0 2" "coco 1 2"; do set -- $spec
  GT+=($(sb "" x19gate "$G" "$P gate --src $1 --shard $2 --num-shards $3")); done
GATES=$(join ${GT[@]}) EVAL114=$(join ${GT[@]}) SCORE114=$(join ${GT[@]}) bash runs/119_backbones_refphotos/plugin.sh
