#!/bin/bash
# usage: r140_score_dev.sh <ds> <dir> [<ds> <dir> ...]
source /home/shafa/sg_comp/tmp/r52/env.sh; cd /home/shafa/sg_comp/tmp/cs
export ONLY=cur,Lc,Lch,Lcg2,Lcg1,LcJQ
while [ $# -ge 2 ]; do
  P=(); for k in Lc Lch Lcg2 Lcg1 LcJQ; do P+=("$k isg:cur isg"); done
  python xjs.py $1 xg140d/$2 "${P[@]}" 2>&1 | grep -v Warn | grep -E "images|isg|iSeg"
  python xga140.py xg140d/$2
  shift 2
done
