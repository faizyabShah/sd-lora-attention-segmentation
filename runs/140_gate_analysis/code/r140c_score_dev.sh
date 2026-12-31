#!/bin/bash
# usage: r140_score_dev.sh <ds> <dir> [<ds> <dir> ...]
source /home/shafa/sg_comp/tmp/r52/env.sh; cd /home/shafa/sg_comp/tmp/cs
export ONLY=cur,Lmin,Lc,Lg2,LA,LAc,S32
while [ $# -ge 2 ]; do
  P=(); for k in Lmin Lc Lg2 LA LAc S32; do P+=("$k isg:cur isg"); done
  python xjs.py $1 xg140c/$2 "${P[@]}" 2>&1 | grep -v Warn | grep -E "images|isg|iSeg"
  python xga140.py xg140c/$2
  shift 2
done
