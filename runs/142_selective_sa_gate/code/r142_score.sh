#!/bin/bash
# usage: r142_score.sh <ds> <dir> [<ds> <dir> ...]
source /home/shafa/sg_comp/tmp/r52/env.sh; cd /home/shafa/sg_comp/tmp/cs
export ONLY=${ONLY:-cur,LcPg8,SApr8,NBf,NBfs,NBg3,NBg3s,NBs,NBa,SPk,SPk8,NBfs8,NBa8}
while [ $# -ge 2 ]; do
  P=(); for k in ${ARMS:-LcPg8 SApr8 NBf NBfs NBg3 NBg3s NBs NBa SPk SPk8 NBfs8 NBa8}; do P+=("$k isg:cur isg"); done
  python xjs.py $1 xg142/$2 "${P[@]}" 2>&1 | grep -v Warn | grep -E "images|isg|iSeg"
  [ -z "$NODIAG" ] && python xga140.py xg142/$2 | head -14
  shift 2
done
