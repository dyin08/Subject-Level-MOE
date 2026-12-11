#!/usr/bin/env bash
# conflict_rep.sh: reruns the conflict-data result (../REPLICATION_conflict.md). Run from subj/ after prep.py and mk_lab8.py.
#   bash conflict_rep.sh                    3 arms x 3 seeds (9 runs of 9,000 steps), then the table
#   SEEDS="0" bash conflict_rep.sh          one seed
#   DEV=cuda bash conflict_rep.sh           another device (default: Apple MPS if present, else CPU)
#   STEPS=1 EVAL=2 DEV=cpu OUT=/tmp/rep_smoke SEEDS=1 bash conflict_rep.sh     smoke test, a few minutes
#   TOP2=1 bash conflict_rep.sh             adds a fourth arm: top-2 per-token MoE with 33 experts, no shared expert
# Arms per seed: plain per-token MoE | per-token MoE + shared expert | walls + shared expert.
# Everything is written under $OUT (default rep/), so the saved results in tokloss/ and runs/ stay untouched.
# Finished runs are skipped, so the script can be restarted.
set -euo pipefail
PY=${PY:-python3}; OUT=${OUT:-rep}; SEEDS=${SEEDS:-"0 1 2"}; STEPS=${STEPS:-9000}; EVAL=${EVAL:-128}
mkdir -p "$OUT/ckpt" "$OUT/tokloss" "$OUT/logs"
# CONFLICT=3796: each subject gets its own fixed shuffle of token ids 300..4095 (subj_moe.py, load()).
# UNPAD and EVAL_BS only lower memory; they do not change the losses.
export CONFLICT=3796 UNPAD=${UNPAD:-3} EVAL_BS=${EVAL_BS:-8}
M="--layers 2 --d 256 --T 256 --bs 24 --hid 512 --heads 4 --ffn moe --experts 32 --cl_embed lab8"
WALLS="--route group --n_clusters 8"
one() {  # $1 name, $2 seed, $3 shared-expert hidden size (0 = none), rest: extra flags. Train, save, per-token validation losses.
  local n=$1 s=$2 sh=$3; shift 3; local k=; case $n in *k2_*) k=2;; esac
  if [ -f "$OUT/tokloss/$n.npz" ]; then return 0; fi
  if [ ! -f "$OUT/ckpt/$n.pt" ]; then
    TOPK=$k SHEXP=$sh $PY subj_moe.py $M "$@" --steps "$STEPS" --seed "$s" --out "$OUT/conf.jsonl" --save "$OUT/ckpt/$n.pt" --tag "$n" > "$OUT/logs/$n.log" 2>&1
  fi
  TOPK=$k SHEXP=$sh $PY subj_moe.py $M "$@" --eval_seqs "$EVAL" --out "$OUT/_eval.jsonl" --tag _tl --load "$OUT/ckpt/$n.pt" --tokloss_out "$OUT/tokloss/$n.npz" >> "$OUT/logs/_eval.log" 2>&1
}
for s in $SEEDS; do
  one fx32l2_flat_c3796_s$s   "$s" 0
  one fx32l2sh_flat_c3796_s$s "$s" 512
  one fx32l2sh_groups_c3796_s$s "$s" 512 $WALLS
  if [ "${TOP2:-0}" = 1 ]; then one fx33l2k2_flat_c3796_s$s "$s" 0 --experts 33; fi
done
$PY conflict_rep_an.py "$OUT/tokloss" | tee "$OUT/conflict_rep_an.log"
