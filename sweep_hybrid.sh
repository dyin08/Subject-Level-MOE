#!/bin/zsh
COMMON="--steps 2000 --T 128 --bs 32 --d 64 --hid 128 --vocab 32 --out results.jsonl"
for seed in 0 1; do for seg in 4 32 128; do
  for spec in "hybrid_add 4" "hybrid_add 16" "token2 1" "hybrid2 4" "hybrid2 16"; do
    set -- ${=spec}
    echo "python3 chunk_moe.py --router $1 --chunk $2 --seg_len $seg --seed $seed $COMMON"
  done
done; done | xargs -P 3 -I{} zsh -c '{}'
