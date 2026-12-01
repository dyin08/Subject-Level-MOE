#!/bin/zsh
for seed in 0 1; do for seg in 32 128; do
  for spec in "setk --setk 1" "setk --setk 2" "setk --setk 4" "lowrank --rank 8 --hot_eval" "lowrank --rank 32 --hot_eval" "token --hot_eval"; do
    echo "python3 chunk_moe.py --router $spec --chunk 16 --seg_len $seg --seed $seed --steps 2000 --T 128 --bs 32 --d 64 --hid 128 --vocab 32 --out results_ideas.jsonl"
  done
done; done | xargs -P 3 -I{} zsh -c '{}'
