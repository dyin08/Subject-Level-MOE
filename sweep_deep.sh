#!/bin/zsh
# big model (4 layers, d128, h256), seg 128, 1 seed
BIG="--layers 4 --d 128 --hid 256 --seg_len 128 --seed 0 --steps 2000 --T 128 --bs 32 --vocab 32 --out results_deep_big.jsonl"
SMALL="--steps 2000 --T 128 --bs 32 --d 64 --vocab 32 --out results_deep.jsonl"
{
for spec in "token --convert_eval" "lowrank --rank 16" "chunk_first --chunk 16" "dense" "dense --hid 304"; do
  echo "python3 chunk_moe.py $BIG --router $spec"
done
for seed in 0 1; do for seg in 32 128; do
  for spec in "lowrank --rank 4 --hid 128" "lowrank --rank 16 --hid 128" "token --convert_eval --hid 128" \
              "dense --hid 140" "dense --hid 152" "dense --hid 176" "dense --hid 224"; do
    echo "python3 chunk_moe.py --router $spec --seg_len $seg --seed $seed $SMALL"
  done
done; done
} | xargs -P 3 -I{} zsh -c '{}'
