#!/bin/zsh
# How much subject conflict is needed? Flat vs subject-grouped 88 experts at 500 and 1000 shuffled tokens (2000 and 0 already done).
A="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --experts 88 --cl_embed lab8 --steps 10000 --seed 0 --out runs/conf.jsonl"
for c in 1000 500; do
  CONFLICT=$c python3 subj_moe.py ${=A} --tag D${c}_flat > runs/D${c}_flat.log 2>&1 &
  CONFLICT=$c python3 subj_moe.py ${=A} --route group --n_clusters 8 --tag D${c}_grp > runs/D${c}_grp.log 2>&1 &
  wait
done
