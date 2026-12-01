#!/bin/zsh
# Ceiling test at full size: maximum constructed conflict (3,700 of 4,096 tokens shuffled per subject).
# flat 32 experts + label vs 8 subject groups of 4 experts. Same parameters, label fed to both.
while pgrep -f "wksmall_q.sh" > /dev/null; do sleep 60; done
export CONFLICT=3700
B="--layers 4 --d 256 --T 256 --bs 24 --hid 512 --ffn moe --experts 32 --cl_embed lab8 --steps 9000 --seed 0 --out runs/conf.jsonl"
python3 subj_moe.py ${=B} --tag CEIL_flat > runs/CEIL_flat.log 2>&1 &
python3 subj_moe.py ${=B} --route group --n_clusters 8 --tag CEIL_grp > runs/CEIL_grp.log 2>&1 &
wait
