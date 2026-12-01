#!/bin/zsh
# Longer branches: 1500 steps per subject (12,000 total) vs 12,000 mixed steps for flat 64 and flat 512, seeds 0 and 1.
A="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --cl_embed lab8 --lr 3e-4 --out runs/sat.jsonl"
for s in 0 1; do
( python3 subj_moe.py ${=A} --seed $s --experts 512 --init ckpt/T512L_s$s.pt --steps 12000 --tag TG512L12k_s$s > runs/TG512L12k_s$s.log 2>&1
  python3 subj_moe.py ${=A} --seed $s --experts 64 --init ckpt/T64L_s$s.pt --steps 12000 --tag TG64L12k_s$s > runs/TG64L12k_s$s.log 2>&1 ) &
for i in 0 1 2 3 4 5 6 7; do python3 subj_moe.py ${=A} --seed $s --experts 64 --init ckpt/T64L_s$s.pt --steps 1500 --train_subj $i --tag TB64x1500s${s}_$i > runs/TB64x1500s${s}_$i.log 2>&1; done
wait
done
