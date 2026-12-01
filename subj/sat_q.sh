#!/bin/zsh
# Tiny model, in the regime where adding flat experts has saturated (64 -> 88 experts gained 0.004).
# Branch the 64-expert + label MoE into 8 subject branches (8 x 13.3M = 106M) vs a flat 512-expert + label MoE (~104M),
# both on a 10,000 + 3,000 step schedule with equal per-subject data.
A="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --cl_embed lab8 --seed 0 --out runs/sat.jsonl"
( python3 subj_moe.py ${=A} --experts 512 --steps 10000 --tag T512L_s0 --save ckpt/T512L_s0.pt > runs/T512L_s0.log 2>&1
  python3 subj_moe.py ${=A} --experts 512 --lr 3e-4 --init ckpt/T512L_s0.pt --steps 3000 --tag TG512L_s0 > runs/TG512L_s0.log 2>&1 ) &
B="${A} --experts 64"
python3 subj_moe.py ${=B} --steps 10000 --tag T64L_s0 --save ckpt/T64L_s0.pt > runs/T64L_s0.log 2>&1
python3 subj_moe.py ${=B} --lr 3e-4 --init ckpt/T64L_s0.pt --steps 3000 --tag TG64L_s0 > runs/TG64L_s0.log 2>&1
for i in 0 1 2 3 4 5 6 7; do python3 subj_moe.py ${=B} --lr 3e-4 --init ckpt/T64L_s0.pt --steps 375 --train_subj $i --tag TB64_$i > runs/TB64_$i.log 2>&1; done
wait
