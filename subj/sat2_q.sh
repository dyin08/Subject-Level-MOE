#!/bin/zsh
# Replicate the saturated-regime branch win on seeds 1,2; test longer branches (750 steps each vs 6000 mixed) on seed 0; 512 rival seed 1.
A="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --cl_embed lab8 --out runs/sat.jsonl"
( B="${A} --experts 64 --seed 0 --lr 3e-4 --init ckpt/T64L_s0.pt"
  python3 subj_moe.py ${=B} --steps 6000 --tag TG64L6k_s0 > runs/TG64L6k_s0.log 2>&1
  for i in 0 1 2 3 4 5 6 7; do python3 subj_moe.py ${=B} --steps 750 --train_subj $i --tag TB64x750_$i > runs/TB64x750_$i.log 2>&1; done
  python3 subj_moe.py ${=A} --seed 1 --experts 512 --steps 10000 --tag T512L_s1 --save ckpt/T512L_s1.pt > runs/T512L_s1.log 2>&1
  python3 subj_moe.py ${=A} --seed 1 --experts 512 --lr 3e-4 --init ckpt/T512L_s1.pt --steps 3000 --tag TG512L_s1 > runs/TG512L_s1.log 2>&1 ) &
for s in 1 2; do
  B="${A} --experts 64 --seed $s"
  python3 subj_moe.py ${=B} --steps 10000 --tag T64L_s$s --save ckpt/T64L_s$s.pt > runs/T64L_s$s.log 2>&1
  python3 subj_moe.py ${=B} --lr 3e-4 --init ckpt/T64L_s$s.pt --steps 3000 --tag TG64L_s$s > runs/TG64L_s$s.log 2>&1
  for i in 0 1 2 3 4 5 6 7; do python3 subj_moe.py ${=B} --lr 3e-4 --init ckpt/T64L_s$s.pt --steps 375 --train_subj $i --tag TB64s${s}_$i > runs/TB64s${s}_$i.log 2>&1; done
done
wait
