#!/bin/zsh
# Step-matched branch test: general model 7000 steps, then 8 whole-model subject branches x 375 steps (= 10,000 steps total).
# Controls: same 7000 base + 3000 mixed steps (G7); flat 88-expert MoE + label, 10,000 steps (parameter-matched, ~18M).
A="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --seed 0 --out runs/bt7.jsonl"
python3 subj_moe.py ${=A} --steps 10000 --experts 88 --cl_embed lab8 --tag F88L_s0 > runs/F88L_s0.log 2>&1 &
python3 subj_moe.py ${=A} --steps 7000 --tag B7_s0 --save ckpt/B7_s0.pt > runs/B7_s0.log 2>&1
FT="${A} --lr 3e-4 --init ckpt/B7_s0.pt"
{ echo "python3 subj_moe.py ${FT} --steps 3000 --tag G7_s0 > runs/G7_s0.log 2>&1"
for i in 0 1 2 3 4 5 6 7; do echo "python3 subj_moe.py ${FT} --steps 375 --train_subj $i --tag BT7_$i > runs/BT7_$i.log 2>&1"; done } | xargs -P 2 -S 4096 -I{} zsh -c '{}'
wait
