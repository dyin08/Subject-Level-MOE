#!/bin/zsh
# exposure-matched whole-model subject branches: 8 copies of the general model, each 375 steps on its own subject
# (8 x 375 = 3000 steps total = same budget and same per-subject data as CE_gen's 3000 mixed steps)
FT="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --lr 3e-4 --ffn moe --seed 0 --init ckpt/CE_base.pt --out runs/bt.jsonl"
for i in 0 1 2 3 4 5 6 7; do echo "python3 subj_moe.py ${=FT} --steps 375 --train_subj $i --tag BT375_$i > runs/BT375_$i.log 2>&1"; done | xargs -P 2 -S 4096 -I{} zsh -c '{}'
