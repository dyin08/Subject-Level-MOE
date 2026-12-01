#!/bin/zsh
# Full size, seed 1: MoE 8 and dense 2048, each with mixed continuation and 8 subject copies. One run at a time (10 GB cap).
export PATH=/opt/anaconda3/bin:$PATH
B="--d 256 --layers 4 --heads 4 --T 256 --bs 24 --cl_embed lab8 --seed 1 --out runs/timefull.jsonl"
for a in "m8:--hid 512 --ffn moe --experts 8" "d2048:--hid 2048 --ffn dense"; do
  n=${a%%:*}; f=${a#*:}
  python3 subj_moe.py ${=B} ${=f} --steps 9000 --save ckpt/TF1_$n.pt --tag TF1_${n}_base > runs/TF1_${n}_base.log 2>&1
  python3 subj_moe.py ${=B} ${=f} --lr 3e-4 --init ckpt/TF1_$n.pt --steps 3000 --tag TF1_$n > runs/TF1_$n.log 2>&1
  for i in 0 1 2 3 4 5 6 7; do
    python3 subj_moe.py ${=B} ${=f} --lr 3e-4 --init ckpt/TF1_$n.pt --steps 375 --train_subj $i --tag TF1_${n}_branch_$i > runs/TF1_${n}_branch_$i.log 2>&1
  done
done
