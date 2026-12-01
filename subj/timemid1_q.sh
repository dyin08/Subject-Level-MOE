#!/bin/zsh
# Loss versus inference cost at mid size (d 192, 3 layers, T 192), seed 1. Same design as time_q.sh. One run at a time (10 GB cap).
export PATH=/opt/anaconda3/bin:$PATH
B="--d 192 --layers 3 --heads 4 --T 192 --bs 16 --cl_embed lab8 --seed 1 --out runs/timemid.jsonl"
for a in "d384:--hid 384 --ffn dense" "d768:--hid 768 --ffn dense" "d3072:--hid 3072 --ffn dense" "m8:--hid 384 --ffn moe --experts 8" "m88:--hid 384 --ffn moe --experts 88"; do
  n=${a%%:*}; f=${a#*:}
  python3 subj_moe.py ${=B} ${=f} --steps 10000 --save ckpt/TM1_$n.pt --tag TM1_${n}_base > runs/TM1_${n}_base.log 2>&1
  python3 subj_moe.py ${=B} ${=f} --lr 3e-4 --init ckpt/TM1_$n.pt --steps 3000 --tag TM1_$n > runs/TM1_$n.log 2>&1
  if [[ $n == d* ]]; then for i in 0 1 2 3 4 5 6 7; do
    python3 subj_moe.py ${=B} ${=f} --lr 3e-4 --init ckpt/TM1_$n.pt --steps 375 --train_subj $i --tag TM1_${n}_branch_$i > runs/TM1_${n}_branch_$i.log 2>&1
  done; fi
done
