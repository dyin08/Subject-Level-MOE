#!/bin/zsh
# Loss versus inference cost at full size (d 256, 4 layers, T 256, bs 24), seed 0: does the subject-copy gain survive? One run at a time (10 GB cap).
# 9,000 mixed steps + 3,000 more (lr 3e-4); copies: 8 x 375 own-subject steps from the 9,000-step model.
export PATH=/opt/anaconda3/bin:$PATH
B="--d 256 --layers 4 --heads 4 --T 256 --bs 24 --cl_embed lab8 --seed 0 --out runs/timefull.jsonl"
for a in "d512:--hid 512 --ffn dense" "d2048:--hid 2048 --ffn dense" "m8:--hid 512 --ffn moe --experts 8"; do
  n=${a%%:*}; f=${a#*:}
  python3 subj_moe.py ${=B} ${=f} --steps 9000 --save ckpt/TF_$n.pt --tag TF_${n}_base > runs/TF_${n}_base.log 2>&1
  python3 subj_moe.py ${=B} ${=f} --lr 3e-4 --init ckpt/TF_$n.pt --steps 3000 --tag TF_$n > runs/TF_$n.log 2>&1
  if [[ $n == d* ]]; then for i in 0 1 2 3 4 5 6 7; do
    python3 subj_moe.py ${=B} ${=f} --lr 3e-4 --init ckpt/TF_$n.pt --steps 375 --train_subj $i --tag TF_${n}_branch_$i > runs/TF_${n}_branch_$i.log 2>&1
  done; fi
done
