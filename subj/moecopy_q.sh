#!/bin/zsh
# Subject copies made from the per-token MoE itself (8 x 375 own-subject steps): does the specialisation gain stack on MoE? One run at a time.
export PATH=/opt/anaconda3/bin:$PATH
M="--d 192 --layers 3 --heads 4 --T 192 --bs 16 --cl_embed lab8 --hid 384 --ffn moe --lr 3e-4 --steps 375"
F="--d 256 --layers 4 --heads 4 --T 256 --bs 24 --cl_embed lab8 --hid 512 --ffn moe --lr 3e-4 --steps 375 --seed 0 --experts 8 --out runs/timefull.jsonl"
for i in 0 1 2 3 4 5 6 7; do python3 subj_moe.py ${=F} --init ckpt/TF_m8.pt --train_subj $i --tag TF_m8_branch_$i > runs/TF_m8_branch_$i.log 2>&1; done
for p in "TM:0" "TM1:1"; do t=${p%%:*}; s=${p#*:}; for e in 8 88; do for i in 0 1 2 3 4 5 6 7; do
  python3 subj_moe.py ${=M} --seed $s --experts $e --out runs/timemid.jsonl --init ckpt/${t}_m$e.pt --train_subj $i --tag ${t}_m${e}_branch_$i > runs/${t}_m${e}_branch_$i.log 2>&1
done; done; done
