#!/bin/zsh
# Loss versus inference cost. Every arm: tiny model, label fed, 10,000 mixed steps + 3,000 more steps (lr 3e-4) = 13,000 total.
# Arms: dense (hid 384 / 768 / 3072), per-token MoE (8 / 88 experts), dense subject branches (8 copies x 375 own-subject steps).
# Dense branches run at dense-384 cost per token. Memory cap 10 GB: two tiny runs at a time.
export PATH=/opt/anaconda3/bin:$PATH
B="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --out runs/time.jsonl"
{
for s in 0 1; do
  echo "python3 subj_moe.py ${=B} --hid 384 --ffn dense --seed $s --steps 10000 --save ckpt/TQ_d384_s$s.pt --tag TQ_d384_base_s$s > runs/TQ_d384_base_s$s.log 2>&1"
  echo "python3 subj_moe.py ${=B} --hid 384 --ffn moe --experts 8 --seed $s --steps 10000 --save ckpt/TQ_m8_s$s.pt --tag TQ_m8_base_s$s > runs/TQ_m8_base_s$s.log 2>&1"
  echo "python3 subj_moe.py ${=B} --hid 384 --ffn moe --experts 88 --seed $s --steps 10000 --save ckpt/TQ_m88_s$s.pt --tag TQ_m88_base_s$s > runs/TQ_m88_base_s$s.log 2>&1"
done
echo "python3 subj_moe.py ${=B} --hid 768 --ffn dense --seed 0 --steps 10000 --save ckpt/TQ_d768_s0.pt --tag TQ_d768_base_s0 > runs/TQ_d768_base_s0.log 2>&1"
echo "python3 subj_moe.py ${=B} --hid 3072 --ffn dense --seed 0 --steps 10000 --save ckpt/TQ_d3072_s0.pt --tag TQ_d3072_base_s0 > runs/TQ_d3072_base_s0.log 2>&1"
} | xargs -P 2 -S 4096 -I{} zsh -c '{}'
{
for s in 0 1; do
  echo "python3 subj_moe.py ${=B} --hid 384 --ffn dense --seed $s --lr 3e-4 --init ckpt/TQ_d384_s$s.pt --steps 3000 --tag TQ_d384_s$s > runs/TQ_d384_s$s.log 2>&1"
  echo "python3 subj_moe.py ${=B} --hid 384 --ffn moe --experts 8 --seed $s --lr 3e-4 --init ckpt/TQ_m8_s$s.pt --steps 3000 --tag TQ_m8_s$s > runs/TQ_m8_s$s.log 2>&1"
  echo "python3 subj_moe.py ${=B} --hid 384 --ffn moe --experts 88 --seed $s --lr 3e-4 --init ckpt/TQ_m88_s$s.pt --steps 3000 --tag TQ_m88_s$s > runs/TQ_m88_s$s.log 2>&1"
  for i in 0 1 2 3 4 5 6 7; do
    echo "python3 subj_moe.py ${=B} --hid 384 --ffn dense --seed $s --lr 3e-4 --init ckpt/TQ_d384_s$s.pt --steps 375 --train_subj $i --tag TQ_branch_s${s}_$i > runs/TQ_branch_s${s}_$i.log 2>&1"
  done
done
echo "python3 subj_moe.py ${=B} --hid 768 --ffn dense --seed 0 --lr 3e-4 --init ckpt/TQ_d768_s0.pt --steps 3000 --tag TQ_d768_s0 > runs/TQ_d768_s0.log 2>&1"
echo "python3 subj_moe.py ${=B} --hid 3072 --ffn dense --seed 0 --lr 3e-4 --init ckpt/TQ_d3072_s0.pt --steps 3000 --tag TQ_d3072_s0 > runs/TQ_d3072_s0.log 2>&1"
} | xargs -P 2 -S 4096 -I{} zsh -c '{}'
