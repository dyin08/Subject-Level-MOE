#!/bin/zsh
# Upcycling rival (summary.md Phase 23). The 30,000-step dense general model (the subject experts' starting point) becomes a per-token
# MoE 8: its feed-forward layer copied into all 8 experts, fresh router (UPCYCLE=1 in subj_moe.py; output x1 at the start, so it scores
# exactly as the dense model, 3.8605 on the check). Then +60,000 mixed steps, whole windows, lr 1e-3 then 3e-4, like every other arm.
# One run at a time: it shares the machine with capmid_q.sh's two mid-size runs (3 GB each; this one 3 GB; 10 GB cap).
export PATH=/opt/anaconda3/bin:$PATH
rm -f runs/upc_done
caffeinate -i -w $$ &
until pmset -g batt | grep -q "AC Power"; do sleep 120; done
export UPCYCLE=1
B="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --hid 384 --ffn moe --experts 8 --seed 0 --out runs/upc.jsonl"
C="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --hid 384 --ffn moe --experts 8 --eval_seqs 128 --out runs/_test.jsonl --tag _tl"
for lr in 1e-3 3e-4; do
  python3 subj_moe.py ${=B} --init ckpt/LT_d384_30k.pt --lr $lr --steps 60000 --spliced_frac 0 --save ckpt/UPC_m8gen_$lr.pt --tag UPC_m8gen_$lr > runs/UPC_m8gen_$lr.log 2>&1
  python3 subj_moe.py ${=C} --load ckpt/UPC_m8gen_$lr.pt --tokloss_out tokloss/lib_upc_m8gen_$lr.npz > /dev/null 2>&1
  python3 upc_an.py > runs/upc_an.log 2>&1
done
touch runs/upc_done
