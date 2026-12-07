#!/bin/zsh
# plan6b_q.sh, 12-07 13:58: continues plan6_q.sh (same runs, seeds, predictions; see its header). plan6_q.sh set UNPAD=3 for every run,
# which sends tiny MoE-88 training down the per-expert loop (same results, about 7x slower: step 2,000 of 30,000 in 36 min). The seed-0
# references were trained without UNPAD, so this script drops it everywhere except the pruned scoring, which needs it for memory.
# The MoE-8 base (LT_m8_30k_s1, unaffected) keeps running from plan6_q.sh; the MoE-88 base restarts from step 0 here.
export PATH=/opt/anaconda3/bin:$PATH
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.2 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.16 EVAL_BS=8
rm -f runs/plan6_done
until pmset -g batt | grep -q "AC Power" && ! pgrep -f bench_time.py > /dev/null; do sleep 60; done
caffeinate -i -w $$ &
echo "plan6b started $(date)" >> runs/plan6_q.log
B="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --hid 384 --ffn moe --seed 1 --out runs/seed1.jsonl"
C="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --hid 384 --ffn moe --eval_seqs 128 --out runs/_test.jsonl --tag _tl"
python3 subj_moe.py ${=B} --experts 88 --steps 30000 --save ckpt/LT_m88_30k_s1.pt --tag LT_m88_30k_s1 > runs/LT_m88_30k_s1.log 2>&1
while pgrep -f "LT_m8_30k_s1" > /dev/null || [ ! -f ckpt/LT_m8_30k_s1.pt ]; do sleep 30; done
# 2a. MoE 88 generalist, +60,000 mixed steps (as CAP_m88gen_1e-3)
( python3 subj_moe.py ${=B} --experts 88 --init ckpt/LT_m88_30k_s1.pt --lr 1e-3 --steps 60000 --spliced_frac 0 --save ckpt/CAP_m88gen_s1.pt --tag CAP_m88gen_s1 > runs/CAP_m88gen_s1.log 2>&1
  python3 subj_moe.py ${=C} --experts 88 --load ckpt/CAP_m88gen_s1.pt --tokloss_out tokloss/lib_cap_m88gen_s1.npz >> runs/plan6_q.log 2>&1 ) &
# 2b. MoE-8 subject experts (7,500 own-subject steps each), MoE 8 generalist, carved MoE 88
for s in 0 1 2 3 4 5 6 7; do
  python3 subj_moe.py ${=B} --experts 8 --init ckpt/LT_m8_30k_s1.pt --lr 1e-3 --steps 7500 --train_subj $s --save ckpt/CAP_m8sub${s}_s1.pt --tag CAP_m8sub${s}_s1 > runs/CAP_m8sub${s}_s1.log 2>&1
  python3 subj_moe.py ${=C} --experts 8 --load ckpt/CAP_m8sub${s}_s1.pt --tokloss_out tokloss/lib_cap_m8sub${s}_s1.npz >> runs/plan6_q.log 2>&1
done
python3 subj_moe.py ${=B} --experts 8 --init ckpt/LT_m8_30k_s1.pt --lr 1e-3 --steps 60000 --spliced_frac 0 --save ckpt/CAP_m8gen_s1.pt --tag CAP_m8gen_s1 > runs/CAP_m8gen_s1.log 2>&1
python3 subj_moe.py ${=C} --experts 8 --load ckpt/CAP_m8gen_s1.pt --tokloss_out tokloss/lib_cap_m8gen_s1.npz >> runs/plan6_q.log 2>&1
UNPAD=3 PRUNE=8 python3 subj_moe.py ${=C} --experts 88 --load ckpt/LT_m88_30k_s1.pt --tokloss_out tokloss/carve30k_k8_noft_s1.npz > runs/carve_k8_noft_s1.log 2>&1
python3 carve.py runs/carve_k8_noft_s1.log ckpt/LT_m88_30k_s1.pt ckpt/CARVE_init_s1_ >> runs/plan6_q.log 2>&1
for s in 0 1 2 3 4 5 6 7; do
  python3 subj_moe.py ${=B} --experts 8 --init ckpt/CARVE_init_s1_$s.pt --lr 1e-3 --steps 7500 --train_subj $s --save ckpt/CARVE_sub${s}_s1.pt --tag CARVE_sub${s}_s1 > runs/CARVE_sub${s}_s1.log 2>&1
  python3 subj_moe.py ${=C} --experts 8 --load ckpt/CARVE_sub${s}_s1.pt --tokloss_out tokloss/lib_carve_sub${s}_s1.npz >> runs/plan6_q.log 2>&1
done
wait
python3 seed1_an.py > runs/seed1_an.log 2>&1
touch runs/plan6_done
