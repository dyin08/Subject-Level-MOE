#!/bin/zsh
# plan6c_q.sh, 12-07 15:25: continues plan6b_q.sh (same runs, seeds, predictions; see plan6_q.sh's header), re-ordered. plan6b ran the
# MoE-88 base in the foreground and started the MoE-8 chain (2b) only after it, leaving the GPU half idle once the MoE-8 base finished
# (15:22). Here 2b starts at once; 2a and the carving wait for the MoE-88 base (LT_m88_30k_s1), which keeps running from plan6b as its own
# process. Same commands and settings as plan6b.
export PATH=/opt/anaconda3/bin:$PATH
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.2 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.16 EVAL_BS=8
rm -f runs/plan6_done
until pmset -g batt | grep -q "AC Power" && ! pgrep -f bench_time.py > /dev/null; do sleep 60; done
caffeinate -i -w $$ &
echo "plan6c started $(date)" >> runs/plan6_q.log
B="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --hid 384 --ffn moe --seed 1 --out runs/seed1.jsonl"
C="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --hid 384 --ffn moe --eval_seqs 128 --out runs/_test.jsonl --tag _tl"
base88() { while pgrep -f "tag LT_m88_30k_s1" > /dev/null || [ ! -f ckpt/LT_m88_30k_s1.pt ]; do sleep 60; done; }
# 2a. MoE 88 generalist, +60,000 mixed steps (as CAP_m88gen_1e-3)
( base88
  python3 subj_moe.py ${=B} --experts 88 --init ckpt/LT_m88_30k_s1.pt --lr 1e-3 --steps 60000 --spliced_frac 0 --save ckpt/CAP_m88gen_s1.pt --tag CAP_m88gen_s1 > runs/CAP_m88gen_s1.log 2>&1
  python3 subj_moe.py ${=C} --experts 88 --load ckpt/CAP_m88gen_s1.pt --tokloss_out tokloss/lib_cap_m88gen_s1.npz >> runs/plan6_q.log 2>&1 ) &
# 2b. MoE-8 subject experts (7,500 own-subject steps each), MoE 8 generalist, carved MoE 88
for s in 0 1 2 3 4 5 6 7; do
  python3 subj_moe.py ${=B} --experts 8 --init ckpt/LT_m8_30k_s1.pt --lr 1e-3 --steps 7500 --train_subj $s --save ckpt/CAP_m8sub${s}_s1.pt --tag CAP_m8sub${s}_s1 > runs/CAP_m8sub${s}_s1.log 2>&1
  python3 subj_moe.py ${=C} --experts 8 --load ckpt/CAP_m8sub${s}_s1.pt --tokloss_out tokloss/lib_cap_m8sub${s}_s1.npz >> runs/plan6_q.log 2>&1
done
python3 subj_moe.py ${=B} --experts 8 --init ckpt/LT_m8_30k_s1.pt --lr 1e-3 --steps 60000 --spliced_frac 0 --save ckpt/CAP_m8gen_s1.pt --tag CAP_m8gen_s1 > runs/CAP_m8gen_s1.log 2>&1
python3 subj_moe.py ${=C} --experts 8 --load ckpt/CAP_m8gen_s1.pt --tokloss_out tokloss/lib_cap_m8gen_s1.npz >> runs/plan6_q.log 2>&1
base88
UNPAD=3 PRUNE=8 python3 subj_moe.py ${=C} --experts 88 --load ckpt/LT_m88_30k_s1.pt --tokloss_out tokloss/carve30k_k8_noft_s1.npz > runs/carve_k8_noft_s1.log 2>&1
python3 carve.py runs/carve_k8_noft_s1.log ckpt/LT_m88_30k_s1.pt ckpt/CARVE_init_s1_ >> runs/plan6_q.log 2>&1
for s in 0 1 2 3 4 5 6 7; do
  python3 subj_moe.py ${=B} --experts 8 --init ckpt/CARVE_init_s1_$s.pt --lr 1e-3 --steps 7500 --train_subj $s --save ckpt/CARVE_sub${s}_s1.pt --tag CARVE_sub${s}_s1 > runs/CARVE_sub${s}_s1.log 2>&1
  python3 subj_moe.py ${=C} --experts 8 --load ckpt/CARVE_sub${s}_s1.pt --tokloss_out tokloss/lib_carve_sub${s}_s1.npz >> runs/plan6_q.log 2>&1
done
wait
python3 seed1_an.py > runs/seed1_an.log 2>&1
touch runs/plan6_done
