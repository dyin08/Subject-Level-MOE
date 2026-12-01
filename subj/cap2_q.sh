#!/bin/zsh
# Phase 23 rival check (see summary.md). Never two MoE 88 runs at once (10 GB cap).
export PATH=/opt/anaconda3/bin:$PATH
rm -f runs/cap2_done
until pmset -g batt | grep -q "AC Power"; do sleep 120; done
B="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --hid 384 --ffn moe --seed 0 --out runs/cap2.jsonl"
{
echo "python3 subj_moe.py ${=B} --experts 88 --init ckpt/LT_m88_30k.pt --lr 1e-3 --steps 60000 --spliced_frac 0 --save ckpt/CAP_m88gen_1e-3.pt --tag CAP_m88gen_1e-3 > runs/CAP_m88gen_1e-3.log 2>&1"
echo "python3 subj_moe.py ${=B} --experts 8 --init ckpt/LT_m8_30k.pt --lr 1e-3 --steps 60000 --spliced_frac 0 --save ckpt/CAP_m8gen_1e-3.pt --tag CAP_m8gen_1e-3 > runs/CAP_m8gen_1e-3.log 2>&1"
echo "python3 subj_moe.py ${=B} --experts 8 --init ckpt/LT_m8_30k.pt --lr 3e-4 --steps 60000 --spliced_frac 0 --save ckpt/CAP_m8gen_3e-4.pt --tag CAP_m8gen_3e-4 > runs/CAP_m8gen_3e-4.log 2>&1"
for s in 0 1 2 3 4 5 6 7; do
  echo "python3 subj_moe.py ${=B} --experts 8 --init ckpt/LT_m8_30k.pt --lr 1e-3 --steps 7500 --train_subj $s --save ckpt/CAP_m8sub${s}_1e-3.pt --tag CAP_m8sub${s}_1e-3 > runs/CAP_m8sub${s}_1e-3.log 2>&1"
done
} | xargs -P 2 -S 4096 -I{} zsh -c '{}'
C="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --hid 384 --ffn moe --eval_seqs 128 --out runs/_test.jsonl --tag _tl"
python3 subj_moe.py ${=C} --experts 88 --load ckpt/CAP_m88gen_1e-3.pt --tokloss_out tokloss/lib_cap_m88gen_1e-3.npz > /dev/null 2>&1
for lr in 1e-3 3e-4; do python3 subj_moe.py ${=C} --experts 8 --load ckpt/CAP_m8gen_$lr.pt --tokloss_out tokloss/lib_cap_m8gen_$lr.npz > /dev/null 2>&1; done
for s in 0 1 2 3 4 5 6 7; do python3 subj_moe.py ${=C} --experts 8 --load ckpt/CAP_m8sub${s}_1e-3.pt --tokloss_out tokloss/lib_cap_m8sub${s}_1e-3.npz > /dev/null 2>&1; done
python3 cap2_an.py > runs/cap2_an.log 2>&1
touch runs/cap2_done
