#!/bin/zsh
# Does the subject shelf still help once the model is trained much longer? Tiny models, seed 0, label fed, two runs at a time (10 GB cap).
# 30,000 steps (3x) for dense 384, MoE 8 and MoE 88; 90,000 steps (9x) for dense 384. Then the no-training shelf comparison on each.
export PATH=/opt/anaconda3/bin:$PATH
rm -f runs/longtrain_done
B="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --hid 384 --seed 0 --out runs/longtrain.jsonl"
{
echo "python3 subj_moe.py ${=B} --ffn moe --experts 88 --steps 30000 --save ckpt/LT_m88_30k.pt --tag LT_m88_30k > runs/LT_m88_30k.log 2>&1"
echo "python3 subj_moe.py ${=B} --ffn dense --steps 30000 --save ckpt/LT_d384_30k.pt --tag LT_d384_30k > runs/LT_d384_30k.log 2>&1"
echo "python3 subj_moe.py ${=B} --ffn moe --experts 8 --steps 30000 --save ckpt/LT_m8_30k.pt --tag LT_m8_30k > runs/LT_m8_30k.log 2>&1"
echo "python3 subj_moe.py ${=B} --ffn dense --steps 90000 --save ckpt/LT_d384_90k.pt --tag LT_d384_90k > runs/LT_d384_90k.log 2>&1"
} | xargs -P 2 -S 4096 -I{} zsh -c '{}'
C="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --hid 384 --eval_seqs 128 --out runs/_test.jsonl --tag _tl"
python3 subj_moe.py ${=C} --ffn moe --experts 8 --load ckpt/TQ_m8_s0.pt --tokloss_out tokloss/lib_tiny_m8.npz > /dev/null 2>&1
python3 subj_moe.py ${=C} --ffn dense --load ckpt/LT_d384_30k.pt --tokloss_out tokloss/lib_tiny_d384_30k.npz > /dev/null 2>&1
python3 subj_moe.py ${=C} --ffn moe --experts 8 --load ckpt/LT_m8_30k.pt --tokloss_out tokloss/lib_tiny_m8_30k.npz > /dev/null 2>&1
python3 subj_moe.py ${=C} --ffn moe --experts 88 --load ckpt/LT_m88_30k.pt --tokloss_out tokloss/lib_tiny_m88_30k.npz > /dev/null 2>&1
python3 subj_moe.py ${=C} --ffn dense --load ckpt/LT_d384_90k.pt --tokloss_out tokloss/lib_tiny_d384_90k.npz > /dev/null 2>&1
LIBMODELS="tiny_d384:3.6,tiny_m8:9.1,tiny_m88:72,tiny_d384_30k:3.6,tiny_m8_30k:9.1,tiny_m88_30k:72,tiny_d384_90k:3.6" \
LIBPAIRS="tiny_d384>tiny_m8,tiny_d384>tiny_m88,tiny_d384_30k>tiny_m8_30k,tiny_d384_30k>tiny_m88_30k,tiny_m8_30k>tiny_m88_30k,tiny_d384_90k>tiny_m88_30k" \
python3 lib_h2h.py > runs/longtrain_h2h.log 2>&1
touch runs/longtrain_done
