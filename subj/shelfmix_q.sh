#!/bin/zsh
# Does a model trained WITH its subject shelf beat the same model with the shelf added afterwards?
# Tiny dense 384, label fed, same recipe and seeds as the existing ordinary runs (TQ_d384_s0 / s1 at 10,000 steps, LT_d384_30k at
# 30,000 steps); the only change is the training loss (SHELFMIX=1: loss on the blend of model and shelf, shelf counts leaving out the
# training window's neighbourhood). Both arms are then scored the same way: model alone, and with the pruned shelf blended in by the
# same cross-fitted weights (lib_h2h.py), on the same 1,024 validation windows. Two runs at a time (10 GB cap).
# Waits for mains power before starting, so it never drains the battery.
export PATH=/opt/anaconda3/bin:$PATH
rm -f runs/shelfmix_done
until pmset -g batt | grep -q "AC Power"; do sleep 120; done
B="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --hid 384 --ffn dense --out runs/shelfmix.jsonl"
{
echo "SHELFMIX=1 python3 subj_moe.py ${=B} --seed 0 --steps 30000 --save ckpt/SM_d384_30k.pt --tag SM_d384_30k > runs/SM_d384_30k.log 2>&1"
echo "SHELFMIX=1 python3 subj_moe.py ${=B} --seed 0 --steps 10000 --save ckpt/SM_d384_s0.pt --tag SM_d384_s0 > runs/SM_d384_s0.log 2>&1"
echo "SHELFMIX=1 python3 subj_moe.py ${=B} --seed 1 --steps 10000 --save ckpt/SM_d384_s1.pt --tag SM_d384_s1 > runs/SM_d384_s1.log 2>&1"
} | xargs -P 2 -S 4096 -I{} zsh -c '{}'
C="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --hid 384 --ffn dense --eval_seqs 128 --out runs/_test.jsonl --tag _tl"
for m in s0 s1 30k; do python3 subj_moe.py ${=C} --load ckpt/SM_d384_$m.pt --tokloss_out tokloss/lib_tiny_d384sm_$m.npz > /dev/null 2>&1; done
LIBMODELS="tiny_d384:3.6,tiny_d384sm_s0:3.6,tiny_d384_s1:3.6,tiny_d384sm_s1:3.6,tiny_d384_30k:3.6,tiny_d384sm_30k:3.6,tiny_m88_30k:72" \
LIBPAIRS="tiny_d384_30k>tiny_m88_30k,tiny_d384sm_30k>tiny_m88_30k" \
LIBBOTH="tiny_d384sm_s0>tiny_d384,tiny_d384sm_s1>tiny_d384_s1,tiny_d384sm_30k>tiny_d384_30k" \
python3 lib_h2h.py > runs/shelfmix_h2h.log 2>&1
python3 shelfmix_an.py "tiny_d384>tiny_d384sm_s0" "tiny_d384_s1>tiny_d384sm_s1" "tiny_d384_30k>tiny_d384sm_30k" >> runs/shelfmix_h2h.log 2>&1
touch runs/shelfmix_done
