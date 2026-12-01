#!/bin/zsh
# Memory cap: total under 10 GB. Full-size and mid-size runs go one at a time; tiny runs in pairs.
# All pairs: same parameters, same steps, label fed to both arms.
while pgrep -f "tag CEIL_flat" > /dev/null; do sleep 60; done
CONFLICT=3700 python3 subj_moe.py --layers 4 --d 256 --T 256 --bs 24 --hid 512 --ffn moe --experts 32 --cl_embed lab8 --steps 9000 --seed 0 --out runs/conf.jsonl --route group --n_clusters 8 --tag CEIL_grp > runs/CEIL_grp.log 2>&1
T="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --cl_embed lab8 --steps 10000"
G="--route group --n_clusters 8"
# 1. tiny model, maximum constructed conflict: extends the conflict dose curve (0/100/500/1000/2000 -> 3700)
CONFLICT=3700 python3 subj_moe.py ${=T} --experts 88 --seed 0 --out runs/conf.jsonl --tag CEILT_flat > runs/CEILT_flat.log 2>&1 &
CONFLICT=3700 python3 subj_moe.py ${=T} --experts 88 --seed 0 --out runs/conf.jsonl ${=G} --tag CEILT_grp > runs/CEILT_grp.log 2>&1 &
wait
# 2. languages, 24 experts: seeds 2 and 3 to settle the split result
export DATADIR=data_wiki
W="--subjects en,fr,es,de,it,pt,nl,sv --out runs/wiki.jsonl"
for s in 2 3; do
python3 subj_moe.py ${=T} ${=W} --experts 24 --seed $s --tag WKS_flat_s$s > runs/WKS_flat_s$s.log 2>&1 &
GSHARE=8 python3 subj_moe.py ${=T} ${=W} --experts 24 ${=G} --seed $s --tag WKS_mix8_s$s > runs/WKS_mix8_s$s.log 2>&1 &
wait
done
# 3. languages, mid-size model (3 layers, d192, 88 experts): where between tiny and full does the win flip?
M="--d 192 --layers 3 --heads 4 --T 192 --bs 16 --hid 384 --ffn moe --cl_embed lab8 --steps 10000 --experts 88 --seed 0"
python3 subj_moe.py ${=M} ${=W} --tag WKM_flat > runs/WKM_flat.log 2>&1
GSHARE=16 python3 subj_moe.py ${=M} ${=W} ${=G} --tag WKM_mix16 > runs/WKM_mix16.log 2>&1 &
wait
