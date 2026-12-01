#!/bin/zsh
# Language data: soft subject experts. Same 40 shared + 6 private layout, but other languages' private experts are
# handicapped (router logit -3) instead of forbidden; "softb" also learns a per-language router bias (+704 parameters per layer).
while pgrep -f "master_q.sh|wk3_q.sh" > /dev/null; do sleep 60; done
export DATADIR=data_wiki GSHARE=40 GSOFT=3
B="--subjects en,fr,es,de,it,pt,nl,sv --d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --experts 88 --cl_embed lab8 --steps 10000 --out runs/wiki.jsonl --route group --n_clusters 8"
for s in 0 1 2; do
python3 subj_moe.py ${=B} --seed $s --tag WK_soft_s$s > runs/WK_soft_s$s.log 2>&1 &
GBIAS=1 python3 subj_moe.py ${=B} --seed $s --tag WK_softb_s$s > runs/WK_softb_s$s.log 2>&1 &
wait
done
