#!/bin/zsh
# 32 fine-grained subjects (Stack Exchange sites), tiny model, 96 experts, 10,000 steps, label fed.
# flat = every expert open; mixed = 32 shared + 2 private per subject (same parameters).
export DATADIR=data_fine
B="--subjects math,physics,biology,chemistry,cs,law,history,cooking,music,philosophy,academia,travel,judaism,workplace,money,ux,crypto,photo,christianity,graphicdesign,datascience,aviation,dsp,movies,puzzling,politics,space,mechanics,english,scifi,diy,worldbuilding --d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --experts 96 --cl_embed lab32 --steps 10000 --out runs/fine.jsonl"
G="--route group --n_clusters 32"
for s in 0 1; do
python3 subj_moe.py ${=B} --seed $s --tag FL_flat_s$s > runs/FL_flat_s$s.log 2>&1 &
GSHARE=32 python3 subj_moe.py ${=B} ${=G} --seed $s --tag FL_mixed_s$s > runs/FL_mixed_s$s.log 2>&1 &
wait
done
python3 subj_moe.py ${=B/--cl_embed lab32/} --seed 0 --tag FL_flat_nolabel > runs/FL_flat_nolabel.log 2>&1 &
GSHARE=64 python3 subj_moe.py ${=B} ${=G} --seed 0 --tag FL_mixed64 > runs/FL_mixed64.log 2>&1 &
wait
