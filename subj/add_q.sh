#!/bin/zsh
# ADD-A-SUBJECT test (tiny model). Stage 1: 10,000 steps on the 8 subjects, 88 experts + label: flat (A_flat) and
# mixed = 40 shared + 6 private per subject (A_mix). Stage 2: music arrives. Every arm grows to 94 experts (6 new),
# 1,500 steps at lr 3e-4, same parameters, label fed:
#   *_only : train everything on music only            *_rep : train everything, half music / half old subjects
#   *_frz  : train only the 6 new experts (+ their router rows and the music label embedding) on music only
# In the mixed model the 6 new experts are music's private group. Read-out: loss on music and on the old 8 subjects.
# Then: seeds 1,2 of flat vs mixed on the original data; third seed of the label-fed per-token professor.
while pgrep -f "wiki_q.sh" > /dev/null || pgrep -f "tag (LONG|WK)_" > /dev/null; do sleep 60; done
B="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --cl_embed lab8 --out runs/add.jsonl"
G8="--route group --n_clusters 8"; G9="--route group --n_clusters 9"
S9="--subjects math,physics,biology,chemistry,cs,law,history,cooking,music --experts 94 --steps 1500 --lr 3e-4 --spliced_frac 0"
for s in 0 1; do
  python3 subj_moe.py ${=B} --experts 88 --steps 10000 --seed $s --tag A_flat_s$s --save ckpt/A_flat_s$s.pt > runs/A_flat_s$s.log 2>&1 &
  GSHARE=40 python3 subj_moe.py ${=B} ${=G8} --experts 88 --steps 10000 --seed $s --tag A_mix_s$s --save ckpt/A_mix_s$s.pt > runs/A_mix_s$s.log 2>&1 &
  wait
  F="${B} ${S9} --seed $s --init ckpt/A_flat_s$s.pt"; M="${B} ${S9} ${G9} --seed $s --init ckpt/A_mix_s$s.pt"
  python3 subj_moe.py ${=F} --train_subj 8 --tag A_flat_only_s$s > runs/A_flat_only_s$s.log 2>&1 &
  GSHARE=40 python3 subj_moe.py ${=M} --train_subj 8 --tag A_mix_only_s$s > runs/A_mix_only_s$s.log 2>&1 &
  wait
  NEWP=0.5 python3 subj_moe.py ${=F} --tag A_flat_rep_s$s > runs/A_flat_rep_s$s.log 2>&1 &
  NEWP=0.5 GSHARE=40 python3 subj_moe.py ${=M} --tag A_mix_rep_s$s > runs/A_mix_rep_s$s.log 2>&1 &
  wait
  FREEZE_OLD=1 python3 subj_moe.py ${=F} --train_subj 8 --tag A_flat_frz_s$s > runs/A_flat_frz_s$s.log 2>&1 &
  FREEZE_OLD=1 GSHARE=40 python3 subj_moe.py ${=M} --train_subj 8 --tag A_mix_frz_s$s > runs/A_mix_frz_s$s.log 2>&1 &
  wait
done
# the stage-1 runs above double as seeds 0,1 of flat vs mixed on the original data; add seed 2 and the professor control
python3 subj_moe.py ${=B} --experts 88 --steps 10000 --seed 2 --tag A_flat_s2 > runs/A_flat_s2.log 2>&1 &
GSHARE=40 python3 subj_moe.py ${=B} ${=G8} --experts 88 --steps 10000 --seed 2 --tag A_mix_s2 > runs/A_mix_s2.log 2>&1 &
wait
python3 subj_moe.py --d 128 --layers 2 --heads 4 --T 128 --steps 10000 --bs 16 --hid 384 --prof --budget 0.2 --subj_hid 128 --out_subj token --cl_embed lab8 --seed 2 --tag GP_tokL128_s2 --out runs/tiny10k_gpu.jsonl > runs/GP_tokL128_s2.log 2>&1
