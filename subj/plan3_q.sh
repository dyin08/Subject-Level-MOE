#!/bin/zsh
# plan3_q.sh, queued 12-03 ~11:00, after plan2_q.sh: last-layer walls on real text.
# At maximum conflict (full width, 4 per subject) walls only in the last layer won by +0.048 (repeated targets +0.100), while walls in
# every layer lost and the shared-expert walls that won there (+0.067) lost on Stack Exchange (-0.099, mostly on new targets).
# Here: walls (11 private experts per subject) only in the last layer, early layers open to all, against the plain flat 88-expert MoE.
# Stack Exchange tiny (2 layers: GLAYERS=1; flat = the existing A_flat_s0 checkpoint, same flags and seed, scored here) and languages
# at mid size (WKM settings, 3 layers: GLAYERS=2; flat trained here). Seed 0.
# Written before running: Stack Exchange between -0.03 and +0.01 (much better than -0.099 / -0.163 for walls everywhere, because the
# shared early layers keep what subjects have in common), bet -0.01; languages +0.01 to +0.03 (mixed walls everywhere lost 0.020 at
# mid size), bet +0.02. A languages win would be the first equal-step win of subject walls on natural text at mid size.
export PATH=/opt/anaconda3/bin:$PATH
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.45 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4 EVAL_BS=8 UNPAD=3
rm -f runs/plan3_done
while pgrep -f "plan2_q.sh" > /dev/null; do sleep 60; done
caffeinate -i -w $$ &
G="--route group --n_clusters 8"
C="--eval_seqs 128 --out runs/_test.jsonl --tag _tl"
# Stack Exchange tiny
TS="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --cl_embed lab8 --experts 88"
python3 subj_moe.py ${=TS} ${=C} --load ckpt/A_flat_s0.pt --tokloss_out tokloss/rse_flat_glast.npz >> runs/_tl_plan3.log 2>&1
GLAYERS=1 python3 subj_moe.py ${=TS} ${=G} --steps 10000 --seed 0 --out runs/real.jsonl --save ckpt/RSE_grp_glast.pt --tag RSE_grp_glast > runs/RSE_grp_glast.log 2>&1
GLAYERS=1 python3 subj_moe.py ${=TS} ${=G} ${=C} --load ckpt/RSE_grp_glast.pt --tokloss_out tokloss/rse_grp_glast.npz >> runs/_tl_plan3.log 2>&1
python3 plan2_an.py > runs/plan2_an.log 2>&1
# languages, mid size
WM="--d 192 --layers 3 --heads 4 --T 192 --bs 16 --hid 384 --ffn moe --cl_embed lab8 --experts 88 --subjects en,fr,es,de,it,pt,nl,sv"
DATADIR=data_wiki python3 subj_moe.py ${=WM} --steps 10000 --seed 0 --out runs/real.jsonl --save ckpt/RWKM_flat_glast.pt --tag RWKM_flat_glast > runs/RWKM_flat_glast.log 2>&1
DATADIR=data_wiki GLAYERS=2 python3 subj_moe.py ${=WM} ${=G} --steps 10000 --seed 0 --out runs/real.jsonl --save ckpt/RWKM_grp_glast.pt --tag RWKM_grp_glast > runs/RWKM_grp_glast.log 2>&1
DATADIR=data_wiki python3 subj_moe.py ${=WM} ${=C} --load ckpt/RWKM_flat_glast.pt --tokloss_out tokloss/rwkm_flat_glast.npz >> runs/_tl_plan3.log 2>&1
DATADIR=data_wiki GLAYERS=2 python3 subj_moe.py ${=WM} ${=G} ${=C} --load ckpt/RWKM_grp_glast.pt --tokloss_out tokloss/rwkm_grp_glast.npz >> runs/_tl_plan3.log 2>&1
python3 plan2_an.py > runs/plan2_an.log 2>&1
touch runs/plan3_done
