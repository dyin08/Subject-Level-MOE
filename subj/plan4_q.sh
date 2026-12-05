#!/bin/zsh
# plan4_q.sh, queued 12-05 ~01:30, after plan2_q.sh. Replaces plan3_q.sh (same runs, same predictions) and adds seed replications.
# A. Last-layer walls on real text, Stack Exchange tiny (from plan3_q.sh; prediction there: -0.03 to +0.01, bet -0.01).
# B. Seeds 1 and 2 of the two designs that won at maximum conflict (full width, 2 layers, 32 experts = 4 per subject, CONFLICT=3796),
#    which so far rest on seed 0 alone: walls + always-on shared expert (+0.067 against flat + shared expert) and walls in the last
#    layer only (+0.048 against the plain flat). Four arms per seed: plain flat, flat + shared expert, walls + shared expert, last-layer walls.
#    Written before running: both designs beat their flat rival on every seed; 3-seed means +0.05 +/- 0.02 (shared expert) and
#    +0.04 +/- 0.02 (last layer). Seed noise in the flat arm at full width is about 0.03 (88 experts: seed 0 3.842, seed 1 3.889),
#    so one seed below zero would not by itself kill a design, but a 3-seed mean below +0.01 would.
#    B0 (seed 0 only): last-layer walls + shared expert; additive model predicts +0.02 against the plain flat.
# C. Last-layer walls on real text, languages at mid size (from plan3_q.sh; prediction there: +0.01 to +0.03, bet +0.02).
export PATH=/opt/anaconda3/bin:$PATH
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.45 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4 EVAL_BS=8 UNPAD=3
rm -f runs/plan4_done
while pgrep -f "plan2_q.sh" > /dev/null; do sleep 60; done
caffeinate -i -w $$ &
G="--route group --n_clusters 8"
C="--eval_seqs 128 --out runs/_test.jsonl --tag _tl"
# A. Stack Exchange tiny, walls in layer 1 only; flat = the existing A_flat_s0 checkpoint (same flags and seed)
TS="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --cl_embed lab8 --experts 88"
python3 subj_moe.py ${=TS} ${=C} --load ckpt/A_flat_s0.pt --tokloss_out tokloss/rse_flat_glast.npz >> runs/_tl_plan4.log 2>&1
GLAYERS=1 python3 subj_moe.py ${=TS} ${=G} --steps 10000 --seed 0 --out runs/real.jsonl --save ckpt/RSE_grp_glast.pt --tag RSE_grp_glast > runs/RSE_grp_glast.log 2>&1
GLAYERS=1 python3 subj_moe.py ${=TS} ${=G} ${=C} --load ckpt/RSE_grp_glast.pt --tokloss_out tokloss/rse_grp_glast.npz >> runs/_tl_plan4.log 2>&1
python3 plan4_an.py > runs/plan4_an.log 2>&1
# B. seed replications at maximum conflict
F32="--layers 2 --d 256 --T 256 --bs 24 --hid 512 --ffn moe --experts 32 --cl_embed lab8"
one() {  # $1 tag, $2 tokloss name, $3 seed, rest: flags. Train, save, per-token losses.
  local t=$1 k=$2 s=$3; shift 3
  CONFLICT=3796 python3 subj_moe.py "$@" --steps 9000 --seed $s --out runs/conf.jsonl --save ckpt/$t.pt --tag $t > runs/$t.log 2>&1
  CONFLICT=3796 python3 subj_moe.py "$@" ${=C} --load ckpt/$t.pt --tokloss_out tokloss/$k.npz >> runs/_tl_plan4.log 2>&1
}
# B0. combination, seed 0 only: walls in the last layer only + always-on shared expert in both layers (written before running: if the
#     layer effects and the shared expert's effect add up, +0.02 against the plain flat, i.e. worse than last-layer walls alone (+0.048);
#     above +0.06 would mean the shared expert and last-layer walls fix different things and compound)
export GLAYERS=1 SHEXP=512
one FX32L2G1SH_groups_c3796_s0 fx32l2g1sh_groups_c3796_s0 0 ${=F32} ${=G}
unset GLAYERS SHEXP
python3 plan4_an.py > runs/plan4_an.log 2>&1
for s in 1 2; do
  one FX32L2_flat_c3796_s$s fx32l2_flat_c3796_s$s $s ${=F32}
  export GLAYERS=1
  one FX32L2G1_groups_c3796_s$s fx32l2g1_groups_c3796_s$s $s ${=F32} ${=G}
  unset GLAYERS
  export SHEXP=512
  one FX32L2SH_flat_c3796_s$s fx32l2sh_flat_c3796_s$s $s ${=F32}
  one FX32L2SH_groups_c3796_s$s fx32l2sh_groups_c3796_s$s $s ${=F32} ${=G}
  unset SHEXP
  python3 plan4_an.py > runs/plan4_an.log 2>&1
done
# C. languages, mid size, walls in layer 2 only (of 3)
WM="--d 192 --layers 3 --heads 4 --T 192 --bs 16 --hid 384 --ffn moe --cl_embed lab8 --experts 88 --subjects en,fr,es,de,it,pt,nl,sv"
DATADIR=data_wiki python3 subj_moe.py ${=WM} --steps 10000 --seed 0 --out runs/real.jsonl --save ckpt/RWKM_flat_glast.pt --tag RWKM_flat_glast > runs/RWKM_flat_glast.log 2>&1
DATADIR=data_wiki GLAYERS=2 python3 subj_moe.py ${=WM} ${=G} --steps 10000 --seed 0 --out runs/real.jsonl --save ckpt/RWKM_grp_glast.pt --tag RWKM_grp_glast > runs/RWKM_grp_glast.log 2>&1
DATADIR=data_wiki python3 subj_moe.py ${=WM} ${=C} --load ckpt/RWKM_flat_glast.pt --tokloss_out tokloss/rwkm_flat_glast.npz >> runs/_tl_plan4.log 2>&1
DATADIR=data_wiki GLAYERS=2 python3 subj_moe.py ${=WM} ${=G} ${=C} --load ckpt/RWKM_grp_glast.pt --tokloss_out tokloss/rwkm_grp_glast.npz >> runs/_tl_plan4.log 2>&1
python3 plan4_an.py > runs/plan4_an.log 2>&1
python3 plan2_an.py > runs/plan2_an.log 2>&1
touch runs/plan4_done
