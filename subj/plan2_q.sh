#!/bin/zsh
# plan2_q.sh, queued 12-02 ~22:30, after plan1_q.sh (summary.md "Queued 12-02: plan 2"; predictions also in theory.md section 9).
# 1. Copying mechanism: save each token's expert in the full-width flat (aux 0.01), balanced flat (aux 0.05) and walled checkpoints;
#    routes_an.py checks whether flat models serve copying through a few busy shared experts (predictions in its header).
# 3a. Equal resident memory on real text: MoE 88 (tiny, 90k steps) cut to each subject's 8 / 16 / 32 most-used experts per layer, no
#    training, against the MoE-8 subject experts (2.3M resident; k = 8 is the same memory). Written before running: k = 8 costs MoE 88
#    0.10 or more, so the subject experts beat it by 0.08 or more at equal memory; k = 32 is within 0.03 of the full MoE 88.
# 4. Real text with the walls design that won tonight (plan1 (2) or (3), chosen automatically; skipped if none beat flat by 0.01 at full
#    conflict). Stack Exchange tiny and languages at mid size, 88 experts (11 per subject), flat = the same design without walls.
#    Written before running: the design at least halves the walls' real-text deficit on Stack Exchange (all-private walls lost 0.163),
#    but does not win there; on languages it wins by 0.01 to 0.03 (mixed walls won 3 of 4 tiny seeds and lost 0.020 at mid size).
# 2. 16 private experts per subject (128 experts), full width 2L, CONFLICT=3796: theory.md section 8 predicts walls +0.020, repeated
#    targets -0.014 (the law was fitted on 4 and 11 per subject, seed 0).
# 3b. Fair inference timing (idle machine on AC): fixed-capacity dispatch (no GPU sync) and the training's padded dispatch next to the
#    old loop, MoE 8 / 11 / 88, tiny and full width. theory.md section 4 predicts GPU MoE88/MoE8 <= 1.2 at batch >= 16 with no per-expert
#    sync; MoE 11 (one subject's walled group served alone) about as fast as MoE 8.
export PATH=/opt/anaconda3/bin:$PATH
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.45 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4 EVAL_BS=8 UNPAD=3
rm -f runs/plan2_done
while pgrep -f "plan1_q.sh" > /dev/null; do sleep 60; done
caffeinate -i -w $$ &
mkdir -p routes
G="--route group --n_clusters 8"
C="--eval_seqs 128 --out runs/_test.jsonl --tag _tl"
# 1. routes
F="--layers 2 --d 256 --T 256 --bs 24 --hid 512 --ffn moe --cl_embed lab8"
rt() {  # $1 checkpoint tag, $2 experts, rest: arm flags
  local t=$1 e=$2; shift 2
  ROUTES_OUT=routes/$t.npz CONFLICT=3796 python3 subj_moe.py ${=F} --experts $e "$@" ${=C} --load ckpt/$t.pt --tokloss_out tokloss/_tmp_routes.npz >> runs/_routes.log 2>&1
}
rt FX88L2_flat_c3796_s0 88
rt FX88L2_flat_aux05_c3796_s0 88
rt FX88L2_groups_c3796_s0 88 ${=G}
rt FX32L2_flat_c3796_s0 32
rt FX32L2_groups_c3796_s0 32 ${=G}
rm -f tokloss/_tmp_routes.npz
python3 routes_an.py > runs/routes_an.log 2>&1
# 3a. pruned MoE 88 (evaluation only)
PC="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --hid 384 --ffn moe --experts 88"
for k in 8 16 32; do
  PRUNE=$k python3 subj_moe.py ${=PC} ${=C} --load ckpt/CAP_m88gen_1e-3.pt --tokloss_out tokloss/prune_m88_k$k.npz > runs/prune_m88_k$k.log 2>&1
done
python3 plan2_an.py > runs/plan2_an.log 2>&1
# 4. real text with tonight's best design
python3 - > runs/plan2_design.log 2>&1 <<'EOF'
import numpy as np, os
def gap(a, b):
    if not all(os.path.exists(f"tokloss/{k}.npz") for k in (a, b)): return None
    return round(float(np.load(f"tokloss/{a}.npz")["loss"].astype(float).mean() - np.load(f"tokloss/{b}.npz")["loss"].astype(float).mean()), 4)
g = {"shexp": gap("fx32l2sh_flat_c3796_s0", "fx32l2sh_groups_c3796_s0"), "g0": gap("fx32l2_flat_c3796_s0", "fx32l2g0_groups_c3796_s0"),
     "glast": gap("fx32l2_flat_c3796_s0", "fx32l2g1_groups_c3796_s0")}
ok = [(v, k) for k, v in g.items() if v is not None]
best = max(ok) if ok else (None, "none")
print(f"walls minus flat at full conflict, 4 per subject (+ = walls better): {g}; chosen: {best[1] if best[0] is not None and best[0] >= 0.01 else 'none'}")
EOF
design=$(sed -n 's/.*chosen: //p' runs/plan2_design.log)
if [[ $design != none && -n $design ]]; then
  case $design in
    shexp) FE1="SHEXP=384"; GE1="SHEXP=384"; FE2="SHEXP=384"; GE2="SHEXP=384";;
    g0)    FE1="";          GE1="GLAYERS=0"; FE2="";          GE2="GLAYERS=0";;
    glast) FE1="";          GE1="GLAYERS=1"; FE2="";          GE2="GLAYERS=2";;
  esac
  # Stack Exchange tiny, pair together at 4.4 GB each
  export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.25 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.2
  TS="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --cl_embed lab8 --experts 88"
  env ${=FE1} python3 subj_moe.py ${=TS} --steps 10000 --seed 0 --out runs/real.jsonl --save ckpt/RSE_flat_$design.pt --tag RSE_flat_$design > runs/RSE_flat_$design.log 2>&1 &
  p1=$!
  env ${=GE1} python3 subj_moe.py ${=TS} ${=G} --steps 10000 --seed 0 --out runs/real.jsonl --save ckpt/RSE_grp_$design.pt --tag RSE_grp_$design > runs/RSE_grp_$design.log 2>&1 &
  p2=$!
  wait $p1 $p2  # not a bare wait: caffeinate is also a child
  export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.45 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
  env ${=FE1} python3 subj_moe.py ${=TS} ${=C} --load ckpt/RSE_flat_$design.pt --tokloss_out tokloss/rse_flat_$design.npz >> runs/_tl_plan2.log 2>&1
  env ${=GE1} python3 subj_moe.py ${=TS} ${=G} ${=C} --load ckpt/RSE_grp_$design.pt --tokloss_out tokloss/rse_grp_$design.npz >> runs/_tl_plan2.log 2>&1
  # languages, mid size (WKM settings), one at a time
  WM="--d 192 --layers 3 --heads 4 --T 192 --bs 16 --hid 384 --ffn moe --cl_embed lab8 --experts 88 --subjects en,fr,es,de,it,pt,nl,sv"
  DATADIR=data_wiki env ${=FE2} python3 subj_moe.py ${=WM} --steps 10000 --seed 0 --out runs/real.jsonl --save ckpt/RWKM_flat_$design.pt --tag RWKM_flat_$design > runs/RWKM_flat_$design.log 2>&1
  DATADIR=data_wiki env ${=GE2} python3 subj_moe.py ${=WM} ${=G} --steps 10000 --seed 0 --out runs/real.jsonl --save ckpt/RWKM_grp_$design.pt --tag RWKM_grp_$design > runs/RWKM_grp_$design.log 2>&1
  DATADIR=data_wiki env ${=FE2} python3 subj_moe.py ${=WM} ${=C} --load ckpt/RWKM_flat_$design.pt --tokloss_out tokloss/rwkm_flat_$design.npz >> runs/_tl_plan2.log 2>&1
  DATADIR=data_wiki env ${=GE2} python3 subj_moe.py ${=WM} ${=G} ${=C} --load ckpt/RWKM_grp_$design.pt --tokloss_out tokloss/rwkm_grp_$design.npz >> runs/_tl_plan2.log 2>&1
  python3 plan2_an.py > runs/plan2_an.log 2>&1
fi
# 2. 16 private experts per subject
F128="--layers 2 --d 256 --T 256 --bs 24 --hid 512 --ffn moe --experts 128 --cl_embed lab8"
one() {  # $1 tag, $2 tokloss name, rest: flags
  local t=$1 k=$2; shift 2
  CONFLICT=3796 python3 subj_moe.py "$@" --steps 9000 --seed 0 --out runs/conf.jsonl --save ckpt/$t.pt --tag $t > runs/$t.log 2>&1
  CONFLICT=3796 python3 subj_moe.py "$@" ${=C} --load ckpt/$t.pt --tokloss_out tokloss/$k.npz >> runs/_tl_plan2.log 2>&1
}
one FX128L2_flat_c3796_s0 fx128l2_flat_c3796_s0 ${=F128}
one FX128L2_groups_c3796_s0 fx128l2_groups_c3796_s0 ${=F128} ${=G}
python3 plan2_an.py > runs/plan2_an.log 2>&1
# 3b. fair inference timing: idle machine on AC, no allocator cap (as the earlier benchmarks)
until pmset -g batt | grep -q "AC Power"; do sleep 120; done
pmset -g batt | tail -1 > runs/bench2_power.log
unset PYTORCH_MPS_HIGH_WATERMARK_RATIO PYTORCH_MPS_LOW_WATERMARK_RATIO
for dev in mps cpu; do
  BB=1,16,64,256 BE=8,11,88 BMODES=dispatch,padded,capacity python3 bench_time.py $dev > runs/bench2_$dev.jsonl 2> runs/bench2_$dev.err
  BD=256 BL=2 BT=256 BH=512 BB=1,16,64 BE=8,11,88 BMODES=padded,capacity python3 bench_time.py $dev > runs/bench2full_$dev.jsonl 2> runs/bench2full_$dev.err
done
python3 plan2_an.py > runs/plan2_an.log 2>&1
touch runs/plan2_done
