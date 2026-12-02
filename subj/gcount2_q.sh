#!/bin/zsh
# gcount2_q.sh: replaces the rest of gcount_q.sh (same tests, same predictions; see its header) after a memory failure, 12-02 13:55.
# FX88L2_flat_c3796_s0 trained to the end and saved its checkpoint, then ran out of memory in the after-training analysis (the swap
# test forces 32 sequences x 256 tokens through one expert; the dispatch pads all 88 experts to that size, 1.4 GB, over the 8 GB cap).
# Per-token losses (tokloss) exit before that analysis and are unaffected. Fix: EVAL_BS=8 (same losses, a quarter of the memory), and
# the missing RESULT lines are recomputed from the checkpoints. $1 = pid of the groups seed-0 training run started by gcount_q.sh.
export PATH=/opt/anaconda3/bin:$PATH
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.45 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4 EVAL_BS=8
rm -f runs/gcount_done
caffeinate -i -w $$ &
while kill -0 $1 2> /dev/null; do sleep 60; done
G="--route group --n_clusters 8"
C="--eval_seqs 128 --out runs/_test.jsonl --tag _tl"
F="--layers 2 --d 256 --T 256 --bs 24 --hid 512 --ffn moe --experts 88 --cl_embed lab8"
fix() {  # $1 tag, rest: extra flags. Recompute RESULT from the checkpoint if the training log has none.
  local t=$1; shift
  grep -q "^RESULT" runs/$t.log || CONFLICT=3796 python3 subj_moe.py ${=F} "$@" --load ckpt/$t.pt --out runs/conf.jsonl --tag $t >> runs/$t.log 2>&1
}
full() {  # $1 seed
  CONFLICT=3796 python3 subj_moe.py ${=F} --steps 9000 --seed $1 --out runs/conf.jsonl --save ckpt/FX88L2_flat_c3796_s$1.pt --tag FX88L2_flat_c3796_s$1 > runs/FX88L2_flat_c3796_s$1.log 2>&1
  CONFLICT=3796 python3 subj_moe.py ${=F} ${=G} --steps 9000 --seed $1 --out runs/conf.jsonl --save ckpt/FX88L2_groups_c3796_s$1.pt --tag FX88L2_groups_c3796_s$1 > runs/FX88L2_groups_c3796_s$1.log 2>&1
}
tl() {  # $1 seed
  CONFLICT=3796 python3 subj_moe.py ${=F} ${=C} --load ckpt/FX88L2_flat_c3796_s$1.pt --tokloss_out tokloss/fx88l2_flat_c3796_s$1.npz >> runs/_tl_gcount.log 2>&1
  CONFLICT=3796 python3 subj_moe.py ${=F} ${=G} ${=C} --load ckpt/FX88L2_groups_c3796_s$1.pt --tokloss_out tokloss/fx88l2_groups_c3796_s$1.npz >> runs/_tl_gcount.log 2>&1
}
# (1) finish seed 0
fix FX88L2_flat_c3796_s0
fix FX88L2_groups_c3796_s0 ${=G}
tl 0
python3 gcount_an.py > runs/gcount_an.log 2>&1
# (2) tiny model, 32 experts: the pair runs together at 4.4 GB each
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.25 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.2
T="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --experts 32 --cl_embed lab8"
CONFLICT=3700 python3 subj_moe.py ${=T} --steps 10000 --seed 0 --out runs/conf.jsonl --save ckpt/CEILT32_flat_s0.pt --tag CEILT32_flat_s0 > runs/CEILT32_flat_s0.log 2>&1 &
p1=$!
CONFLICT=3700 python3 subj_moe.py ${=T} ${=G} --steps 10000 --seed 0 --out runs/conf.jsonl --save ckpt/CEILT32_grp_s0.pt --tag CEILT32_grp_s0 > runs/CEILT32_grp_s0.log 2>&1 &
p2=$!
wait $p1 $p2  # not a bare wait: caffeinate is also a child and only exits with this script
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.45 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
CONFLICT=3700 python3 subj_moe.py ${=T} ${=C} --load ckpt/CEILT32_flat_s0.pt --tokloss_out tokloss/ceilt32_flat_s0.npz >> runs/_tl_gcount.log 2>&1
CONFLICT=3700 python3 subj_moe.py ${=T} ${=G} ${=C} --load ckpt/CEILT32_grp_s0.pt --tokloss_out tokloss/ceilt32_grp_s0.npz >> runs/_tl_gcount.log 2>&1
python3 gcount_an.py > runs/gcount_an.log 2>&1
# (3) seed 1 only if groups are ahead at seed 0 (paired per-token gap over the 1,024 windows)
if python3 -c "
import numpy as np, sys
f, g = np.load('tokloss/fx88l2_flat_c3796_s0.npz'), np.load('tokloss/fx88l2_groups_c3796_s0.npz')
sys.exit(0 if f['loss'].astype(float).mean() > g['loss'].astype(float).mean() else 1)"; then
  full 1
  fix FX88L2_flat_c3796_s1
  fix FX88L2_groups_c3796_s1 ${=G}
  tl 1
  python3 gcount_an.py > runs/gcount_an.log 2>&1
fi
touch runs/gcount_done
