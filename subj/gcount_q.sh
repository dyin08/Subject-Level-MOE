#!/bin/zsh
# gcount_q.sh, queued 12-02 (summary.md Phase 14). Is the number of private experts per subject what decides whether walls pay?
# Known: tiny model, 88 experts (11 per subject), CONFLICT=3700: groups beat flat by about 0.11 on 3 seeds (CEILT_*).
#        full width with 2 layers, 32 experts (4 per subject), CONFLICT=3796: groups lose by 0.053 (FX32L2_*); 4 layers lose by 0.056.
#        Depth is ruled out (bdepth_q.sh); width 256 on the tiny model kept most of the win (WIDE_*, 0.063 at CONFLICT=2000).
# Each test changes one thing, the expert count, so each subject's group size moves between 4 and 11:
# (1) full width, 2 layers, 88 experts (11 per subject), CONFLICT=3796, seed 0. Otherwise identical to FX32L2_*.
# (2) tiny model, 32 experts (4 per subject), CONFLICT=3700, seed 0. Otherwise identical to CEILT_*.
# (3) only if (1) has groups ahead: (1) again with seed 1 (full-size seed noise is about 0.02-0.03).
# Written before running: if group size is the cause, (1) groups beat flat by 0.03 or more and (2) the tiny win falls below 0.03 or
# reverses. If (1) still loses and (2) still wins by 0.08 or more, group size is not the cause; context 256, hidden 512 and batch 24
# are what is left. Bet: (1) groups win by about 0.04; (2) the tiny win halves to about 0.05 (the narrow tiny model also favours walls).
# Memory (cap 10 GB total, 24 GB machine): uncapped, the 88-expert full-size pair took 17 + 10 GB (the dispatch pads every expert to the
# busiest one; the GPU allocator also caches). Capped at 4.4 GB each, flat ran out of memory. So the full-size runs go one at a time
# with the GPU allocator capped at 0.45 x 17.8 = 8.0 GB; the tiny pair runs together at 0.25 x 17.8 = 4.4 GB each.
export PATH=/opt/anaconda3/bin:$PATH
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.45 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
rm -f runs/gcount_done
caffeinate -i -w $$ &
G="--route group --n_clusters 8"
C="--eval_seqs 128 --out runs/_test.jsonl --tag _tl"
F="--layers 2 --d 256 --T 256 --bs 24 --hid 512 --ffn moe --experts 88 --cl_embed lab8"
full() {  # $1 seed
  CONFLICT=3796 python3 subj_moe.py ${=F} --steps 9000 --seed $1 --out runs/conf.jsonl --save ckpt/FX88L2_flat_c3796_s$1.pt --tag FX88L2_flat_c3796_s$1 > runs/FX88L2_flat_c3796_s$1.log 2>&1
  CONFLICT=3796 python3 subj_moe.py ${=F} ${=G} --steps 9000 --seed $1 --out runs/conf.jsonl --save ckpt/FX88L2_groups_c3796_s$1.pt --tag FX88L2_groups_c3796_s$1 > runs/FX88L2_groups_c3796_s$1.log 2>&1
  CONFLICT=3796 python3 subj_moe.py ${=F} ${=C} --load ckpt/FX88L2_flat_c3796_s$1.pt --tokloss_out tokloss/fx88l2_flat_c3796_s$1.npz >> runs/_tl_gcount.log 2>&1
  CONFLICT=3796 python3 subj_moe.py ${=F} ${=G} ${=C} --load ckpt/FX88L2_groups_c3796_s$1.pt --tokloss_out tokloss/fx88l2_groups_c3796_s$1.npz >> runs/_tl_gcount.log 2>&1
}
# (1)
full 0
python3 gcount_an.py > runs/gcount_an.log 2>&1
# (2)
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
# (3)
if python3 -c "
import json, re, sys
L = lambda t: json.loads(re.search(r'^RESULT \S+ (\{.*\})', open(f'runs/{t}.log').read(), re.M).group(1))['loss_nat']
sys.exit(0 if L('FX88L2_flat_c3796_s0') > L('FX88L2_groups_c3796_s0') else 1)"; then
  full 1
  python3 gcount_an.py > runs/gcount_an.log 2>&1
fi
touch runs/gcount_done
