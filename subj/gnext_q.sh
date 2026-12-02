#!/bin/zsh
# gnext_q.sh, queued 12-02 (summary.md Phase 14): one follow-up after gcount2_q.sh, chosen by its result.
# Branch on the full-width 2-layer 88-expert pair (11 private experts per subject), paired per-token gap averaged over the seeds run:
# A. Groups ahead: the same at 4 layers (the standard full size), 88 experts, CONFLICT=3796, seed 0. With 32 experts depth changed
#    nothing (2 layers -0.053, 4 layers -0.056). Written before running: the 4-layer gap is within 0.02 of the 2-layer gap. If groups
#    lose at 4 layers, depth matters once groups are big enough.
# B. Groups behind: 2 layers, 32 experts (FX32L2 settings), 3x the training (27,000 steps). Training curves show the walls' deficit
#    halving over training (flat minus groups, train loss: -0.07 at steps 1,500-5,000, -0.04 at 7,500-9,000; 4 layers the same), while
#    on the tiny model the walls' lead holds at 0.11 from step 4,000 to 10,000. Written before running: if training length is what
#    holds walls back at full size, groups tie or win at 27,000 steps; if the deficit stays 0.03 or more, it is not training length.
#    Bet: the deficit shrinks to about 0.02.
# UNPAD=3 (new 12-02): when padding the dispatch would exceed 3x the tokens (lopsided routing, forced routing in the swap test), each
# expert runs on its own tokens instead; same results (checked to 0.0 on outputs and gradients, CPU), memory bounded. Step 0 below
# checks it end to end on the tiny model. Runs go one at a time, GPU allocator capped at 8 GB (memory cap 10 GB).
export PATH=/opt/anaconda3/bin:$PATH
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.45 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4 EVAL_BS=8
rm -f runs/gnext_done runs/gnext_failed
while pgrep -f "gcount2_q.sh" > /dev/null; do sleep 60; done
caffeinate -i -w $$ &
# 0. end-to-end check of UNPAD: tiny model, 300 steps, padded against unpadded (UNPAD=0.001 forces the per-expert path everywhere)
K="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --experts 88 --cl_embed lab8 --route group --n_clusters 8 --steps 300 --seed 0 --out runs/_test.jsonl"
CONFLICT=3796 python3 subj_moe.py ${=K} --tag _unpad_off > runs/_unpad_off.log 2>&1
UNPAD=0.001 CONFLICT=3796 python3 subj_moe.py ${=K} --tag _unpad_on > runs/_unpad_on.log 2>&1
python3 -c "
import json, re, sys
L = lambda t: json.loads(re.search(r'^RESULT \S+ (\{.*\})', open(f'runs/{t}.log').read(), re.M).group(1))['loss_nat']
a, b = L('_unpad_off'), L('_unpad_on'); print('UNPAD check: loss_nat padded', a, 'unpadded', b)
sys.exit(0 if abs(a - b) < 0.01 else 1)" > runs/_unpad_check.log 2>&1 || { touch runs/gnext_failed; exit 1; }
export UNPAD=3
G="--route group --n_clusters 8"
C="--eval_seqs 128 --out runs/_test.jsonl --tag _tl"
pair() {  # $1 tag stem (flat/groups appended), $2 tokloss stem, $3 steps, rest: model flags
  local t=$1 k=$2 n=$3; shift 3
  CONFLICT=3796 python3 subj_moe.py "$@" --steps $n --seed 0 --out runs/conf.jsonl --save ckpt/${t}_flat_c3796_s0.pt --tag ${t}_flat_c3796_s0 > runs/${t}_flat_c3796_s0.log 2>&1
  CONFLICT=3796 python3 subj_moe.py "$@" ${=G} --steps $n --seed 0 --out runs/conf.jsonl --save ckpt/${t}_groups_c3796_s0.pt --tag ${t}_groups_c3796_s0 > runs/${t}_groups_c3796_s0.log 2>&1
  CONFLICT=3796 python3 subj_moe.py "$@" ${=C} --load ckpt/${t}_flat_c3796_s0.pt --tokloss_out tokloss/${k}_flat_c3796_s0.npz >> runs/_tl_gnext.log 2>&1
  CONFLICT=3796 python3 subj_moe.py "$@" ${=G} ${=C} --load ckpt/${t}_groups_c3796_s0.pt --tokloss_out tokloss/${k}_groups_c3796_s0.npz >> runs/_tl_gnext.log 2>&1
}
if python3 -c "
import numpy as np, os, sys
gaps = [np.load(f'tokloss/fx88l2_flat_c3796_s{s}.npz')['loss'].astype(float).mean() - np.load(f'tokloss/fx88l2_groups_c3796_s{s}.npz')['loss'].astype(float).mean()
        for s in (0, 1) if os.path.exists(f'tokloss/fx88l2_groups_c3796_s{s}.npz')]
print('2-layer 88-expert gaps (groups better by):', gaps); sys.exit(0 if gaps and np.mean(gaps) > 0 else 1)" > runs/gnext_branch.log 2>&1; then
  echo "branch A: 4 layers, 88 experts" >> runs/gnext_branch.log
  pair FX88 fx88 9000 --layers 4 --d 256 --T 256 --bs 24 --hid 512 --ffn moe --experts 88 --cl_embed lab8
else
  echo "branch B: 2 layers, 32 experts, 27,000 steps" >> runs/gnext_branch.log
  pair FX32L2x3 fx32l2x3 27000 --layers 2 --d 256 --T 256 --bs 24 --hid 512 --ffn moe --experts 32 --cl_embed lab8
fi
python3 gnext_an.py > runs/gnext_an.log 2>&1
touch runs/gnext_done
