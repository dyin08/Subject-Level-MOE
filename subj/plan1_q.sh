#!/bin/zsh
# plan1_q.sh, queued 12-02 (summary.md Phase 14, "Plan, 12-02", steps 1-3). Replaces gnext_q.sh (its 4-layer run would have repeated the
# unbalanced-rival problem). Runs after gcount2_q.sh. Predictions written before running:
# 1. Balanced flat rival. The 88-expert flat models leave a third of their experts nearly idle (--aux 0.01, never tuned).
#    (a) Tiny, CONFLICT=3700, flat 88 with --aux 0.05 and 0.1 (against CEILT_flat 4.660 / 4.637 / 4.658 and CEILT_grp 4.546 / 4.537 / 4.530):
#        the better one improves flat by under 0.03, so walls keep at least 0.07.
#    (b) Full width, 2 layers, flat 88 at the better of the two, against FX88L2_groups (seed 0, +0.013 over the aux 0.01 flat):
#        flat improves by under 0.015, so the walls' lead becomes 0 to +0.01. If flat improves by 0.013 or more, the full-size win came
#        from an under-tuned rival.
# 2. Always-on shared expert (SHEXP=512, one dense FFN of expert size on every token, both arms), full width, 2 layers, 32 experts
#    (4 per subject), CONFLICT=3796. Without it groups lose by 0.053: +0.046 on new targets, -0.179 on targets already in the window.
#    With it: the repeated-target deficit is -0.06 or better, new targets keep +0.03 or more, and groups beat flat by 0.01 or more.
#    If repeated targets stay near -0.18, the copying damage is not about missing shared capacity.
# 3. Walls in one layer only (GLAYERS), same settings as 2 without the shared expert, groups with walls in layer 0 only and in layer 1
#    only, against the existing flat and all-layer groups. Bet: layer-0 walls beat flat by 0.01 or more (keep most of the new-target
#    gain, little copying damage); layer-1 walls lose by 0.03 or more (the last FFN must pass copied tokens to the output).
# Memory: one run at a time, GPU allocator capped at 8 GB (tiny pairs at 4.4 GB each), UNPAD=3, EVAL_BS=8.
export PATH=/opt/anaconda3/bin:$PATH
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.45 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4 EVAL_BS=8
rm -f runs/plan1_done runs/plan1_failed
while pgrep -f "gcount2_q.sh" > /dev/null; do sleep 60; done
caffeinate -i -w $$ &
fail() { echo "FAILED: $1" >> runs/plan1_checks.log; touch runs/plan1_failed; exit 1; }
res() { python3 -c "import json,re,sys; print(json.loads(re.search(r'^RESULT \S+ (\{.*\})', open('runs/$1.log').read(), re.M).group(1))['loss_nat'])"; }
# 0. checks, tiny model, 300 steps: UNPAD gives the same result; SHEXP and GLAYERS run; GLAYERS=0,1 equals plain walls
: > runs/plan1_checks.log
K="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --experts 88 --cl_embed lab8 --route group --n_clusters 8 --steps 300 --seed 0 --eval_seqs 8 --out runs/_test.jsonl"
CONFLICT=3796 python3 subj_moe.py ${=K} --tag _chk_base > runs/_chk_base.log 2>&1 || fail "base"
UNPAD=0.001 CONFLICT=3796 python3 subj_moe.py ${=K} --tag _chk_unpad > runs/_chk_unpad.log 2>&1 || fail "unpad run"
GLAYERS=0,1 CONFLICT=3796 python3 subj_moe.py ${=K} --tag _chk_gl01 > runs/_chk_gl01.log 2>&1 || fail "glayers 0,1 run"
GLAYERS=0 CONFLICT=3796 python3 subj_moe.py ${=K} --tag _chk_gl0 > runs/_chk_gl0.log 2>&1 || fail "glayers 0 run"
SHEXP=384 CONFLICT=3796 python3 subj_moe.py ${=K} --tag _chk_shexp > runs/_chk_shexp.log 2>&1 || fail "shexp run"
python3 - >> runs/plan1_checks.log 2>&1 <<'EOF' || fail "check values"
import json, re
L = lambda t: json.loads(re.search(r'^RESULT \S+ (\{.*\})', open(f'runs/{t}.log').read(), re.M).group(1))
b, u, g01, g0, sh = (L(t) for t in ('_chk_base', '_chk_unpad', '_chk_gl01', '_chk_gl0', '_chk_shexp'))
s0 = lambda t: re.search(r'^step 0 loss (\S+)', open(f'runs/{t}.log').read(), re.M).group(1)
for n, t, r in (('base', '_chk_base', b), ('unpad', '_chk_unpad', u), ('glayers 0,1', '_chk_gl01', g01), ('glayers 0', '_chk_gl0', g0), ('shexp', '_chk_shexp', sh)):
    print(f"{n:12} step-0 loss {s0(t)}  loss_nat {r['loss_nat']}  L1 NMI {r['L1_nmi']}")
# same weights and batch at step 0: unpadded dispatch and walls in both listed layers must reproduce plain walls exactly
assert s0('_chk_unpad') == s0('_chk_base') and s0('_chk_gl01') == s0('_chk_base'), 'step-0 loss differs from plain walls'
assert abs(b['loss_nat'] - u['loss_nat']) < 0.02 and abs(b['loss_nat'] - g01['loss_nat']) < 0.02, 'loss after 300 steps differs from plain walls'
print('checks passed')
EOF
export UNPAD=3
G="--route group --n_clusters 8"
C="--eval_seqs 128 --out runs/_test.jsonl --tag _tl"
F88="--layers 2 --d 256 --T 256 --bs 24 --hid 512 --ffn moe --experts 88 --cl_embed lab8"
F32="--layers 2 --d 256 --T 256 --bs 24 --hid 512 --ffn moe --experts 32 --cl_embed lab8"
one() {  # $1 tag, $2 tokloss name, rest: flags (model and arm). Train, save, per-token losses.
  local t=$1 k=$2; shift 2
  CONFLICT=3796 python3 subj_moe.py "$@" --steps 9000 --seed 0 --out runs/conf.jsonl --save ckpt/$t.pt --tag $t > runs/$t.log 2>&1
  CONFLICT=3796 python3 subj_moe.py "$@" ${=C} --load ckpt/$t.pt --tokloss_out tokloss/$k.npz >> runs/_tl_plan1.log 2>&1
}
# 1a. tiny pair together
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.25 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.2
T="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --experts 88 --cl_embed lab8 --steps 10000 --seed 0 --out runs/conf.jsonl"
CONFLICT=3700 python3 subj_moe.py ${=T} --aux 0.05 --tag CEILT_flat_aux05 > runs/CEILT_flat_aux05.log 2>&1 &
p1=$!
CONFLICT=3700 python3 subj_moe.py ${=T} --aux 0.1 --tag CEILT_flat_aux10 > runs/CEILT_flat_aux10.log 2>&1 &
p2=$!
wait $p1 $p2  # not a bare wait: caffeinate is also a child
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.45 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
python3 plan1_an.py > runs/plan1_an.log 2>&1
# 1b. full width at the better aux
if python3 -c "import sys; sys.exit(0 if $(res CEILT_flat_aux05) <= $(res CEILT_flat_aux10) else 1)"; then A=0.05; N=05; else A=0.1; N=10; fi
echo "full-width flat uses --aux $A" >> runs/plan1_checks.log
one FX88L2_flat_aux${N}_c3796_s0 fx88l2_flat_aux${N}_c3796_s0 ${=F88} --aux $A
python3 plan1_an.py > runs/plan1_an.log 2>&1
# 2. shared expert, both arms
export SHEXP=512
one FX32L2SH_flat_c3796_s0 fx32l2sh_flat_c3796_s0 ${=F32}
one FX32L2SH_groups_c3796_s0 fx32l2sh_groups_c3796_s0 ${=F32} ${=G}
unset SHEXP
python3 plan1_an.py > runs/plan1_an.log 2>&1
# 3. walls in one layer only
export GLAYERS=0
one FX32L2G0_groups_c3796_s0 fx32l2g0_groups_c3796_s0 ${=F32} ${=G}
export GLAYERS=1
one FX32L2G1_groups_c3796_s0 fx32l2g1_groups_c3796_s0 ${=F32} ${=G}
unset GLAYERS
python3 plan1_an.py > runs/plan1_an.log 2>&1
touch runs/plan1_done
