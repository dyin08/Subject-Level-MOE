#!/bin/zsh
# bdepth_q.sh: two follow-ups queued 12-01 after spd2_q.sh (summary.md Phases 14 and 23).
# (1) Inference time at batch 1, 16, 64 and 256 on GPU and CPU (bench_time.py, random weights; tiny model; MoE uses the faster of
#     its two implementations, gather only up to batch 16). The "about 3x faster than MoE 88" claim was measured at batch 1 and 16;
#     arithmetic per word is the same, so the gap is overhead and may shrink with batch, as the training gap did (3.2x -> about 1.5x
#     from batch 16 to 64). Needs an idle machine on AC.
# (2) Depth at full width: full-size settings with 2 layers instead of 4, maximum conflict (CONFLICT=3796), flat 32-expert MoE against
#     all-private subject groups (4 per subject), seed 0. On the tiny model 2 -> 4 layers cut the groups' win from 0.08 to 0.026 while
#     width 256 only cut it to 0.063; at full size (4 layers) groups lose by 0.056. Written before running: if depth is the main reason,
#     groups beat flat here by 0.03 or more; if they tie or lose, depth is not the reason and the other full-size changes (32 experts
#     instead of 88, so 4 per group instead of 11; context 256; hidden 512) are the suspects. Bet: groups win by about 0.05.
export PATH=/opt/anaconda3/bin:$PATH
rm -f runs/bdepth_done
while pgrep -f "spd2_q.sh" > /dev/null; do sleep 60; done
caffeinate -i -w $$ &
until pmset -g batt | grep -q "AC Power"; do sleep 120; done
pmset -g batt | tail -1 > runs/bench_bs_power.log
BB=1,16,64,256 python3 bench_time.py mps > runs/bench_bs_mps.jsonl 2> runs/bench_bs_mps.err
BB=1,16,64,256 python3 bench_time.py cpu > runs/bench_bs_cpu.jsonl 2> runs/bench_bs_cpu.err
python3 bench_bs_an.py > runs/bench_bs_an.log 2>&1
B="--layers 2 --d 256 --T 256 --bs 24 --hid 512 --ffn moe --experts 32 --cl_embed lab8"
G="--route group --n_clusters 8"
CONFLICT=3796 python3 subj_moe.py ${=B} --steps 9000 --seed 0 --out runs/conf.jsonl --save ckpt/FX32L2_flat_c3796_s0.pt --tag FX32L2_flat_c3796_s0 > runs/FX32L2_flat_c3796_s0.log 2>&1 &
p1=$!
CONFLICT=3796 python3 subj_moe.py ${=B} ${=G} --steps 9000 --seed 0 --out runs/conf.jsonl --save ckpt/FX32L2_groups_c3796_s0.pt --tag FX32L2_groups_c3796_s0 > runs/FX32L2_groups_c3796_s0.log 2>&1 &
p2=$!
wait $p1 $p2
C="--eval_seqs 128 --out runs/_test.jsonl --tag _tl"
CONFLICT=3796 python3 subj_moe.py ${=B} ${=C} --load ckpt/FX32L2_flat_c3796_s0.pt --tokloss_out tokloss/fx32l2_flat_c3796_s0.npz >> runs/_tl_fx.log 2>&1
CONFLICT=3796 python3 subj_moe.py ${=B} ${=G} ${=C} --load ckpt/FX32L2_groups_c3796_s0.pt --tokloss_out tokloss/fx32l2_groups_c3796_s0.npz >> runs/_tl_fx.log 2>&1
python3 depth_an.py > runs/depth_an.log 2>&1
touch runs/bdepth_done
