#!/bin/zsh
# All-private subject groups at maximum conflict, full size (summary.md Phase 14, queued 12-01 after fconf_q.sh). At CONFLICT=3796 the
# mixed walls (16 shared + 2 private per subject) lost to the flat 32-expert MoE by 0.051. Possible reason: 2 private experts per subject
# are too few when most tokens mean something different per subject, while a flat model gives each subject as many as it needs. Here each
# subject gets 4 private experts and none are shared (--route group, no GSHARE), same storage, seed 0, so it pairs with the existing flat
# and mixed runs. Written before running: if too few private experts is the reason, groups tie or beat flat and beat mixed by 0.05 or
# more; if the walls themselves cost accuracy at full size, groups lose to flat by 0.03 or more. Bet: groups beat mixed by at least 0.03
# and land within 0.03 of flat. Then the batch-size speed test is repeated cleanly (spd2_q.sh).
export PATH=/opt/anaconda3/bin:$PATH
rm -f runs/grpmax_done
caffeinate -i -w $$ &
B="--layers 4 --d 256 --T 256 --bs 24 --hid 512 --ffn moe --experts 32 --cl_embed lab8 --route group --n_clusters 8"
CONFLICT=3796 python3 subj_moe.py ${=B} --steps 9000 --seed 0 --out runs/conf.jsonl --save ckpt/FX32_groups_c3796_s0.pt --tag FX32_groups_c3796_s0 > runs/FX32_groups_c3796_s0.log 2>&1
CONFLICT=3796 python3 subj_moe.py ${=B} --eval_seqs 128 --out runs/_test.jsonl --tag _tl --load ckpt/FX32_groups_c3796_s0.pt --tokloss_out tokloss/fx32_groups_c3796_s0.npz >> runs/_tl_fx.log 2>&1
python3 grpmax_an.py > runs/grpmax_an.log 2>&1
touch runs/grpmax_done
zsh ./spd2_q.sh > runs/spd2_q.out 2>&1
