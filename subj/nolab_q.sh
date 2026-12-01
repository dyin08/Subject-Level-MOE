#!/bin/zsh
# Nobody is ever told the subject: tiny MoE 8 and MoE 88 trained WITHOUT the subject label (no --cl_embed), 30,000 steps, seed 0, same
# recipe otherwise as LT_m8_30k / LT_m88_30k. Then MoE 8 with a shelf chosen from the text (shelf_causal.py: Bayes, commit rule, or a
# word-frequency classifier picking one shelf) against MoE 88 alone, on the same 1,024 validation windows.
# Question: does the equal-time version (classifier, one lookup per token) still beat the 88-expert MoE when no label exists at all?
# With label-trained models denied the label the answer is bracketed between -0.008 and +0.054. Two runs at once (10 GB cap).
export PATH=/opt/anaconda3/bin:$PATH
rm -f runs/nolab_done
until pmset -g batt | grep -q "AC Power"; do sleep 120; done
B="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --seed 0 --steps 30000 --out runs/nolab.jsonl"
{
echo "python3 subj_moe.py ${=B} --ffn moe --experts 88 --save ckpt/NL_m88_30k.pt --tag NL_m88_30k > runs/NL_m88_30k.log 2>&1"
echo "python3 subj_moe.py ${=B} --ffn moe --experts 8 --save ckpt/NL_m8_30k.pt --tag NL_m8_30k > runs/NL_m8_30k.log 2>&1"
} | xargs -P 2 -S 4096 -I{} zsh -c '{}'
C="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --eval_seqs 128 --out runs/_test.jsonl --tag _tl"
python3 subj_moe.py ${=C} --ffn moe --experts 8 --load ckpt/NL_m8_30k.pt --tokloss_out tokloss/lib_tiny_m8_30k_nolab.npz > /dev/null 2>&1
python3 subj_moe.py ${=C} --ffn moe --experts 88 --load ckpt/NL_m88_30k.pt --tokloss_out tokloss/lib_tiny_m88_30k_nolab.npz > /dev/null 2>&1
CAUSALPAIRS="tiny_m8_30k_nolab>tiny_m88_30k_nolab,tiny_m8_30k_nolab>tiny_m88_30k" python3 shelf_causal.py tiny_m8_30k_nolab tiny_m88_30k_nolab > runs/nolab_causal.log 2>&1
touch runs/nolab_done
