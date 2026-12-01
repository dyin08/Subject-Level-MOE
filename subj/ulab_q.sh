#!/bin/zsh
# Label-free check of the whole system, no training. The label-fed models are scored with a causally guessed subject (a word-frequency
# classifier of the tokens seen so far, mk_evallab.py) in place of the true one, and with a deliberately wrong subject as the worst
# case. Then the shelf is chosen without a label as well (shelf_causal.py). The rival MoE is reported both ways; the strict comparison
# gives the rival the true label and our side none.
export PATH=/opt/anaconda3/bin:$PATH
rm -f runs/ulab_done
until pmset -g batt | grep -q "AC Power"; do sleep 120; done
T="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --hid 384 --eval_seqs 128 --out runs/_test.jsonl --tag _tl"
F="--d 256 --layers 4 --heads 4 --T 256 --bs 24 --cl_embed lab8 --hid 512 --eval_seqs 128 --out runs/_test.jsonl --tag _tl"
run() { EVALLAB=tokloss/evallab_$1.npy python3 subj_moe.py ${=2} --tokloss_out tokloss/lib_$3.npz 2>&1 | grep "EVALLAB\|saved\|Error\|Traceback" }
run unigram_T128 "$T --ffn dense --load ckpt/LT_d384_30k.pt" tiny_d384_30k_ulab
run unigram_T128 "$T --ffn moe --experts 8 --load ckpt/LT_m8_30k.pt" tiny_m8_30k_ulab
run unigram_T128 "$T --ffn moe --experts 88 --load ckpt/LT_m88_30k.pt" tiny_m88_30k_ulab
run wrong_T128 "$T --ffn dense --load ckpt/LT_d384_30k.pt" tiny_d384_30k_wlab
run wrong_T128 "$T --ffn moe --experts 8 --load ckpt/LT_m8_30k.pt" tiny_m8_30k_wlab
run unigram_T256 "$F --ffn moe --experts 8 --load ckpt/TF_m8.pt" full_m8_ulab
run wrong_T256 "$F --ffn moe --experts 8 --load ckpt/TF_m8.pt" full_m8_wlab
run unigram_T256 "$F --ffn moe --experts 64 --load ckpt/G64L_s0.pt" full_m64_ulab
python3 shelf_causal.py tiny_m8_30k tiny_d384_30k_ulab tiny_m8_30k_ulab tiny_m88_30k_ulab full_m8_ulab full_m64_ulab > runs/shelf_causal_ulab.log 2>&1
python3 - >> runs/shelf_causal_ulab.log 2>&1 <<'PY'
import numpy as np
print("\nmodel alone under each labelling (true / guessed from the text / deliberately wrong):")
for m in ("tiny_d384_30k", "tiny_m8_30k", "tiny_m88_30k", "full_m8", "full_m64"):
    row = []
    for suf in ("", "_ulab", "_wlab"):
        try: row.append(f"{np.load(f'tokloss/lib_{m}{suf}.npz')['loss'].mean():.4f}")
        except FileNotFoundError: row.append("   -  ")
    print(f"  {m:15}", " / ".join(row))
PY
touch runs/ulab_done
