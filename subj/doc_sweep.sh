#!/bin/zsh
# Document-embedding clusters as the "subject": every token goes to its document's cluster expert.
# Controls: shuffled per-document clusters (consistent, meaningless), random-centre clusters, true-subject oracle.
C="--steps 3000 --bs 24 --xm_out runs/xm.jsonl"
{
for spec in "doc_mini8:--route doc --doc_route mini8" "doc_minish8:--route doc --doc_route minish8" \
            "doc_minirc8:--route doc --doc_route minirc8" "doc_mini8@1:--route doc --doc_route mini8" \
            "doc_minish8@1:--route doc --doc_route minish8" "label@1:--route label"; do
  tag=${spec%%:*}; a=${spec#*:}; seed=0; [[ $tag == *@1 ]] && { seed=1; tag=${tag%@1}; }
  echo "python3 subj_moe.py $a $C --seed $seed --tag ${tag}_s$seed --save ckpt/${tag}_s$seed.pt --out runs/doc.jsonl > runs/${tag}_s$seed.log 2>&1"
done
} | xargs -P 3 -I{} zsh -c '{}'
grep -h RESULT runs/doc_*_s?.log runs/label_s1.log | cut -c1-110
