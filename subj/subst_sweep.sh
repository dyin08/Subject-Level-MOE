#!/bin/zsh
# Idea 2, round 2: experts small enough that one expert cannot hold A, B and the glue at once.
C="--N 11 --d 64 --lr 3e-3 --steps 5000"
{
for hid in 16 32; do
  for spec in "oracle:--mode oracle" "sub02:--mode sub --lam 0.02" "nopen:--mode nopen" "nosub:--mode nosub --lam 0.02"; do
    tag=${spec%%:*}; a=${spec#*:}
    echo "THREADS=2 python3 subst.py $a $C --hid $hid --seed 0 --tag ${tag}_h${hid}_s0 > runs/subst_${tag}_h${hid}_s0.log 2>&1"
  done
done
} | xargs -P 3 -I{} zsh -c '{}'
grep -h RESULT runs/subst_*_h*_s0.log
