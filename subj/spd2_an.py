# spd2_q.sh analysis. As spd_an.py, but each step time is the faster of two repeats (steps 500 -> 999 of 1,000), and the batch-16 ratio
# is checked against the reference (3.31, eqt_budget.log). Steps per expert at equal training time, in batch-16 steps:
# n = (90,000 t88 - 30,000 t8) / (8 t_sub). Rough lead over MoE 88 (3.413): loss assumed linear in log(steps) between the two measured
# expert results, 7,500 steps -> 3.423 and 32,402 steps -> 3.311, and the same at any batch size.
import re, math
def rate(f):
    t = {int(a): float(b) for a, b in re.findall(r"^step (\d+) loss \S+ t (\S+)", open(f).read(), re.M)}
    return (t[999] - t[500]) / 499
M88, N0, L0, N1, L1 = 3.413, 7500, 3.423, 32402, 3.311
print("batch  s/step MoE88  MoE8    expert  MoE88/MoE8  steps/expert  rough lead over MoE 88   (repeat spread, %)")
for bs in (16, 64, 256):
    t, spread = {}, []
    for k in ("88", "8", "8s"):
        r = [rate(f"runs/SPD2_{k}_b{bs}_r{i}.log") for i in (1, 2)]
        t[k] = min(r); spread.append(f"{k} {100 * (max(r) / min(r) - 1):.0f}")
    n = (90000 * t["88"] - 30000 * t["8"]) / (8 * t["8s"])
    loss = L0 + (L1 - L0) * math.log(n / N0) / math.log(N1 / N0) if n > 0 else float("nan")
    print(f"{bs:5d}  {t['88']:11.4f}  {t['8']:.4f}  {t['8s']:.4f}  {t['88'] / t['8']:10.2f}  {n:12.0f}  {M88 - loss:+.3f}"
          f"                   ({', '.join(spread)})")
print("Reference (eqt_budget.log, batch 16, on AC): MoE 88 0.1087, MoE 8 0.0328, expert 0.0340, ratio 3.31, 32,402 steps.")
