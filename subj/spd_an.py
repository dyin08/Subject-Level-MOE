# Batch-size speed test analysis (spd_q.sh). Step time from steps 500 -> 999 for MoE 88, MoE 8 and one MoE-8 subject expert at each batch
# size. Steps per expert at equal training time, in batch-16 steps (the formula is the same at any batch size once counted in tokens):
# n = (90,000 t88 - 30,000 t8) / (8 t_sub). Rough lead over MoE 88 (3.413): loss assumed to fall linearly in log(steps) between the two
# measured expert results, 7,500 steps -> 3.423 and 32,402 steps -> 3.311 (runs/eqt_an.log), and to be the same at any batch size.
import re, math
def rate(f):
    t = {int(a): float(b) for a, b in re.findall(r"^step (\d+) loss \S+ t (\S+)", open(f).read(), re.M)}
    return (t[999] - t[500]) / 499
M88, N0, L0, N1, L1 = 3.413, 7500, 3.423, 32402, 3.311
print("batch  s/step MoE88  MoE8    expert  MoE88/MoE8  steps/expert  rough lead over MoE 88")
for bs in (16, 64, 256):
    t88, t8, ts = (rate(f"runs/SPD_{k}_b{bs}.log") for k in ("88", "8", "8s"))
    n = (90000 * t88 - 30000 * t8) / (8 * ts)
    loss = L0 + (L1 - L0) * math.log(n / N0) / math.log(N1 / N0) if n > 0 else float("nan")
    print(f"{bs:5d}  {t88:11.4f}  {t8:.4f}  {ts:.4f}  {t88 / t8:10.2f}  {n:12.0f}  {M88 - loss:+.3f}")
print("Reference (eqt_budget.log, batch 16, 2,000-step runs): MoE 88 0.1087, MoE 8 0.0328, expert 0.0340, ratio 3.31, 32,402 steps.")
