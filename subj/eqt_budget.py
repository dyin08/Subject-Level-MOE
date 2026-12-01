# Equal-training-time budget (eqt_q.sh). Seconds per training step, measured alone on an idle machine from steps 500 -> 1999 of
# 2,000-step runs (skips warm-up). The 88-expert MoE's time from scratch is 90,000 steps x t88. The subject route spends 30,000 x t8 on
# its 8-expert base and the rest on 8 subject experts: n = (90,000 t88 - 30,000 t8) / (8 t_sub) own-subject steps each. Prints n.
import re
def rate(f):
    t = {int(a): float(b) for a, b in re.findall(r"^step (\d+) loss \S+ t (\S+)", open(f).read(), re.M)}
    return (t[1999] - t[500]) / 1499
t88, t8, ts = rate("runs/EQT_spd88.log"), rate("runs/EQT_spd8.log"), rate("runs/EQT_spd8s.log")
n = int(round((90000 * t88 - 30000 * t8) / (8 * ts)))
with open("runs/eqt_budget.log", "w") as f:
    f.write(f"s/step: MoE 88 {t88:.4f}, MoE 8 {t8:.4f}, MoE-8 subject expert {ts:.4f}; MoE 88 / MoE 8 = {t88 / t8:.2f}\n"
            f"MoE 88 from scratch, 90,000 steps: {90000 * t88:.0f} s. Subject route: base 30,000 x MoE 8 = {30000 * t8:.0f} s, "
            f"8 experts x {n} steps = {8 * n * ts:.0f} s.\n")
print(n)
