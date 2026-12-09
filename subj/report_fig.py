# report.md figure: validation loss against disk at equal time per token (tiny model, Stack Exchange, 90,000 steps, mean of seeds
# 0 and 1 from runs/seed1_an.log and runs/plan7_an.log). Writes ../report_fig_disk.png.
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
tok = [(2.28, 3.558, "MoE 8\n2.3M loaded"), (18.0, 3.415, "MoE 88\n18M loaded")]
sub = [(18.3, 3.420, "MoE-8 copies\n2.3M loaded"), (144.0, 3.324, "MoE-88 copies\n18M loaded")]
carve = [(18.3, 3.447, "Carved MoE 88, retrained\n2.3M loaded")]

plt.rcParams.update({"font.family": "Helvetica", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})
fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200, facecolor=SURF)
ax.set_xscale("log"); ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)

ax.plot([x for x, _, _ in tok], [y for _, y, _ in tok], color=BLUE, lw=2, zorder=2)
ax.scatter([x for x, _, _ in tok], [y for _, y, _ in tok], s=55, color=BLUE, marker="o", edgecolor=SURF, lw=2, zorder=6,
           label="Per-token MoE")
ax.scatter([x for x, _, _ in carve], [y for _, y, _ in carve], s=70, color=AQUA, marker="s", edgecolor=SURF, lw=2, zorder=4,
           label="Carved per subject")
ax.scatter([x for x, _, _ in sub], [y for _, y, _ in sub], s=130, color=ORANGE, marker="D", edgecolor=SURF, lw=2, zorder=5,
           label="Subject copies")

lab = dict(color=INK, fontsize=9, va="center")
ax.annotate(tok[0][2], (tok[0][0], tok[0][1]), xytext=(10, 0), textcoords="offset points", ha="left", **lab)
ax.annotate(tok[1][2], (tok[1][0], tok[1][1]), xytext=(-12, -4), textcoords="offset points", ha="right", **lab)
ax.annotate(sub[0][2], (sub[0][0], sub[0][1]), xytext=(12, -8), textcoords="offset points", ha="left", **lab)
ax.annotate(sub[1][2], (sub[1][0], sub[1][1]), xytext=(-12, 0), textcoords="offset points", ha="right", **lab)
ax.annotate(carve[0][2], (carve[0][0], carve[0][1]), xytext=(12, 4), textcoords="offset points", ha="left", **lab)

ax.set_xlim(1.5, 250); ax.set_ylim(3.30, 3.58)
ax.set_xticks([2, 5, 10, 20, 50, 100, 200]); ax.set_xticklabels(["2", "5", "10", "20", "50", "100", "200"])
ax.set_xlabel("Weights stored on disk (millions)"); ax.set_ylabel("Validation loss (nats per token)")
ax.legend(loc="lower left", frameon=False, fontsize=9, labelcolor=INK)
fig.tight_layout(); fig.savefig("../report_fig_disk.png", facecolor=SURF)
