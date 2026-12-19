"""Chart the validation trajectories that were actually used for choosing epochs."""

import json
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from holdout import RUN
from holdout_tables import TITLES

dest = RUN / ("interim" if "--partial" in sys.argv else "summary")
t = json.loads((dest / "tables.json").read_text())
fig, ax = plt.subplots(figsize=(9.2, 2.64), dpi=220)
for k, text, c in [("r_mask", "ResNet-50", "#35658B"), ("q_mask", "Qwen D", "#147059")]:
    curve = {
        r["epoch"]: r["aggregate"] for r in t["validation"] if r["model"] == TITLES[k]
    }
    xs = list(range(1, 16))
    values = np.array([curve[x] for x in xs])
    best = int(values.argmin()) + 1
    ax.plot(xs, values, marker="o", markersize=3.8, lw=2.1, color=c, label=text)
    ax.scatter(
        [best],
        [curve[best]],
        marker="o",
        s=92,
        facecolor=c,
        edgecolor="white",
        zorder=4,
        lw=1.5,
    )
    ax.annotate(
        f"{curve[best]:.4f}",
        (best, curve[best]),
        xytext=(3, -16),
        textcoords="offset points",
        ha="center",
        fontsize=10,
        weight="bold",
        color=c,
    )
ax.set_xlim(0.6, 15.4)
ax.set_xticks(xs)
ax.set_ylim(0.208, 0.383)
ax.set_yticks([0.24, 0.28, 0.32, 0.36])
ax.grid(axis="y", c="#DFEAE5")
ax.set_axisbelow(True)
ax.set_ylabel("SD-NMAE", color="#1A413A", size=10)
ax.spines[:].set_visible(False)
ax.tick_params(axis="both", labelsize=10, color="white", labelcolor="#38554E")
ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=10)
fig.tight_layout(pad=0.18)
fig.savefig(dest / "validation-curves.png", facecolor="white")
plt.close(fig)
