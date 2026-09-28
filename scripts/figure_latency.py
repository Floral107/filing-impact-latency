"""Figure: where in-session impact lands, observed vs placebo null vs deconvolved signal."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from event_latency.eval import plots

res = pd.read_parquet("data/interim/deconv_final.parquet")
out = sys.argv[1] if len(sys.argv) > 1 else "figures/latency.png"
groups = [("ALL in-session events", "all in-session filings"),
          ("filed after 10:30", "filed after 10:30"),
          ("filed 09:30-10:30", "filed 09:30-10:30")]
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=True, facecolor=plots.SURFACE)
for ax, (key, title) in zip(axes, groups):
    g = res[res.group == key]
    x = np.arange(len(g))
    ax.bar(x - 0.27, g.observed, 0.26, color=plots.MUTED, label="observed exits")
    ax.bar(x, g.null, 0.26, color=plots.GRID, edgecolor=plots.AXIS, linewidth=0.6,
           label="placebo exits (no filing)")
    ax.bar(x + 0.27, g.signal, 0.26, color=plots.SERIES, label="signal, deconvolved")
    ax.errorbar(x + 0.27, g.signal, yerr=[g.signal - g.lo, g.hi - g.signal], fmt="none",
                ecolor=plots.INK_2, elinewidth=0.9, capsize=2)
    plots.style_axes(ax)
    ax.set_xticks(x, ["bar 0", "1-2", "3-6", "7-13", "14-35"])
    first = g.iloc[0]
    ax.set_title(f"{title}\nn = {int(first.n_events):,}, {first.p:.0%} of exits are signal",
                 fontsize=8, color=plots.INK, loc="left")
    ax.set_xlabel("bars after the filing (7 per session)", fontsize=7.5, color=plots.INK_2)
axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
axes[0].set_ylabel("share of exits", fontsize=7.5, color=plots.INK_2)
axes[0].legend(frameon=False, fontsize=7, labelcolor=plots.INK_2)
fig.tight_layout()
fig.savefig(out, dpi=200, facecolor=plots.SURFACE)
print("saved", out)
