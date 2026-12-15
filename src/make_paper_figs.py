"""Compact 3-panel figure for the IEEE paper (Fig. 2). Reads only data/processed/ of the repository.

Panel (b) shows views with watch time > 0 only: zero play times cannot be drawn on a log axis,
and their share per group is printed (and stated in the paper caption).
Usage: python src/make_paper_figs.py <repo_dir> <out_dir>"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import cbook

repo, out = Path(sys.argv[1]), Path(sys.argv[2])
proc = repo / "data" / "processed"
summary = pd.read_csv(proc / "metrics_summary.csv")
sample = pd.read_csv(proc / "watch_time_sample.csv")
RAND, PERS = "Random (baseline)", "Personalized"
ORDER = [RAND, PERS]
pal = dict(zip(ORDER, sns.color_palette("colorblind")[:2]))        # colorblind-safe
mk = {RAND: "s", PERS: "o"}                                         # not only colour
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "legend.fontsize": 6.5, "pdf.fonttype": 42, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.titlesize": 8, "axes.titleweight": "bold"})
fig, axes = plt.subplots(1, 3, figsize=(7.16, 1.95), gridspec_kw={"width_ratios": [2.3, 1, 1]})

# (a) completion rate per scenario, 95% bootstrap CI
ax = axes[0]; tabs = summary[summary["scope"] == "tab"]; all_tabs = list(range(15))
for g, off in zip(ORDER, (-0.12, 0.12)):
    d = tabs[tabs["group"] == g].set_index("tab").reindex(all_tabs)
    d.loc[d["n_views"].fillna(0) < 50, ["completion_rate_pct", "cr_ci_low_pct", "cr_ci_high_pct"]] = np.nan
    yerr = np.vstack([d["completion_rate_pct"] - d["cr_ci_low_pct"], d["cr_ci_high_pct"] - d["completion_rate_pct"]])
    ax.errorbar(np.array(all_tabs) + off, d["completion_rate_pct"], yerr=yerr, color=pal[g], marker=mk[g],
                linestyle="none", capsize=2, linewidth=1, markersize=3.5, label=g)
ax.set_xlabel("Recommendation scenario (tab ID)"); ax.set_ylabel("Completion rate (% of views)")
ax.set_ylim(bottom=0); ax.set_xticks(all_tabs); ax.legend(loc="upper left", frameon=True)
ax.set_title("(a)", loc="left")

# (b), (c) boxplots on log scale (box = p25-p75, line = median, whiskers = 1.5 IQR)
def stats(v):
    return cbook.boxplot_stats(v, whis=1.5)[0]
for ax, col, yl, tag in zip(axes[1:], ["watch_time_s", "duration_s"], ["Watch time > 0 (s, log scale)", "Video duration (s, log scale)"], ["(b)", "(c)"]):
    st = []
    for g in ORDER:
        v = sample.loc[sample["group"] == g, col].to_numpy(float)
        if col == "watch_time_s":
            print(f"{g}: zero watch time in plot sample = {100 * (v == 0).mean():.2f}%")
            v = v[v > 0]  # log axis: zeros are reported separately
        s = stats(v); s["label"] = "Random" if g == RAND else "Pers."; st.append(s)
    bp = ax.bxp(st, showfliers=False, shownotches=False, patch_artist=True, widths=0.55)
    for patch, g, h in zip(bp["boxes"], ORDER, ["//", ""]):
        patch.set_facecolor(pal[g]); patch.set_alpha(0.8); patch.set_hatch(h)
    for m in bp["medians"]: m.set_color("black"); m.set_linewidth(1.3)
    ax.set_yscale("log"); ax.set_xlabel("Exposure type"); ax.set_ylabel(yl); ax.set_title(tag, loc="left")
fig.tight_layout(pad=0.4, w_pad=0.8)
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "fig_results.pdf"); fig.savefig(out / "fig_results.png", dpi=300)
print("saved")
