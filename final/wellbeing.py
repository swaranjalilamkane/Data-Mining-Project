"""
Final report: do the phone-use groups differ in wellbeing and GPA?
(run checkpoint6/methods.py first; it writes checkpoint6/student_groups.csv)

  1. three groups     Kruskal-Wallis test across the 3 k-means groups
  2. heavy vs rest    Mann-Whitney test, heavy late-night group vs everyone else, with effect size
  3. PCA scales       Spearman correlation of PC1 / PC2 with each measure
  4. multiple tests   Holm correction, because many tests are run at once

Figures go to final/figures/, printed results to the terminal.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, "..", "eda", "processed")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
SEED = 0

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
CLUSTER_COLORS = [BLUE, ORANGE, AQUA]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
})

groups = pd.read_csv(os.path.join(HERE, "..", "checkpoint6", "student_groups.csv"), index_col="uid")
users = pd.read_parquet(f"{P}/users.parquet").reindex(groups.index)
names = groups.drop_duplicates("group").set_index("group").group_name.sort_index()
HEAVY = names.index[names == "Heavy late-night"][0]

# survey scores: higher = worse for depression (PHQ-9), stress (PSS) and loneliness; higher = better GPA
MEASURES = [("phq9_pre", "Depression, start of term"), ("phq9_post", "Depression, end of term"),
            ("pss_pre", "Stress, start of term"), ("pss_post", "Stress, end of term"),
            ("loneliness_pre", "Loneliness, start of term"), ("loneliness_post", "Loneliness, end of term"),
            ("gpa", "GPA")]


def holm(p):
    """Holm correction: the smallest p is multiplied by the number of tests, the next by one less, ...
    and the results are kept in order. Controls the chance of any false positive across all tests."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1)
    return adj


rows = []
for col, label in MEASURES:
    data = users[col]
    by_group = [data[groups.group == g].dropna() for g in names.index]
    heavy, rest = data[groups.group == HEAVY].dropna(), data[groups.group != HEAVY].dropna()
    u = mannwhitneyu(heavy, rest, alternative="two-sided")
    # rank-biserial effect size: +1 = every heavy student scores above every other student, 0 = no difference
    effect = 2 * u.statistic / (len(heavy) * len(rest)) - 1
    j = groups[["PC1", "PC2"]].join(data).dropna()
    rows.append({
        "measure": label,
        **{f"{names[g]} (median, n)": f"{x.median():.1f} ({len(x)})" for g, x in zip(names.index, by_group)},
        "p 3 groups": kruskal(*by_group).pvalue,
        "p heavy vs rest": u.pvalue,
        "effect heavy vs rest": effect,
        "rho PC1": spearmanr(j[col], j.PC1).statistic, "p PC1": spearmanr(j[col], j.PC1).pvalue,
        "rho PC2": spearmanr(j[col], j.PC2).statistic, "p PC2": spearmanr(j[col], j.PC2).pvalue,
    })
res = pd.DataFrame(rows).set_index("measure")
all_p = res[["p 3 groups", "p heavy vs rest", "p PC1", "p PC2"]]
res_holm = pd.DataFrame(holm(all_p.values.ravel()).reshape(all_p.shape), index=all_p.index,
                        columns=[c + " (Holm)" for c in all_p.columns])

pd.set_option("display.width", 200)
print("== students with an answer per measure:", users[[c for c, _ in MEASURES]].notna().sum().to_dict())
print("\n== medians by group, and tests\n", res.round(3).to_string())
print("\n== p-values after Holm correction for all %d tests\n" % all_p.size, res_holm.round(3).to_string())
print("\n   tests with p < 0.05 before correction: %d of %d; after Holm: %d"
      % ((all_p.values < .05).sum(), all_p.size, (res_holm.values < .05).sum()))

# pre -> post change within each student, by group (only students who answered both)
print("\n== change from start to end of term (post - pre), median by group")
for base, label in [("phq9", "Depression"), ("pss", "Stress"), ("loneliness", "Loneliness")]:
    change = users[f"{base}_post"] - users[f"{base}_pre"]
    by_group = [change[groups.group == g].dropna() for g in names.index]
    print("   %-11s %s   p (3 groups) %.3f" % (label, {names[g]: f"{x.median():+.1f} (n={len(x)})"
                                                     for g, x in zip(names.index, by_group)},
                                              kruskal(*by_group).pvalue))

# ---------------------------------------------------------------------- figure
show = [("phq9_post", "Depression (PHQ-9), end of term"), ("pss_post", "Stress (PSS), end of term"),
        ("loneliness_post", "Loneliness, end of term"), ("gpa", "GPA")]
fig, axes = plt.subplots(1, 4, figsize=(13, 3.8))
rng = np.random.default_rng(SEED)
for ax, (col, title) in zip(axes, show):
    data = [users.loc[groups.group == g, col].dropna() for g in names.index]
    bp = ax.boxplot(data, tick_labels=[f"G{g}" for g in names.index], widths=.55, patch_artist=True,
                    showfliers=False, medianprops=dict(color=INK, lw=1.5))
    for patch, color in zip(bp["boxes"], CLUSTER_COLORS):
        patch.set(facecolor=color, alpha=.35, edgecolor=color)
    for i, d in enumerate(data):
        ax.scatter(np.full(len(d), i + 1) + rng.uniform(-.12, .12, len(d)), d, s=12,
                   color=CLUSTER_COLORS[i], zorder=3)
    label = dict(MEASURES)[col]
    ax.set_title(f"{title}\np = {res.loc[label, 'p 3 groups']:.2f}", fontsize=10)
fig.suptitle("  ".join(f"G{g} = {n}" for g, n in names.items())
             + "   (p = Kruskal-Wallis across the 3 groups)", x=.01, ha="left", fontsize=9, color=INK2)
fig.tight_layout()
fig.savefig(f"{FIG}/01_wellbeing.png", dpi=150)
plt.close(fig)
