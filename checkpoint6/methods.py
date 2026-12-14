"""
Checkpoint 6: builds on Checkpoint 5 (run analysis/student_profiles.py first).

  1. PCA                      on the same 7 standardised features, then k-means on the PC scores
  2. compare clustering       k-means vs GMM, hierarchical and k-medoids, and hierarchical linkages

Figures go to checkpoint6/figures/, printed results to the terminal.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
SEED = 0
FEATURES = ["switches_per_day", "nights_with_use", "night_frac", "morning_frac",
            "evening_frac", "social_frac", "long_lock_h"]

BLUE, ORANGE, AQUA, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#8a5cc2"
CLUSTER_COLORS = [BLUE, ORANGE, AQUA, PURPLE]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{FIG}/{name}.png", dpi=150)
    plt.close(fig)


feats_all = pd.read_csv(os.path.join(HERE, "..", "analysis", "student_features.csv"), index_col="uid")
feats = feats_all[FEATURES]

# Squeeze only the features that are lopsided (skewed). Checkpoint 5 also logged long_lock_h, which was
# already balanced (skew -0.28), and left social_frac (skew 3.04) as it was. Here: log the switches,
# square-root the social share (suits shares with many zeros), and leave long_lock_h alone.
X = feats.copy()
print("== skew before:", X.skew().round(2).to_dict())
X["switches_per_day"] = np.log1p(X.switches_per_day)
X["social_frac"] = np.sqrt(X.social_frac)
print("   skew after: ", X.skew().round(2).to_dict())
Z = StandardScaler().fit_transform(X)

# ------------------------------------------------------------------- 1. PCA
pca = PCA().fit(Z)
scores = pca.transform(Z)
evr = pca.explained_variance_ratio_
# Keep 3 PCs (82% of the variance). PC1 + PC2 only just reach 70% (70.5%), so PC3 (12%) is kept too;
# the scree plot flattens after PC3. PC4-PC7 are small and mostly noise, and keeping them lets the
# other clustering methods react to that noise.
n_keep = 3
S = scores[:, :n_keep]
loadings = pd.DataFrame(pca.components_[:n_keep].T, index=FEATURES,
                        columns=[f"PC{i + 1}" for i in range(n_keep)])
print("== PCA explained variance", np.round(evr, 3), "| cumulative", np.round(np.cumsum(evr), 3))
print("   keep %d PCs (%.1f%% of variance); eigenvalues %s; Kaiser rule (eigenvalue > 1) would keep %d"
      % (n_keep, 100 * np.cumsum(evr)[n_keep - 1], np.round(pca.explained_variance_, 2),
         (pca.explained_variance_ > 1).sum()))
print(loadings.round(2).to_string())

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.5]})
axes[0].bar(range(1, len(evr) + 1), evr * 100, color=BLUE, width=.7)
axes[0].plot(range(1, len(evr) + 1), np.cumsum(evr) * 100, color=INK2, marker="o", ms=4, lw=1.5)
axes[0].axvline(n_keep + .5, color=INK2, ls="--", lw=1)
axes[0].text(n_keep + .4, 50, "kept | dropped", ha="center", fontsize=8, color=INK2,
             bbox=dict(facecolor="#fcfcfb", edgecolor="none"))
axes[0].set_xlabel("principal component")
axes[0].set_ylabel("% of variance explained")
axes[0].set_title("Scree plot (line = running total)")
# one bar per kept component, top to bottom PC1, PC2, PC3 within each feature
y = np.arange(len(loadings))
h = .8 / n_keep
for i, col in enumerate(loadings.columns):
    axes[1].barh(y + .4 - h * (i + .5), loadings[col], height=h * .95, color=CLUSTER_COLORS[i],
                 label=f"{col} ({evr[i]:.0%})")
axes[1].set_yticks(y, loadings.index, fontsize=8)
axes[1].axvline(0, color=INK2, lw=.8)
axes[1].set_title("What each kept component is made of (loadings)")
axes[1].legend(frameon=False, fontsize=8)
save(fig, "01_pca")

# ------------------------------------------------ k-means on the PCA scores
K_RANGE = range(2, 7)
sil_km, inertia = {}, {}
for k in K_RANGE:
    fit = KMeans(k, n_init=50, random_state=SEED).fit(S)
    sil_km[k] = silhouette_score(S, fit.labels_)
    inertia[k] = fit.inertia_
best_k = max(sil_km, key=sil_km.get)

km = KMeans(best_k, n_init=50, random_state=SEED).fit_predict(S)
# number the groups by switches per day, as in Checkpoint 5
order = np.argsort([feats.switches_per_day.values[km == c].mean() for c in range(best_k)])
km = np.argsort(order)[km]
cp5 = feats_all.cluster.values - 1
print("\n== k-means on %d PCs: silhouette by k %s -> k = %d, sizes %s"
      % (n_keep, {k: round(float(v), 3) for k, v in sil_km.items()}, best_k, np.bincount(km).tolist()))
print("   inertia by k", {k: round(float(v), 1) for k, v in inertia.items()})
print("   agreement with Checkpoint 5 groups: ARI %.2f; students that changed group: %s"
      % (adjusted_rand_score(cp5, km), list(feats.index[cp5 != km])))


fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
axes[0].plot(list(K_RANGE), list(inertia.values()), color=INK2, marker="o", ms=7, lw=2)
axes[0].set_ylabel("inertia (lower = tighter groups)")
axes[0].set_title("Elbow")
axes[1].plot(list(K_RANGE), list(sil_km.values()), color=BLUE, marker="o", ms=7, lw=2)
axes[1].plot(best_k, sil_km[best_k], "o", ms=13, mfc="none", mec=ORANGE, mew=2)
axes[1].set_ylim(0, .5)      # full scale, so small differences don't look big
axes[1].set_ylabel("silhouette (higher = more separate)")
axes[1].set_title("Silhouette: k = %d is highest" % best_k)
for ax in axes:
    ax.set_xticks(list(K_RANGE))
    ax.set_xlabel("number of groups k")
fig.suptitle("Choosing k for k-means on the %d PCA scores" % n_keep, x=.01, ha="left", fontsize=10, color=INK2)
save(fig, "03_choosing_k")


def kmedoids(D, k, n_init=50, seed=SEED, max_iter=100):
    """k-medoids on a distance matrix: each centre is a real student (the medoid), chosen so the
    total distance from students to their medoid is as small as possible. Best of n_init starts."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        med = rng.choice(len(D), k, replace=False)
        for _ in range(max_iter):
            lab = D[:, med].argmin(axis=1)
            new = np.array([np.flatnonzero(lab == c)[D[np.ix_(lab == c, lab == c)].sum(axis=1).argmin()]
                            for c in range(k)])
            if set(new) == set(med):
                break
            med = new
        lab = D[:, med].argmin(axis=1)
        cost = D[np.arange(len(D)), med[lab]].sum()
        if best is None or cost < best[0]:
            best = (cost, lab, med)
    return best[1], best[2]


def align(ref, lab):
    """Renumber lab so its groups match ref's as closely as possible (only for colours/tables)."""
    k = max(ref.max(), lab.max()) + 1
    cont = np.array([[np.sum((ref == i) & (lab == j)) for j in range(k)] for i in range(k)])
    r, c = linear_sum_assignment(-cont)
    m = dict(zip(c, r))
    return np.array([m[x] for x in lab])


# ------------------------------------------------- 2. compare clustering methods
gmm = GaussianMixture(best_k, covariance_type="full", n_init=10, random_state=SEED).fit(S).predict(S)
# Ward linkage: merge the two groups whose merge adds the least spread (same idea as k-means)
ward = fcluster(linkage(S, method="ward"), best_k, criterion="maxclust") - 1
D = np.linalg.norm(S[:, None, :] - S[None, :, :], axis=2)
kmed, medoids = kmedoids(D, best_k)

methods = {"k-means": km, "GMM": align(km, gmm), "hierarchical": align(km, ward),
           "k-medoids": align(km, kmed)}
others = [n for n in methods if n != "k-means"]
agreement = pd.DataFrame({
    "agreement with k-means (ARI)": {n: adjusted_rand_score(km, methods[n]) for n in others},
    "same group as k-means": {n: f"{(methods[n] == km).mean():.0%}" for n in others},
}).sort_values("agreement with k-means (ARI)", ascending=False)
print("\n== other methods vs k-means (ARI: 1 = identical groups, 0 = chance), k = %d\n" % best_k,
      agreement.round(2).to_string())

heavy = km == best_k - 1                  # k-means' heavy late-night group (numbered last)
print("   heavy late-night students (k-means: %d) kept together by each method:" % heavy.sum(),
      {n: int(np.bincount(methods[n][heavy]).max()) for n in others})
all_agree = np.all([methods[n] == km for n in methods], axis=0)
print("   students all 4 methods put in the same group: %d of %d" % (all_agree.sum(), len(km)))

print("\n== hierarchical clustering: group sizes with each linkage (k = %d)" % best_k)
for method in ["ward", "single", "complete", "average"]:
    lab = fcluster(linkage(S, method=method), best_k, criterion="maxclust")
    alone = [u for c in sorted(set(lab)) if (lab == c).sum() <= 2 for u in feats.index[lab == c]]
    print("   %-9s %s%s" % (method, " / ".join(map(str, np.bincount(lab)[1:])),
                          f"   (on their own: {', '.join(alone)})" if alone else ""))

# Same picture as Checkpoint 5's 03_clusters.png (switches per day vs nights with use), one panel
# per method. The dots never move between panels; only the colours (groups) change.
GROUP_NAMES = ["Light, irregular", "Light, regular sleepers", "Heavy late-night"]
gnames = [GROUP_NAMES[c] if best_k == 3 else f"group {c + 1}" for c in range(best_k)]
px, py = np.log1p(feats.switches_per_day.values), feats.nights_with_use.values
fig, axes = plt.subplots(2, 2, figsize=(12, 8.6), sharex=True, sharey=True)
for ax, (n, lab) in zip(axes.flat, methods.items()):
    for c in range(best_k):
        m = lab == c
        ax.scatter(px[m], py[m], s=60, color=CLUSTER_COLORS[c], edgecolor="#fcfcfb", linewidth=1.5,
                   label=f"{c + 1}. {gnames[c]} ({m.sum()})", zorder=3)
    if n == "k-medoids":
        ax.scatter(px[medoids], py[medoids], s=220, facecolor="none", edgecolor=INK, linewidth=1.5,
                   label="medoid (most typical student)", zorder=4)
    agree = "" if n == "k-means" else f"   (agreement with k-means, ARI {adjusted_rand_score(km, lab):.2f})"
    ax.set_title(n + agree, fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
sw_ticks = [0, 1, 3, 10, 30]
for ax in axes[1]:
    ax.set_xticks(np.log1p(sw_ticks), sw_ticks)
    ax.set_xlabel("app switches per day (log scale)")
for ax in axes[:, 0]:
    ax.set_ylabel("share of nights with phone use")
fig.suptitle("Each dot is one student; the dots stay in place, only the group colours change. "
             "Other methods' groups are named after the k-means group they overlap most.",
             x=.01, ha="left", fontsize=10, color=INK2)
save(fig, "02_methods")

# k-means groups and PC scores, for the wellbeing comparison in final/
pd.DataFrame({"group": km + 1, "group_name": [gnames[c] for c in km],
              **{f"PC{i + 1}": scores[:, i] for i in range(n_keep)}}, index=feats.index) \
  .to_csv(os.path.join(HERE, "student_groups.csv"))
