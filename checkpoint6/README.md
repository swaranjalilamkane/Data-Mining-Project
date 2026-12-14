# Checkpoint 6: Full Guide

Checkpoint 6 adds two things to Checkpoint 5:

1. PCA before k-means
2. a comparison of k-means with other clustering methods from class (GMM, hierarchical clustering,
   k-medoids)

The short write-up is [CHECKPOINT6_SUMMARY.md](CHECKPOINT6_SUMMARY.md).

## Files

| File | What it is |
|---|---|
| `methods.py` | the whole Checkpoint 6 analysis |
| `output.txt` | everything the script prints |
| `figures/01_pca.png` | how much each PCA component explains, and what PC1, PC2 and PC3 are made of |
| `figures/02_methods.png` | the same students grouped by the 4 methods |
| `figures/03_choosing_k.png` | elbow and silhouette for choosing the number of groups |

Run it from the `Data-Mining-Project` folder, after `eda/build_features.py` and
`analysis/student_profiles.py` have been run once:

```bash
.venv/bin/python checkpoint6/methods.py
```

It uses the same 49 students, the same 7 features and the same good days as Checkpoint 5, so the
results can be compared directly.

---

## Step 1: PCA before k-means

### Why
Some of the 7 features say the same thing. Students who switch apps a lot also use the phone on more
nights (correlation 0.87), and the social-app share goes with both (about 0.75). k-means measures
distance across all 7 features, so that one idea ("uses the phone a lot") gets counted more than once.

### The idea
PCA turns the 7 overlapping features into new ones that don't overlap:

1. It finds the direction where students differ the most. That's PC1.
2. Then the next biggest direction, at a right angle to the first, so it holds new information. That's
   PC2.
3. And so on, up to PC7. The first few hold most of the information; the last ones are mostly noise.

Each component is a mix of all 7 features. The mix weights, called **loadings**, say what the component
means. A student's score on a component is a weighted sum of their standardised features, using those
loadings. No feature is ever removed; only components are kept or dropped.

### Decision 1: squeeze only the lopsided features
PCA follows variance, so one extreme student on a lopsided feature can pull a whole component. I
checked how lopsided (skewed) each feature is; near 0 means balanced:

| Feature | Skew | Checkpoint 5 | Checkpoint 6 | Skew after |
|---|---|---|---|---|
| switches per day | 1.31 | log | log (kept) | 0.08 |
| social-app share | 3.04 | nothing | square root | 1.46 |
| long-lock hours | −0.28 | log | nothing | −0.28 |

Long-lock hours was already balanced, and the log made the one student with 0 long locks (u39) look
extreme. The social-app share was the most lopsided feature: one student (u31) sat far above everyone.
A square root suits shares with many zeros.

### Decision 2: how many components
Keep 3 of the 7 components, which hold 82% of the differences between students. PC1 and PC2 only just
reach 70% (70.5%), so PC3 (12%) is kept too; the scree plot flattens after PC3. PC4 to PC7 are small and
mostly noise. Keeping them let the other clustering methods react to that noise: with 6 components,
k-medoids agreed with k-means at only 0.43–0.55.

### Result (`figures/01_pca.png`)

| Component | Share | Running total | Main features | Meaning |
|---|---|---|---|---|
| PC1 | 41% | 41% | nights with use (+0.56), switches (+0.55), social apps (+0.50) | how much and how late they use the phone |
| PC2 | 30% | 70% | morning use (+0.60), long locks (+0.46), night share (−0.47), evening share (−0.44) | morning person vs night owl |
| PC3 | 12% | 82% | long locks (+0.70), night share (+0.56), social apps (−0.31) | smaller mixed pattern |
| PC4–PC7 (dropped) | 8%, 5%, 4%, 1% | 100% | mixed | mostly noise |

k-means on the 3 PCA scores found the same 3 types of students as Checkpoint 5 (silhouette 0.36, k = 3
still the best). Only 3 students (u00, u12, u54) moved, from the regular sleepers to the heavy group
(agreement with Checkpoint 5, ARI = 0.80):

| Group | Students | Switches/day | Nights with use | Long locks |
|---|---|---|---|---|
| 1. Light, irregular | 11 | ~1 | 16% | ~6 h |
| 2. Light, regular sleepers | 18 | ~2 | 15% | ~14 h |
| 3. Heavy late-night | 20 | ~12 | 68% | ~10 h |

### How to read the PCA chart
- **Left, scree plot:** the bars are how much each component explains, and the line is the running
  total. The dashed line separates the 3 kept components from the dropped ones.
- **Right, loadings:** what each of the 3 kept components is made of: PC1 (blue), PC2 (orange) and PC3
  (green). A bar to the right pushes a student up that component, a bar to the left pushes them down,
  and a bar near 0 means the feature hardly matters for it.


### Choosing k (`figures/03_choosing_k.png`)
k-means was run again for k = 2 to 6 on the 3 PCA scores, 50 starts each.

| k | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| inertia | 175 | 119 | 90 | 72 | 62 |
| silhouette | 0.34 | **0.36** | 0.34 | 0.34 | 0.33 |

- **Elbow (left):** inertia is the total squared distance from each student to their group's centre;
  lower means tighter groups. It always falls with more groups. The biggest drop is from 2 to 3 groups
  (56), then the drops get smaller (29, 18, 10), so there is a mild bend at k = 3.
- **Silhouette (right):** for each student, how much closer they are to their own group than to the
  next one; higher means more separate groups. k = 3 is highest (circled), but all values are close
  (0.33–0.36), so the groups overlap. The y axis starts at 0 so small differences don't look big.
- **Decision:** k = 3. Both charts point to it, and three groups are easy to describe.
---

## Step 2: Compare k-means with other clustering methods

### Why
k-means always returns groups, even when there are none. If other methods, which work in different
ways, find the same groups, the groups are more likely to be real.

### The methods (all on the same 3 PCA scores, all with k = 3)

| Method | How it works | How it differs from k-means |
|---|---|---|
| k-means | centres are averages; each student goes to the nearest centre | (reference) |
| GMM (Gaussian mixture model) | assumes the data is a mix of bell-shaped clouds, fitted with EM: guess each student's probability of belonging to each cloud, update the clouds, repeat | soft membership; clouds can be oval and different sizes |
| Hierarchical | starts with every student alone, then keeps merging the two closest groups, until 3 are left | builds a tree from the bottom up; no random start |
| k-medoids | like k-means, but each centre must be a real student (the medoid) | less pulled by extreme students |

k-medoids isn't in scikit-learn, so `methods.py` has a short version of it: pick k students as centres,
give everyone to the nearest one, move each centre to the student with the smallest total distance to
the rest of its group, repeat; best of 50 random starts.

### How agreement is measured
**ARI (adjusted rand index)** compares two groupings of the same students: 1 means identical groups, 0
means no more alike than chance. The group numbers themselves don't matter, only who is grouped with
whom.

### Result (`figures/02_methods.png`)

| Method | Agreement with k-means (ARI) | Same group as k-means |
|---|---|---|
| k-medoids | 0.93 | 98% |
| Hierarchical | 0.85 | 94% |
| GMM | 0.59 | 84% |

- All three methods kept the whole heavy late-night group (all 20 students) together.
- k-medoids and hierarchical clustering also mostly agreed on the split of the light users. GMM made a
  smaller light-irregular group (6 students).
- 38 of 49 students were placed in the same group by all four methods.
- Before the two decisions in step 1 (current logs, 6 components), agreement was much lower: k-medoids
  0.55, hierarchical 0.39, GMM 0.38.

### Hierarchical linkage
Hierarchical clustering keeps merging the two closest groups, and the **linkage** decides what
"closest" means.

- **Ward** (used): merge the two groups whose merge adds the least spread inside the groups:

  $$\Delta(A, B) = \frac{n_A \, n_B}{n_A + n_B} \; \lVert c_A - c_B \rVert^2$$

  where $n_A, n_B$ are the group sizes and $c_A, c_B$ the group centres. That spread is the same thing
  k-means keeps small, so the comparison is fair.
- **Single:** distance between the two closest students of the two groups.
- **Complete:** distance between the two farthest students.
- **Average:** the average distance over all pairs.

| Linkage | Group sizes |
|---|---|
| Ward | 20 / 17 / 12 |
| Single | 47 / 1 / 1 |
| Complete | 34 / 13 / 2 |
| Average | 32 / 16 / 1 |

Single linkage put 47 students in one group and left the two most extreme students (u31 and u39) on
their own. Complete and average linkage also set the most extreme light users (u25, u39) apart, which
wasn't useful.

### How to read the chart
- Each dot is one student. Left to right: app switches per day (log scale). Bottom to top: share of
  nights with phone use.
- There is one panel per method. The dots stay in the same place in every panel; only the colours
  (groups) change. A dot that changes colour between panels is a student the methods disagree on.
- The other methods' groups are named after the k-means group they overlap most.
- In the k-medoids panel, the black circles are the medoids, the most typical real student of each
  group.

### Conclusion
The heavy late-night group is solid: every method finds all 20 of its students. The two light groups
are mostly confirmed by k-medoids and hierarchical clustering, but GMM splits them differently, so the
line between the two light groups is less certain than the line between light and heavy users.

---

## Next steps

1. **Compare the groups with wellbeing and GPA.** Check whether the heavy late-night group differs from
   the others in stress, depression, loneliness and GPA.
2. **Final report preparation.** Put Checkpoints 4 to 6 together into the final report.
