# Final report: wellbeing and GPA

The last step before the final report: do the 3 phone-use groups from Checkpoint 6 differ in
depression, stress, loneliness and GPA?

## Files

| File | What it is |
|---|---|
| `wellbeing.py` | the comparison |
| `output.txt` | everything the script prints |
| `figures/01_wellbeing.png` | end-of-term depression, stress, loneliness and GPA by group |
| `association_rules.py` | the same question as association rules (support, confidence, lift) |
| `association_rules_output.txt` | everything that script prints |

Run it from the `Data-Mining-Project` folder, after `checkpoint6/methods.py` (which saves the groups to
`checkpoint6/student_groups.csv`):

```bash
.venv/bin/python final/wellbeing.py
.venv/bin/python final/association_rules.py
```

## The data
From the surveys taken at the start (pre) and end (post) of term:

| Measure | Scale | Higher means | Students with an answer |
|---|---|---|---|
| Depression (PHQ-9) | 0–27 | worse | 46 start, 38 end |
| Stress (PSS) | 0–40 | worse | 44 start, 39 end |
| Loneliness (UCLA) | 20–80 | worse | 46 start, 37 end |
| GPA | 0–4 | better | 30 |

## The tests, and why
- **Kruskal-Wallis:** do the 3 groups differ? It compares ranks, not raw scores, so it doesn't need
  bell-shaped data. That suits small groups (5 to 19 students per measure) and skewed scores.
- **Mann-Whitney, heavy vs rest:** the main question is whether the heavy late-night group differs from
  everyone else, so this compares that group with the other two together. Its **effect size**
  (rank-biserial) says how big the difference is: 0 = none, 1 = every heavy student scores higher than
  every other student. Roughly, 0.1 is small, 0.3 moderate and 0.5 large.
- **Spearman correlation with PC1 and PC2:** instead of groups, does a score go up or down along the
  "how much and how late" scale (PC1) or the "morning person vs night owl" scale (PC2)?
- **Holm correction:** 28 tests were run (7 measures × 4 tests). Running that many, one could look
  significant by chance alone. Holm adjusts the p-values for that: the smallest is multiplied by 28,
  the next by 27, and so on.

## Results

**Medians by group:**

| Measure | Light, irregular | Light, regular sleepers | Heavy late-night | p (3 groups) | p (heavy vs rest) | effect |
|---|---|---|---|---|---|---|
| Depression, start | 5 | 3 | 5 | 0.34 | 0.23 | 0.21 |
| Depression, end | 6 | 3.5 | 7 | 0.41 | 0.19 | 0.26 |
| Stress, start | 14.5 | 17.5 | 19.5 | 0.38 | 0.17 | 0.25 |
| Stress, end | 16 | 17 | **21** | 0.21 | 0.08 | **0.34** |
| Loneliness, start | 35 | 40 | 44 | 0.20 | 0.33 | 0.17 |
| Loneliness, end | 38 | 40 | 43 | 0.65 | 0.73 | 0.07 |
| GPA | 2.9 (5 students) | 3.6 | 3.5 | 0.17 | 0.60 | 0.12 |

**Along the PCA scales:**
- PC1 (how much and how late) goes with higher end-of-term stress (ρ = +0.31, p = 0.06) and depression
  (ρ = +0.26, p = 0.11).
- PC2 (morning person) goes with lower start-of-term depression (ρ = −0.32, p = 0.03).

**After Holm correction:** none of the 28 tests is significant. Only 1 was below 0.05 before
correction (PC2 and depression), which is about what chance alone would give with 28 tests.

## What it means
- **The direction is consistent:** the heavy late-night group has the highest median end-of-term
  stress, depression and loneliness, and the regular sleepers have the lowest depression. Heavier, later
  use leans toward worse wellbeing, and a regular morning routine toward better.
- **The biggest difference is end-of-term stress:** heavy users have a median of 21 vs 16–17, a moderate
  effect (0.34), but not significant (p = 0.08).
- **But none of it is statistically significant,** especially after correcting for the number of tests.
  With 37–46 students per survey, and only 5 to 19 per group, the tests can only detect large
  differences.
- **GPA shows no pattern:** the light irregular group looks lower (2.9), but only 5 of its students have
  a GPA.

So the honest conclusion is: **a consistent hint, not a finding.** Phone-use type is not clearly linked
to wellbeing or GPA in this sample.

## The same question as association rules
`association_rules.py` asks the question in a simpler way, using association rules (Module 1). Each
student is a "basket" of items: their phone-use group, plus yes/no items made from the end-of-term
surveys and GPA.

| Item | Yes when |
|---|---|
| High stress | PSS at or above the class median (18) |
| Depressed | PHQ-9 of 10 or more, the standard cut-off for moderate depression |
| Lonely | loneliness at or above the class median (40) |
| Low GPA | GPA below the class median (3.49) |

For each rule {group} -> {item}: **support** is the share of students with both, **confidence** is the
share of the group with the item, and **lift** is confidence divided by the share of everyone with the
item (1 = no link, above 1 = more likely than average). Each rule is counted only over the students who
answered that measure.

| Rule | Confidence | Everyone | Lift | Students |
|---|---|---|---|---|
| {Light, irregular} -> {Low GPA} | 80% | 50% | 1.60 | 4 of 5 |
| {Heavy late-night} -> {High stress} | 73% | 51% | 1.43 | 11 of 15 |
| {Heavy late-night} -> {Depressed} | 23% | 18% | 1.25 | 3 of 13 |
| {Light, regular sleepers} -> {Depressed} | 22% | 18% | 1.21 | 4 of 18 |
| {Heavy late-night} -> {Lonely} | 62% | 54% | 1.14 | 8 of 13 |

The full list is in `association_rules_output.txt`.

**What it means:** heavy late-night users were 43% more likely than average to have high stress, which
matches the tests above. The depression rules are weak, and both the heavy users and the regular sleepers
come out about the same. The low-GPA rule for the light irregular group has the highest lift but rests on
only 5 students. Rules describe patterns but don't say whether they could be chance, so the tests above
are what show that none of these differences is statistically significant.
