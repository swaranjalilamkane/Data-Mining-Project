# Types of Smartphone Users Among College Students: Mining the StudentLife Dataset

**Course:** Data Mining Techniques
**Name:** Swaranjali Kulbhushan Lamkane
**Code:** https://github.com/swaranjalilamkane/Data-Mining-Project

## 1. Introduction and background

Phone and social media use among young people is a major public concern; in 2024 the heads of several
large platforms were questioned by the US Senate about it. I wanted to study real phone use rather
than self-reports, so I chose the StudentLife dataset (Wang et al., 2014). It was collected at Dartmouth College in spring 2013: 49 students carried
phones running a sensing app for the whole 10-week term, and also answered surveys about their stress,
depression, loneliness and sleep.

My main question was: **can distinct types of phone users be found among the students, and do those
types differ in wellbeing and grades?** My proposal also asked about session lengths, but the data
can't measure them (Section 2.3), so I reframed the work around how often, how late and when in the
day students used their phones.

The dataset is large and messy: about 2,000 per-student files (2.8 GB), with about 99 million audio
rows, 23 million activity rows and 2 million app snapshots.

## 2. Exploratory analysis and preprocessing

### 2.1 What the raw data looks like

The data comes as one file per student for each source:

| Source | What it holds | How often |
|---|---|---|
| Phone sensors (activity, audio, conversation, phone lock, dark, charging, GPS, wifi, Bluetooth) | the phone's guess, not raw signals: e.g. "still / walking / running", "silence / voice / noise" | every 1–3 seconds, or start and end times |
| App usage | a snapshot of all running apps; the first row is the app on screen | every 20 minutes |
| SMS and call logs | message and call events | when they happen |
| EMA | short surveys on the phone, e.g. "How stressed are you right now?" (26 types, JSON) | when the student answered |
| Questionnaires | depression (PHQ-9), stress (PSS), loneliness and 5 others | start and end of term |
| Grades | GPA | 30 of the 49 students |

The biggest challenge was that every source recorded at a different rate, so the files couldn't be
joined on their timestamps directly.

### 2.2 Preprocessing decisions

1. **Time zone.** Timestamps were in UTC, 4 hours ahead of Dartmouth. The first reading of the term is
   4:00 UTC, which is exactly local midnight, so I converted everything to local time and kept only
   the term (March 27 to May 31). Otherwise phone use at 10 pm would look like 2 am.
2. **Messy files.** Some files had hidden characters at the start, spaces in column names, an extra
   comma at the end of every line and an empty line after every row. I cleaned these, sorted the app
   files (they were out of time order) and removed repeated audio readings (about 5%).
3. **Merging on a common grid.** I summarised every source per student per hour (for example "share of
   the hour that was quiet" or "minutes the phone was locked") and joined them onto a full calendar of
   every hour of the term. Starting from the full calendar means an hour with no data still appears,
   as missing, instead of silently disappearing. This gave three tables: hourly (77,616 rows), daily
   (3,234 rows = 49 students × 66 days) and one row per student with survey scores and GPA (49 rows).
4. **Measuring phone use.** The app data doesn't say when a student opened or closed the phone; it only
   shows which app was on screen every 20 minutes. So I counted how often the app on screen changed
   between snapshots, as a sign the student used the phone. The study's own survey app, Paco, was on
   screen in 40% of snapshots because students were asked to open it, so changes to or from Paco were
   not counted.
5. **Missing is not zero.** If the phone recorded nothing for an hour, I kept that hour as missing.
   26 SMS files and 29 call files had no message details at all, so they were marked missing, not
   "0 texts". My first version turned these into zeros by mistake; the missingness chart caught it.
6. **Survey codes.** The stress answers were numbered out of order (4 and 5 meant "feeling good"), so I
   renumbered them from 1 (great) to 5 (stressed out). Sleep answers were codes, which I turned into
   hours, and the positively worded questionnaire items were reverse-scored.

The whole preprocessing pipeline runs in about 20 seconds with 1.4 GB of memory on a laptop, because it
reads one student at a time and keeps only the hourly summaries. No sampling was needed.

### 2.3 What surprised me

- **Phone-lock periods were only recorded when they lasted 1 to 10 hours,** and apps only every 20
  minutes, so session lengths can't be measured. This is why I reframed my questions.
- **Coverage varied a lot.** The median student's phone recorded 87% of hours, but 12 students were below
  70%, and u39 only 30%.
- **Night-time lock minutes didn't match self-reported sleep at all** (Spearman ρ ≈ 0.00), so the phone
  can't be used as a sleep tracker here.

## 3. Data mining analysis

### 3.1 One row per student

I kept only **good days**: days where the phone recorded at least 18 of 24 hours and the app logger
saved at least half of its snapshots. Otherwise a phone that was off would look like a student who
didn't use it. This kept 2,460 of 3,234 days, and every student kept at least 17.

From the good days I described each student with **7 phone-use features**: app switches per day
(median day); share of nights with any use between midnight and 6 am; share of their use at night, in
the morning and in the evening; share of time a social app was on screen; and hours per day the phone
sat locked for an hour or more (mostly sleep). Medians stop one odd day from changing a profile, and
shares keep "when" separate from "how much". Surveys were kept out, so they could test the groups later.

### 3.2 Density estimation: the shape of the data (Module 3)

Before choosing a method I looked at the shape of the data with histograms and **kernel density
estimation (KDE)** (VanderPlas, 2016), which places a small bell curve on every data point and adds them up. The bandwidth
(how wide each bell is) came from **Silverman's rule** (Silverman, 1986), checked against **Scott's rule**; both gave
almost the same curves, so the result doesn't depend on that choice.

- **Daily use was very skewed:** 22% of good days had no app switches at all, the other days centred
  around 12, and the heaviest day had 93.
- **Most students rarely used the phone at night** (peak at about 1 in 6 nights), but a smaller,
  spread-out group did on most nights.
- With one peak and a long tail, KDE showed that students differed a lot but not whether they formed
  separate types. That was the reason to cluster.

### 3.3 Preparing the features and PCA (Module 4)

**Skew.** Because k-means and PCA work with distances and variance, very lopsided features let a single
student dominate. I checked each feature's skewness and only transformed the lopsided ones: a log for
switches per day (skew 1.31 to 0.08) and a square root for the social-app share (3.04 to 1.46). Then I
standardised all 7, so each one had an equal say.

**PCA.** Some features said the same thing: students who switched apps a lot also used the phone on
more nights (correlation 0.87), so k-means would count that idea more than once. **Principal component
analysis** (Leskovec et al., 2014, Ch. 11) turns overlapping features into new directions that don't overlap, each one a weighted mix
of all 7 features. I kept **3 components, which explained 82%** of the differences between students:
PC1 and PC2 only just reached the common 70% cut-off (70.5%), and the scree plot flattens after PC3.

- **PC1 (41%) was "how much and how late they use the phone"**: mostly nights with use (+0.56),
  switches (+0.55) and social apps (+0.50).
- **PC2 (30%) was "morning person vs night owl"**: morning use (+0.60) and long locks (+0.46) against
  night (−0.47) and evening use (−0.44).

PCA separated *how much* students used the phone from *when* they used it, without being told to.

### 3.4 Clustering (Module 5)

**k-means** (Leskovec et al., 2014, Ch. 7) splits students into k groups by placing k centres, giving each student to the nearest one,
moving each centre to the middle of its group and repeating. I used it as the main method because each
centre is a typical student I can describe. It was run 50 times from different random starts.

**Choosing k.** I tried k = 2 to 6. The **elbow** (inertia, the total squared distance from students to
their group's centre) had its biggest drop from 2 to 3 groups, and the **silhouette** (how much closer
each student is to their own group than to the next one) was highest at k = 3 (0.36). Both pointed to
3 groups, but the silhouette values were close (0.33–0.36), so the groups overlap.

| Group | Students | Switches/day | Nights with use | Long locks |
|---|---|---|---|---|
| Light, irregular | 11 | ~1 | 16% | ~6 h |
| Light, regular sleepers | 18 | ~2 | 15% | ~14 h |
| Heavy late-night | 20 | ~12 | 68% | ~10 h |

**Checking with other methods.** k-means always returns groups, even when there are none, so I compared
it with three methods that work differently, on the same 3 PCA scores:

- **k-medoids:** like k-means, but each centre must be a real student. It isn't in scikit-learn, so I
  wrote a short version myself.
- **Hierarchical clustering (Ward linkage; James et al., 2023, §12.4):** keeps merging the two groups whose merge adds the least
  spread inside the groups, the same quantity k-means minimises.
- **Gaussian mixture model (GMM; VanderPlas, 2016, §05.12):** bell-shaped clouds of any shape and size, fitted with EM, giving
  each student a probability of belonging to each cloud.

Agreement was measured with the **adjusted Rand index (ARI)**, which checks every pair of students for
whether both methods put them together, corrected for chance (1 = identical, 0 = random):

| Method | ARI with k-means | Same group as k-means |
|---|---|---|
| k-medoids | 0.93 | 98% |
| Hierarchical (Ward) | 0.85 | 94% |
| GMM | 0.59 | 84% |

All three methods kept **all 20 heavy late-night students together**, and 38 of 49 students were placed
in the same group by all four methods. I also tried single, complete and average linkage, but they only
split off the most extreme students (for example 47 / 1 / 1), because my students form one continuous
spread with no clear gaps except around a few extreme students.

### 3.5 Do the groups differ in wellbeing and grades?

To compare the groups, I used association rules (Leskovec et al., 2014, Ch. 6). I treated each student
as a "basket" of items: their phone-use group, plus yes/no items made from the end-of-term surveys and
GPA. High stress and lonely meant a score at or above the class median (18 for stress, 40 for
loneliness), depressed meant a PHQ-9 score of 10 or more (the standard cut-off), and low GPA meant a GPA
below the median (3.49). Each rule was counted only over the students who answered that survey. For a
rule {group} → {item}, confidence is the share of the group with the item, and lift is the confidence
divided by the share of all students with the item. A lift of 1 means no link, and above 1 means more
likely than average.

| Rule | Confidence | All students | Lift | Students |
|---|---|---|---|---|
| {Light, irregular} → {Low GPA} | 80% | 50% | 1.60 | 4 of 5 |
| {Heavy late-night} → {High stress} | 73% | 51% | 1.43 | 11 of 15 |
| {Heavy late-night} → {Depressed} | 23% | 18% | 1.25 | 3 of 13 |
| {Light, regular sleepers} → {Depressed} | 22% | 18% | 1.21 | 4 of 18 |
| {Heavy late-night} → {Lonely} | 62% | 54% | 1.14 | 8 of 13 |

The clearest rule was {Heavy late-night} → {High stress}: 73% of heavy users had high stress, against
51% of all students, so they were 43% more likely than average (lift 1.43), and the rule rests on 11 of
15 students. Heavy users were also slightly more likely to be lonely (lift 1.14). The depression rules
were weak, and heavy users and regular sleepers came out about the same. The highest lift, 1.60 for
light irregular users and low GPA, rests on only 5 students, so I don't read much into it. Association
rules describe patterns but not whether they could be chance, so I also checked the same differences
with rank-based tests (Kruskal-Wallis, Mann-Whitney and Spearman correlation, with a Holm correction for
running 28 tests), and none were significant. Heavy late-night users lean toward more stress, but with
groups this small it is a hint, not proof.

## 4. Discussion

### 4.1 What I found

1. **There is one clear type of phone user: heavy late-night users,** about 40% of the students. They
   switched apps about 12 times a day and used the phone on about two thirds of their nights, and every
   clustering method found all 20 of them.
2. **The other students were light users who differed in daily rhythm, not in how much they used the
   phone.** Regular sleepers left the phone alone for long stretches and used it in the morning;
   irregular users had short lock periods and more evening use. This split was less certain: GMM drew
   it differently.
3. **Overall, students sat more on a sliding scale than in sharply separate groups** (silhouette 0.36),
   with one clear group at the heavy end.
4. **Heavier, later phone use leaned toward worse wellbeing,** especially stress, but the evidence was
   weak and not statistically significant. Phone-use type was not clearly linked to GPA.

### 4.2 Limitations

- **49 students is small.** The groups had 11 to 20 students, and surveys and GPA were missing for many
  (GPA for only 30), so the tests could only detect large differences.
- **Phone use is measured roughly.** App changes every 20 minutes miss short checks, and lock periods
  under an hour were never recorded, so session length couldn't be measured.
- **The light irregular group is partly a data-quality effect.** 7 of its 11 students had fewer than 40
  good days, so some of their "irregular" look may come from gaps in recording. Their lower GPA rests
  on only 5 students and was not significant (p = 0.07).
- **Associations, not causes.** Even a clear link between late-night use and stress wouldn't show which
  one causes the other.
- **One term, one college, 2013.** Phones and apps have changed a lot since then.

### 4.3 What I'd do differently or explore next

- **Use a richer usage signal,** such as screen on/off events, to measure session lengths and answer my
  original question about prolonged use.
- **Look within students over time,** for example whether a student's phone use rises in the weeks their
  stress does, instead of only comparing students with each other.
- **Add context with association rules (Module 1),** using location from the wifi data, time of day,
  movement and conversation, to see which situations go together with heavy phone use.
- **Re-run the clustering on a larger, more recent cohort** to see if the heavy group appears again.

## 5. Code and reproducibility

Code, figures and saved outputs: https://github.com/swaranjalilamkane/Data-Mining-Project. The README
explains where the data comes from, how to set it up and the order to run the scripts in; every number
here comes from the saved outputs there.

## References

1. Wang, R., Chen, F., Chen, Z., Li, T., Harari, G., Tignor, S., Zhou, X., Ben-Zeev, D., & Campbell,
   A. T. (2014). StudentLife: Assessing mental health, academic performance and behavioral trends of
   college students using smartphones. *Proceedings of UbiComp 2014*.
   https://doi.org/10.1145/2632048.2632054
2. García, S., Ramírez-Gallego, S., Luengo, J., Benítez, J. M., & Herrera, F. (2016). Big data
   preprocessing: Methods and prospects. *Big Data Analytics, 1*, Article 9.
   https://doi.org/10.1186/s41044-016-0014-0
3. Silverman, B. W. (1986). *Density Estimation for Statistics and Data Analysis.* Chapman and Hall.
4. Ward, J. H. (1963). Hierarchical grouping to optimize an objective function. *Journal of the
   American Statistical Association, 58*(301), 236–244. https://doi.org/10.1080/01621459.1963.10500845
5. Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of
   cluster analysis. *Journal of Computational and Applied Mathematics, 20*, 53–65.
   https://doi.org/10.1016/0377-0427(87)90125-7
6. Hubert, L., & Arabie, P. (1985). Comparing partitions. *Journal of Classification, 2*, 193–218.
   https://doi.org/10.1007/BF01908075
7. Leskovec, J., Rajaraman, A., & Ullman, J. D. (2014). *Mining of Massive Datasets* (v2.1). Cambridge
   University Press. Free online at http://www.mmds.org
8. VanderPlas, J. (2016). *Python Data Science Handbook.* O'Reilly Media. Sections 05.12 (Gaussian
   mixture models) and 05.13 (kernel density estimation). https://jakevdp.github.io/PythonDataScienceHandbook/
9. James, G., Witten, D., Hastie, T., Tibshirani, R., & Taylor, J. (2023). *An Introduction to Statistical
   Learning with Applications in Python.* Springer. Section 12.4, Clustering Methods. https://www.statlearning.com/

## Appendix: figures

![Figure A1. Sensing coverage: share of each day's hours with activity data, per student.](../eda/figures/01_coverage_heatmap.png)

![Figure A2. Phone-lock interval lengths: no lock shorter than 60 minutes was recorded.](../eda/figures/02_phonelock_durations.png)

![Figure A3. KDE of daily app switches (all good days) and of the share of nights with phone use (per student), with Silverman's and Scott's bandwidths.](../analysis/figures/01_kde.png)

![Figure A4. PCA: scree plot and the loadings of the 3 kept components.](../checkpoint6/figures/01_pca.png)

![Figure A5. Choosing k for k-means: elbow and silhouette.](../checkpoint6/figures/03_choosing_k.png)

![Figure A6. The same students grouped by k-means, GMM, hierarchical clustering and k-medoids.](../checkpoint6/figures/02_methods.png)

