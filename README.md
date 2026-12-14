# Types of smartphone users among college students

A data mining project on the [StudentLife dataset](https://www.kaggle.com/datasets/dartweichen/student-life):
49 Dartmouth students whose phones were sensed for a whole 10-week term in spring 2013, together with
their stress, depression, loneliness and GPA.

**Question:** can distinct types of phone users be found among the students, and do those types differ
in wellbeing and grades?

**Approach:** clean and merge about 2,000 raw per-student sensor files into hourly and daily tables,
describe each student with 7 phone-use features, look at the shape of the data with kernel density
estimation, reduce overlapping features with PCA, find groups with k-means, check those groups against
k-medoids, hierarchical clustering and a Gaussian mixture model, and compare the groups on wellbeing
and GPA.

**Main findings:**
- **One clear type: heavy late-night users** (20 of 49 students), who switched apps about 12 times a day
  and used the phone on about two thirds of their nights. Every clustering method found all 20 of them.
- **The other students were light users who differed in daily rhythm** (long overnight locks and morning
  use vs short locks and evening use), and that split was less certain.
- **Heavier, later phone use leaned toward more stress and depression,** but not significantly with 49
  students, and there was no clear link with GPA.

The full write-up is [final/REPORT.md](final/REPORT.md).

## Dataset

- **Source:** StudentLife, collected by Dartmouth College's computer science department (Wang et al.,
  2014, *StudentLife: Assessing mental health, academic performance and behavioral trends of college
  students using smartphones*, UbiComp, https://doi.org/10.1145/2632048.2632054). The original project
  page is no longer online, so this project uses the
  [Kaggle copy](https://www.kaggle.com/datasets/dartweichen/student-life).
- **Size:** about 2,000 files, 2.8 GB; about 99 million audio rows, 23 million activity rows and 2 million
  app snapshots.
- **Contents:** phone sensor inferences (activity, audio, conversation, phone lock, light, charging, GPS,
  wifi, Bluetooth), app usage snapshots, SMS and call logs, on-phone surveys (EMA), start- and
  end-of-term questionnaires, and GPA for 30 students.

The data is not included in this repository.

## How to reproduce

**1. Get the data.** Download the dataset from Kaggle, extract it, and put the extracted folder next to
`eda/`, named `dataset 2`:

```
Data-Mining-Project/
  dataset 2/   EMA/ app_usage/ calendar/ call_log/ dinning/ education/ sensing/ sms/ survey/
  eda/
```

**2. Create the environment** (Python 3; tested with 3.14):

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

**3. Run the scripts in order,** from the `Data-Mining-Project` folder. Each one uses the output of the
one before.

```bash
.venv/bin/python eda/build_features.py
.venv/bin/python eda/explore.py
.venv/bin/python analysis/student_profiles.py
.venv/bin/python checkpoint6/methods.py
.venv/bin/python final/wellbeing.py
.venv/bin/python final/association_rules.py
```

| Step | Script | What it does | Time |
|---|---|---|---|
| 1 | `eda/build_features.py` | cleans the raw files and builds the hourly, daily and per-student tables in `eda/processed/` | ~20 s, ~1.4 GB RAM |
| 2 | `eda/explore.py` | shape, missingness, summary statistics and exploratory figures | a few seconds |
| 3 | `analysis/student_profiles.py` | keeps good days, builds 7 features per student, KDE, first k-means | a few seconds |
| 4 | `checkpoint6/methods.py` | PCA, k-means on the PCA scores, comparison with k-medoids, hierarchical clustering and GMM | a few seconds |
| 5 | `final/wellbeing.py` | compares the groups on depression, stress, loneliness and GPA | a few seconds |
| 6 | `final/association_rules.py` | association rules between the groups and yes/no wellbeing items (support, confidence, lift) | under a second |

Every script prints its results to the terminal and saves its figures in its own `figures/` folder. The
saved output of each run is in that folder's `output.txt` (`eda/explore_output.txt` for step 2), so
every number in the report can be checked against it. Random steps use a fixed seed, so the results are
the same on every run.

## Repository layout

```
eda/                   Checkpoint 4: preprocessing and exploration
  build_features.py    raw files -> hourly / daily / per-student tables (eda/processed/, not in git)
  explore.py           shape, missingness, summary stats, figures (eda/figures/)
  probe*.py            first-pass structure checks of the raw files
  explore_output.txt   saved output of explore.py
  CODEWALK1_SUMMARY.md Checkpoint 4 write-up
analysis/              Checkpoint 5: features, KDE and k-means
  student_profiles.py  good days -> 7 features per student -> KDE -> k-means
  student_features.csv one row per student
  output.txt, figures/ saved output and plots
  README.md            step-by-step guide with questions and answers
  CHECKPOINT5_SUMMARY.md
checkpoint6/           Checkpoint 6: PCA and comparing clustering methods
  methods.py           PCA -> k-means, compared with k-medoids / hierarchical / GMM
  student_groups.csv   each student's group and PC scores
  output.txt, figures/ saved output and plots
  README.md            step-by-step guide
  CHECKPOINT6_SUMMARY.md
final/                 Final report
  wellbeing.py         groups vs depression, stress, loneliness and GPA
  association_rules.py rules like {Heavy late-night} -> {High stress}, with support, confidence and lift
  association_rules_output.txt  saved output of association_rules.py
  output.txt, figures/ saved output and plots
  README.md            guide to the tests and results
  REPORT.md            the final report
requirements.txt       pinned Python packages
```

## Methods, by course topic

| Course topic | Used for |
|---|---|
| Density estimation (histograms, KDE, Silverman's and Scott's rules) | the shape of daily phone use and late-night use |
| Dimensionality reduction (PCA) | merging overlapping features into 3 components |
| Clustering (k-means, k-medoids, hierarchical with Ward linkage, GMM fitted with EM) | finding types of phone users and checking them |
| Cluster evaluation (elbow, silhouette, adjusted Rand index) | choosing k and measuring agreement between methods |
| Association rules (support, confidence, lift) | describing how the groups line up with stress, depression, loneliness and GPA |
