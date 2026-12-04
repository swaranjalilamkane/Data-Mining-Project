# Checkpoint 5: Early Results

**Course:** Data Mining Techniques
**Name:** Swaranjali Kulbhushan Lamkane


## What I've done

My question is whether students fall into different types of phone users. Starting from the daily
and hourly tables I built in Checkpoint 4, my pipeline is:

**good days → one row per student → KDE → log and standardise → k-means**

### 1. Keep only good days

- **What:** a day counts only if the phone was recording for at least 18 of the 24 hours, and the app
  logger saved at least half of its snapshots that day.
- **Why:** a day with zero phone use only means something if the phone was actually on. Otherwise a
  phone that was switched off looks like a student who didn't use it.
- **Decision:** 18 hours is most of the day, but it doesn't throw away a day just because the battery
  died for an hour. A stricter rule would leave some students with very few days.
- **Result:** 2,460 of 3,234 days are kept (49 students × 66 days of term). Every student still has at
  least 17 good days, so nobody is dropped.

### 2. One row per student

- **What:** I describe each student with 7 numbers about their phone use:
  1. app switches per day
  2. share of nights with phone use (00–06)
  3. share of their use at night
  4. share of their use in the morning
  5. share of their use in the evening
  6. share of the time a social app was on screen
  7. hours per day the phone sat locked for an hour or more (mostly sleep)
- **Why:** I am grouping students, so each student needs one row. These 7 numbers cover how often,
  how late, when in the day, how social, and how long the phone is put down.
- **Decisions:**
  - I use the median day, not the average, so one unusual day doesn't change a student's profile.
  - I left out movement, conversation and audio. They describe the student's surroundings, not
    their phone use. I keep them aside to describe the groups afterwards.
  - I left out SMS and calls, because nothing was logged for about half the students.

### 3. KDE: look at the shape of the data first

- **What:** smooth curves of daily app switches (all 2,460 days) and of each student's share of nights
  with phone use (49 students).
- **Why:** to see the shape before choosing a method. Is it lopsided? Are there many zeros? Is there
  more than one bump?
- **Decision:** the bandwidth comes from Silverman's rule, checked against Scott's rule. Both
  are standard formulas based on how spread out the data is and how many points there are. Scott's
  uses the standard deviation. Silverman's uses the interquartile range instead when it is smaller, so
  a long tail doesn't make the curve too smooth. That suits my lopsided data. Both gave almost the same
  curve (daily switches 0.21 vs 0.25, late-night share 0.11 vs 0.13), so the result doesn't depend on
  that choice.
- **Result:**
  - On 22% of good days there were no app switches at all. On the other days, a typical day has
    about 12 switches, with a long tail up to 93. The data is very lopsided.
  - Most students use the phone on only about 1 in 6 nights, but a smaller group uses it on most
    nights.
  - The late-night curve has one clear peak and a long tail, not two peaks. So KDE shows students
    are very different, but it can't say whether there are separate types.

### 4. Log and standardise

k-means groups students by how close they are across all 7 numbers. Without this,
  switches per day (0 to 27) would outvote night share (0 to 0.28) just because its numbers are bigger,
  and one very heavy user would pull the groups toward them.
- **Concept:**
  - **Log** squeezes big numbers closer together: 0 stays 0, 3 becomes 1.4, 27 becomes 3.3. The
    heaviest user is still the highest, just not far away on their own.
  - **Standardising** turns every value into "how far from the average student",. After this, every feature has an equal say.
- **Decision:** I used log(1 + x) because many students have 0, and log(0) doesn't exist.

### 5. k-means: look for groups

- **Why k-means:** KDE looks at one feature at a time, but a "type" of student is a mix of several
  features. k-means looks at all 7 together. It also gives each group a centre, which is a typical
  student I can describe.

- **Decision:** the random start can change the result, so I ran it 50 times from different starts
  and kept the best run (the one where students are closest to their centres).

**Choosing k (how many groups)**

k-means doesn't decide how many groups there are; I have to tell it. So I tried k = 2 to 6 and used
two scores. More than 6 groups would leave about 8 students per group, too few to describe.

*Score 1: inertia and the elbow*

- **Concept:** inertia adds up, for every student, the squared distance to the centre of their own
  group. Lower means tighter groups.
- **My result:**

  | k | 2 | 3 | 4 | 5 | 6 |
  |---|---|---|---|---|---|
  | inertia | 245 | 189 | 155 | 134 | 112 |

  It falls steadily with no clear bend, so the elbow can't choose k for my data.

*Score 2: silhouette*

- **Concept:** for each student, compare
  - **a** = their average distance to the other students in their own group
  - **b** = their average distance to the students in the nearest other group

  silhouette = (b − a) ÷ the larger of a and b

  | Score | Meaning |
  |---|---|
  | close to +1 | much closer to their own group: clearly in the right group |
  | around 0 | about equally close to two groups: on the border |
  | below 0 | closer to another group: probably in the wrong group |

  The average over all 49 students gives one score per k. Unlike inertia, it doesn't automatically get
  better with more groups, so I can pick the highest. It also checks that groups are separate from
  each other, not just tight.
- **My result:**

  | k | 2 | 3 | 4 | 5 | 6 |
  |---|---|---|---|---|---|
  | silhouette | 0.255 | 0.267 | 0.254 | 0.244 | 0.255 |

- **Decision: k = 3**, the highest silhouette. But all the values are close, and 0.27 is low to
  moderate (above about 0.5 would mean clearly separate groups). So the 3 groups exist, but they
  overlap.

**Result: 3 groups**

  | Group | Students | Switches/day | Nights with use | Long locks | Stands out for |
  |---|---|---|---|---|---|
  | 1. Light, irregular | 11 | ~1 | 16% | ~6 h | short locks, little morning use |
  | 2. Light, regular sleepers | 21 | ~2 | 21% | ~13 h | long overnight locks, most morning use |
  | 3. Heavy late-night | 17 | ~12 | 71% | ~11 h | most use, most nights, most social apps |

  Groups 1 and 2 use the phone about equally little. What separates them is their daily rhythm:
  group 2 puts the phone down for long stretches and uses it in the morning, like regular sleepers.
  Group 1 has short locks and does more of its little use in the evening.

## Efficiency and scale

The heavy work was in Checkpoint 4, where over 100 million raw rows became small tables in about 20
seconds. This analysis only works on 49 students and 2,460 days, so it runs in about 0.1 seconds
after the tables are loaded. 

## What I can try next and why

- **Compare with other clustering methods from class** (GMM, hierarchical clustering, k-medoids). If
  they find the same groups, the groups are real.
- **Compare the groups with stress, depression, loneliness and GPA.** This is the wellbeing part of my
  project question.
- **Add PCA before k-means.** Some features overlap: students who switch apps a lot also use the phone
  on more nights (correlation 0.87). So k-means counts that idea more than once. PCA would merge
  overlapping features into one.
- **Add other features and run association rules**, to see which situations (place, time,
  movement, conversation) go together with phone use.
