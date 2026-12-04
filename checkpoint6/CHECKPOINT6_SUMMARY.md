# Checkpoint 6: Results

**Course:** Data Mining Techniques
**Name:** Swaranjali Kulbhushan Lamkane

In Checkpoint 5 I found 3 groups of phone users with k-means. In Checkpoint 6 I added PCA before
k-means and compared k-means with other clustering methods.
I used the same 49 students, 7 features and good days, so the results can be compared.

### 1. PCA before k-means

- **Why:** some of my 7 features said the same thing. Students who switched apps a lot also used the
  phone on more nights (correlation 0.87), and the social-app share went with both (about 0.75).
  k-means groups students by adding up their differences on every feature, so this one idea, "uses the
  phone a lot", was counted about three times and drowned out the others, such as when in the day a
  student used the phone.
- **What PCA does:** it turns the 7 overlapping features into new ones, called components, that don't
  overlap. PC1 is the direction in which students differ the most, PC2 is the next biggest direction at
  a right angle to PC1, and so on up to PC7. Each component is a mix of all 7 features, and the amount of
  each feature in the mix (the loading) says what the component means. A student's score on a component
  is a weighted sum of their standardised features. No feature is removed; only components are kept or
  dropped.
- **Decision (how many components):** I kept 3 of the 7 components, which explained 82% of the
  differences between students. A common rule is to keep enough components to reach 70%. PC1 and PC2
  only just reached it (70.5%), so I kept PC3 (12%) as well. The scree plot also flattens after PC3:
  PC4 to PC7 held only 8%, 5%, 4% and 1%, which is mostly noise.
- **Result:**
  - **PC1 (41%)** was "how much and how late they use the phone". It was made mostly of nights with use
    (+0.56), switches per day (+0.55) and social-app share (+0.50). A high PC1 means a heavy, late,
    social user.
  - **PC2 (30%)** was "morning person vs night owl". Morning use (+0.60) and long locks (+0.46) pushed it
    up, while night use (−0.47) and evening use (−0.44) pushed it down. A high PC2 means a regular
    sleeper who uses the phone in the morning.
  - PCA separated *how much* students use the phone (PC1) from *when* they use it (PC2) without being
    told to.
- **What k-means found on the PCA scores:** the same 3 types of students as in Checkpoint 5. k = 3 was
  still the best choice (silhouette 0.36), and only 3 students (u00, u12, u54) moved, all from the
  regular sleepers to the heavy group.

  | Group | Students | Switches/day | Nights with use | Long locks |
  |---|---|---|---|---|
  | 1. Light, irregular | 11 | ~1 | 16% | ~6 h |
  | 2. Light, regular sleepers | 18 | ~2 | 15% | ~14 h |
  | 3. Heavy late-night | 20 | ~12 | 68% | ~10 h |

  - **Heavy late-night users** switched apps about 12 times a day and used the phone on about two
    thirds of their nights.
  - **Light, regular sleepers** used the phone little, and their phone sat locked for long stretches
    (about 14 hours a day, mostly sleep), with more use in the morning.
  - **Light, irregular users** used the phone just as little, but had short locks (about 6 hours) and
    did more of their use in the evening. The two light groups differed in daily rhythm, not in how much
    they used the phone.

### 2. Other clustering methods

- **Why:** k-means always returns groups, even when there are none. If methods that work in different
  ways find the same groups, the groups are more likely to be real.
- **The methods** (all on the same 3 PCA scores, all with 3 groups):
  - **k-medoids** works like k-means, but each group's centre must be a real student (the medoid), so it
    is pulled less by extreme students.
  - **Hierarchical clustering** starts with every student on their own and keeps merging the two closest
    groups until 3 are left. It builds the groups from the bottom up and has no random start.
  - **GMM (Gaussian mixture model)** assumes the students form a few bell-shaped clouds and gives each
    student a probability of belonging to each cloud. It is fitted with EM, and the clouds can be oval
    and of different sizes.
- **How agreement was measured:**
  - **ARI (adjusted rand index)** looks at every pair of students and checks whether both methods put
    the two in the same group or in different groups, then removes the agreement expected by chance.
    1 means identical groupings and 0 means no better than random. Group numbers don't matter, only who
    is grouped with whom.
  - **Same group as k-means** is the share of students placed in the matching group. It is easier to
    read, but it doesn't remove chance, so it always looks higher than ARI.
- **Result:**

  | Method | Agreement with k-means (ARI) | Same group as k-means |
  |---|---|---|
  | k-medoids | 0.93 | 98% |
  | Hierarchical | 0.85 | 94% |
  | GMM | 0.59 | 84% |

  - **k-medoids** almost exactly matched k-means: only 1 student was placed differently (a regular
    sleeper it put in the heavy group). Using real students as centres didn't change the groups.
  - **Hierarchical clustering** strongly agreed: 3 students were placed differently, all of them moving
    between the two light groups.
  - **GMM** agreed moderately. It kept all 20 heavy students together, but added 4 more students to that
    group and made a smaller light-irregular group (6 students), moving most of the others into the
    regular-sleeper group.
- **Decision (hierarchical linkage):** hierarchical clustering keeps merging the two closest groups, and
  the linkage decides what "closest" means. I used Ward linkage, which merges the two groups whose merge
  adds the least spread inside the groups. That is the same thing k-means keeps small, so the comparison
  was fair. The other linkages measure distance between individual students instead: single linkage
  uses the two closest students, complete linkage the two farthest, and average linkage the average over
  all pairs. I tried all of them:

  | Linkage | Group sizes |
  |---|---|
  | Ward | 20 / 17 / 12 |
  | Single | 47 / 1 / 1 |
  | Complete | 34 / 13 / 2 |
  | Average | 32 / 16 / 1 |

  Single linkage put 47 students in one group and left the two most extreme students (u31 and u39) on
  their own. Complete and average linkage also set the most extreme light users (u25, u39) apart. Groups
  of 1 or 2 students don't describe types of phone users, so these linkages weren't useful. Only Ward
  gave three groups of a useful size.

- **Conclusion:** all three methods kept the whole heavy late-night group (all 20 students) together, so
  that group is solid. k-medoids and hierarchical clustering also mostly agreed on the split of the light
  users into regular sleepers and irregular users. GMM drew that line differently, so the split between
  the two light groups is less certain than the split between light and heavy users. Overall, 38 of 49
  students were placed in the same group by all four methods.

### Next steps

1. **Compare the groups with wellbeing and GPA.** Check whether the heavy late-night group differs from
   the others in stress, depression, loneliness and GPA, using the surveys taken at the start and end of
   term. This is the wellbeing part of my project question. Because the groups are small (11 to 20
   students) and not every student answered every survey, I will use rank-based tests and report the
   result carefully.
2. **Final report preparation.** Put all the steps together into the final report, with the main charts,
   the decisions and why I made them, and the conclusions.
