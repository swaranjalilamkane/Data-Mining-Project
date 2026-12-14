"""
Final report, extra step: association rules (Module 1) between phone-use groups and wellbeing.
(run checkpoint6/methods.py first; it writes checkpoint6/student_groups.csv)

Each student is treated as a "basket" of items:
  - their phone-use group from k-means (e.g. "Heavy late-night")
  - yes/no wellbeing items made from the end-of-term surveys and GPA:
      High stress    PSS at or above the class median
      Depressed      PHQ-9 of 10 or more (the standard cut-off for moderate depression)
      Lonely         loneliness at or above the class median
      Low GPA        GPA below the class median

For every rule {group} -> {wellbeing item} it prints:
  support     share of students who have both items
  confidence  share of the group that has the wellbeing item
  lift        confidence / share of everyone with the item (1 = no link, above 1 = more likely)

Not every student answered every survey, so each rule is counted only over the students who answered
that measure. Rules describe patterns; they don't say whether a pattern could be chance (for that, see
wellbeing.py and its tests).
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, "..", "eda", "processed")

groups = pd.read_csv(os.path.join(HERE, "..", "checkpoint6", "student_groups.csv"), index_col="uid")
users = pd.read_parquet(f"{P}/users.parquet").reindex(groups.index)

# (item name, survey column, rule that turns the score into yes/no)
ITEMS = [
    ("High stress", "pss_post", lambda s: s >= s.median()),
    ("Depressed", "phq9_post", lambda s: s >= 10),
    ("Lonely", "loneliness_post", lambda s: s >= s.median()),
    ("Low GPA", "gpa", lambda s: s < s.median()),
]

print("== cut-offs")
print(f"   High stress: PSS >= {users.pss_post.median():g} (median)")
print("   Depressed:   PHQ-9 >= 10 (standard cut-off)")
print(f"   Lonely:      loneliness >= {users.loneliness_post.median():g} (median)")
print(f"   Low GPA:     GPA < {users.gpa.median():.2f} (median)")

rows = []
for item, col, rule in ITEMS:
    answered = users[col].notna()
    has_item = rule(users[col]) & answered
    n = answered.sum()
    base = has_item.sum() / n
    for group in groups.group_name.unique():
        in_group = (groups.group_name == group) & answered
        both = (in_group & has_item).sum()
        confidence = both / in_group.sum()
        rows.append({"rule": f"{{{group}}} -> {{{item}}}", "students answered": n,
                     "group size": in_group.sum(), "both": both,
                     "support": round(both / n, 2), "confidence": f"{confidence:.0%}",
                     "share of everyone": f"{base:.0%}", "lift": round(confidence / base, 2)})

rules = pd.DataFrame(rows).sort_values("lift", ascending=False)
print("\n== rules {group} -> {wellbeing item}, highest lift first")
print(rules.to_string(index=False))

print("\n== how to read the top rule")
top = rules.iloc[0]
print(f"   {top['rule']}: {top['confidence']} of that group have the item, vs {top['share of everyone']}"
      f" of everyone, so lift {top['lift']}. It rests on {top['both']} of {top['group size']} students.")
