"""Split the verbs into a fixed train set and a fixed test set, shared by all models.

Run it inside dataset/ after the clean scripts:  python make_split.py
15% of the verbs of each ending (a, e, ea, i, î) go to the test set, chosen at random
with a fixed seed, so every ending is represented and everyone gets the same split.
"""
import os
import pandas as pd

verbs = pd.read_csv("phon_lexeme-phon_form.csv", dtype=str)

test = verbs.groupby("ending").sample(frac=0.15, random_state=42)
train = verbs.drop(test.index)

os.makedirs("splits", exist_ok=True)
train.to_csv("splits/train.csv", index=False)
test.to_csv("splits/test.csv", index=False)
print("train:", len(train), " test:", len(test))
print(test["ending"].value_counts().to_string())
