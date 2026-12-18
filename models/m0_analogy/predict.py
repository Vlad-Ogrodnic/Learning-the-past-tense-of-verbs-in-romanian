"""M0: learning by analogy with the most similar training verb (no neural network).

Run from the repo root:  python models/m0_analogy/predict.py
Writes predictions/m0_analogy.csv.

For a new verb, e.g. dezbate (d e z b á t e):
  1. find the training verb with the longest ending in common with it: bate (b á t e);
  2. see what bate -> bătut changed: the end "á t e" became "ə t ú t";
  3. make the same change: d e z b á t e -> d e z b ə t ú t.
If several verbs share an equally long ending, the most frequent one wins.
"""
import pandas as pd


def common_ending(a, b):
    # How many sounds at the end the two words have in common.
    n = 0
    while n < min(len(a), len(b)) and a[-1 - n] == b[-1 - n]:
        n += 1
    return n


def change(infinitive, participle):
    # What the participle changed at the end: bate -> bătut gives ("á t e", "ə t ú t").
    same = 0
    while same < min(len(infinitive), len(participle)) and infinitive[same] == participle[same]:
        same += 1
    return infinitive[same:], participle[same:]


train = pd.read_csv("dataset/splits/train.csv", dtype=str)
train["frequency"] = train["frequency"].astype(int)
train = train.sort_values("frequency", ascending=False)  # so ties go to the most frequent verb

examples = []  # (infinitive, removed ending, added ending) for every training verb
for infinitive, participle in zip(train["phon_lexeme"], train["phon_form"]):
    infinitive, participle = infinitive.split(" "), participle.split(" ")
    examples.append((infinitive, *change(infinitive, participle)))


def predict(word):
    word = word.split(" ")
    best_length, best_change = -1, None
    for infinitive, removed, added in examples:
        n = common_ending(word, infinitive)
        # The ending that gets changed must be part of what the two words share.
        if n > best_length and n >= len(removed):
            best_length, best_change = n, (removed, added)
    removed, added = best_change
    return " ".join(word[:len(word) - len(removed)] + added)


test = pd.read_csv("dataset/splits/test.csv", dtype=str)
test["prediction"] = test["phon_lexeme"].map(predict)
test[["phon_lexeme", "prediction"]].to_csv("predictions/m0_analogy.csv", index=False)
print("Saved predictions/m0_analogy.csv")
