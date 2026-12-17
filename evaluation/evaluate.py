"""Evaluate predicted participles against the gold ones.

Usage:
    python evaluation/evaluate.py GOLD PREDICTIONS [--by COLUMN ...] [--weight COLUMN] [--out FILE]

GOLD:        CSV/TSV made by the dataset scripts: `phon_lexeme` (infinitive), `phon_form`
             (participle), plus any other columns (e.g. `ending`).
PREDICTIONS: CSV/TSV with columns `phon_lexeme`, `prediction`.
--input-col, --gold-col: other column names, e.g. for a spelling-based file.
--by:        gold columns to break the results down by (e.g. --by ending); each breakdown
             also prints the macro accuracy (every group counts the same).
--weight:    gold column with corpus frequencies (e.g. --weight frequency); adds
             token_accuracy (every verb counts as often as it appears in texts).
--out:       write one row per verb (gold, prediction, scores) to this CSV file.

Works on spelling or on phonetic transcriptions: spaces are removed before comparing.
"""
import argparse
import unicodedata

import pandas as pd


def normalize(word):
    # Same Unicode form everywhere, and no spaces ("k ɨ n t á t" -> "kɨntát").
    return unicodedata.normalize("NFC", str(word)).replace(" ", "")


def edit_distance(a, b):
    # Levenshtein distance: the minimum number of letters to insert, delete or replace
    # to turn a into b. prev[j] = distance between the part of a seen so far and b[:j].
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1,                # delete ca
                           cur[j - 1] + 1,             # insert cb
                           prev[j - 1] + (ca != cb)))  # replace (free if equal)
        prev = cur
    return prev[-1]


def pattern(participle):
    # The participle ending: s, ut, at, it, ât or t. Stress marks are ignored.
    w = unicodedata.normalize("NFD", participle).replace("\u0301", "")  # U+0301 = stress accent
    w = unicodedata.normalize("NFC", w)
    if w.endswith("s"):
        return "s"
    if w.endswith("t") and len(w) > 1:
        before = {"u": "ut", "a": "at", "i": "it", "â": "ât", "î": "ât", "ɨ": "ât"}
        return before.get(w[-2], "t")
    return "other"


def read(path):
    # sep=None lets pandas detect commas or tabs by itself.
    return pd.read_csv(path, sep=None, engine="python", dtype=str)


def score(gold, pred, input_col="phon_lexeme", gold_col="phon_form"):
    # One row per gold verb, with its prediction and its scores (also used by compare.py).
    # Match each gold verb with its prediction by the infinitive, normalized the same way
    # in both files (so "k ɨ n t á" and "kɨntá" count as the same verb).
    gold = gold.assign(key=gold[input_col].map(normalize))
    pred = pred.assign(key=pred[input_col].map(normalize))
    df = gold.merge(pred[["key", "prediction"]], on="key", how="left")

    missing = df["prediction"].isna().sum()
    if missing:
        print(f"Warning: {missing} verbs have no prediction (counted as wrong).")
    df["prediction"] = df["prediction"].fillna("")

    gold_words = df[gold_col].map(normalize)
    pred_words = df["prediction"].map(normalize)
    df["correct"] = gold_words == pred_words
    df["edit_distance"] = [edit_distance(p, g) for p, g in zip(pred_words, gold_words)]
    df["gold_pattern"] = gold_words.map(pattern)
    df["pred_pattern"] = pred_words.map(pattern)
    df["pattern_correct"] = df["gold_pattern"] == df["pred_pattern"]
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("gold")
    parser.add_argument("predictions")
    parser.add_argument("--input-col", default="phon_lexeme")
    parser.add_argument("--gold-col", default="phon_form")
    parser.add_argument("--by", nargs="*", default=[])
    parser.add_argument("--weight")
    parser.add_argument("--out")
    args = parser.parse_args()

    df = score(read(args.gold), read(args.predictions), args.input_col, args.gold_col)

    metrics = {"verbs": ("correct", "size"),
               "accuracy": ("correct", "mean"),
               "pattern_accuracy": ("pattern_correct", "mean"),
               "mean_edit_distance": ("edit_distance", "mean")}

    if args.weight:
        # Token accuracy: each verb counts as many times as it appears in texts.
        df["weight"] = pd.to_numeric(df[args.weight]).fillna(0)
        df["correct_weight"] = df["correct"] * df["weight"]

    df["all"] = "all"  # one group with every verb, for the overall numbers
    for column in ["all"] + args.by:
        table = df.groupby(column).agg(**metrics)
        if args.weight:
            sums = df.groupby(column)[["correct_weight", "weight"]].sum()
            table["token_accuracy"] = sums["correct_weight"] / sums["weight"]
        print("\nOverall" if column == "all" else f"\nBy {column}")
        print(table.round(3).to_string())
        if column != "all":
            # Macro average: every group counts the same, however many verbs it has.
            print(f"macro accuracy: {table['accuracy'].mean():.3f}")

    if args.out:
        df.to_csv(args.out, index=False)
        print(f"\nPer-verb results written to {args.out}")


if __name__ == "__main__":
    main()
