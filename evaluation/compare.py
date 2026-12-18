"""Compare all models on the same test set: one row per model.

Usage (from the repo root):
    python evaluation/compare.py dataset/splits/test.csv predictions

Reads every .csv file in the predictions folder (one file = one model run) and writes:
    results/comparison.csv  one row per model: accuracy overall and per ending, pattern
                            accuracy, edit distance, macro and token accuracy
    results/errors.csv      every wrong prediction of every model, to read the errors
The gold file needs the columns phon_lexeme, phon_form, lexeme, ending, frequency.
"""
import argparse
import os

import pandas as pd

from evaluate import read, score

parser = argparse.ArgumentParser()
parser.add_argument("gold")
parser.add_argument("predictions_folder")
args = parser.parse_args()

gold = read(args.gold)
rows, errors = [], []
for file in sorted(os.listdir(args.predictions_folder)):
    if not file.endswith(".csv"):
        continue
    model = file.removesuffix(".csv")
    df = score(gold, read(os.path.join(args.predictions_folder, file)))

    per_ending = df.groupby("ending")["correct"].mean()
    frequency = pd.to_numeric(df["frequency"]).fillna(0)
    row = {"model": model,
           "accuracy": df["correct"].mean(),
           "macro_accuracy": per_ending.mean(),  # every ending counts the same
           "token_accuracy": (df["correct"] * frequency).sum() / frequency.sum(),
           "pattern_accuracy": df["pattern_correct"].mean(),
           "mean_edit_distance": df["edit_distance"].mean()}
    for ending, value in per_ending.items():
        row["accuracy_" + ending] = value
    rows.append(row)

    wrong = df[~df["correct"]][["lexeme", "ending", "phon_lexeme", "phon_form", "prediction",
                                "gold_pattern", "pred_pattern"]]
    errors.append(wrong.assign(model=model))

os.makedirs("results", exist_ok=True)
table = pd.DataFrame(rows).round(3)
table.to_csv("results/comparison.csv", index=False)
pd.concat(errors).to_csv("results/errors.csv", index=False)
print(table.to_string(index=False))
print("\nWritten: results/comparison.csv, results/errors.csv")
