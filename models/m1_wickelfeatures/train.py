"""
M1: a one-layer pattern associator using a simplified Wickelfeature representation
to turn an infinitive into a participle.

Run from the repo root:
    python models/m1_wickelfeatures/train.py --schedule normal
    python models/m1_wickelfeatures/train.py --schedule staged

--schedule normal: all selected training verbs are used for every pass.
--schedule staged: first train for 10 passes on the 10 most frequent selected
                   verbs, then 190 passes on all selected verbs.
--train-verbs N:   use the N most frequent training verbs (default 420, as in R&M;
                   0 = all 6,179).

The 10/420 split is an R&M-inspired simplification; regular/irregular labels
are not used to select these sets in this implementation.

Writes:
    predictions/m1_wickelfeatures_<schedule>_<N or all>_seed<seed>.csv
    results/m1_wickelfeatures_<schedule>_<N or all>_seed<seed>_epochs.csv
"""

import csv
import os
import sys
import argparse
from pathlib import Path

import torch
from torch import nn

import wickelfeatures as wf


parser = argparse.ArgumentParser()
parser.add_argument(
    "--schedule",
    choices=["normal", "staged"],
    default="normal",
)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--epochs", type=int, default=200)
parser.add_argument("--train-verbs", type=int, default=420,
                    help="how many of the most frequent training verbs to use (0 = all)")
parser.add_argument("--log-every", type=int, default=1,
                    help="write the epoch log every N epochs (logging is the slow part)")
args = parser.parse_args()
size = str(args.train_verbs) if args.train_verbs else "all"
name = f"m1_wickelfeatures_{args.schedule}_{size}_seed{args.seed}"


# Datele folosite pentru compararea tuturor modelelor.
def read_csv(path):
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


train_rows = read_csv("dataset/splits/train.csv")
test_rows = read_csv("dataset/splits/test.csv")

train_rows.sort(key=lambda row: int(row["frequency"]), reverse=True)

train_pairs = []
for row in train_rows:
    inf = row["phon_lexeme"].strip().split()
    past = row["phon_form"].strip().split()
    train_pairs.append((inf, past))

test_pairs = []
for row in test_rows:
    inf = row["phon_lexeme"].strip().split()
    past = row["phon_form"].strip().split()
    test_pairs.append((inf, past))

stage1 = train_pairs[:10]
stage2 = train_pairs[:args.train_verbs] if args.train_verbs else train_pairs


# Wickelfeatures vocabulary is built only from training data.
input_vocab = wf.build_vocab([inf for inf, past in train_pairs])
output_vocab = wf.build_vocab(
    [past for inf, past in train_pairs]
    + [
        candidate
        for inf, past in train_pairs
        for candidate in wf.candidates(inf)
    ]
)


def make_tensors(pairs):
    x = wf.encode([inf for inf, past in pairs], input_vocab)
    y = wf.encode([past for inf, past in pairs], output_vocab)
    return torch.tensor(x), torch.tensor(y)


x_stage1, y_stage1 = make_tensors(stage1)
x_stage2, y_stage2 = make_tensors(stage2)


criterion = nn.BCEWithLogitsLoss()


def new_model(seed):
    torch.manual_seed(seed)
    model = nn.Linear(len(input_vocab), len(output_vocab))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    return model, optimizer


def train_model(model, optimizer, x, y, steps):
    final_loss = None
    for _ in range(steps):
        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, y)
        loss.backward()
        optimizer.step()
        final_loss = loss
    return final_loss


def predict(model, pairs):
    x = torch.tensor(wf.encode([inf for inf, past in pairs], input_vocab))

    with torch.no_grad():
        probabilities = torch.sigmoid(model(x)).numpy()

    predictions = []
    for probability, (inf, past) in zip(probabilities, pairs):
        prediction = wf.decode(
            probability,
            wf.candidates(inf),
            output_vocab,
        )
        predictions.append(prediction)

    return predictions


def accuracy(pairs, predictions):
    correct = 0
    for i in range(len(pairs)):
        if predictions[i] == pairs[i][1]:
            correct += 1
    return correct / len(pairs)


def make_log_row(epoch, phase, verbs_seen, loss, model):
    stage1_predictions = predict(model, stage1)
    stage2_predictions = predict(model, stage2)
    test_predictions = predict(model, test_pairs)
    return {
        "epoch": epoch,
        "phase": phase,
        "verbs_seen": verbs_seen,
        "loss": round(float(loss.item()), 4),
        "stage1_accuracy": round(accuracy(stage1, stage1_predictions), 3),
        "stage2_accuracy": round(accuracy(stage2, stage2_predictions), 3),
        "test_accuracy": round(accuracy(test_pairs, test_predictions), 3),
    }


def write_epoch_log(log):
    os.makedirs("results", exist_ok=True)
    fields = [
        "epoch",
        "phase",
        "verbs_seen",
        "loss",
        "stage1_accuracy",
        "stage2_accuracy",
        "test_accuracy",
    ]
    with open("results/" + name + "_epochs.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(log)


def run_staged():
    model, optimizer = new_model(args.seed)
    log = []
    stage1_steps = min(10, args.epochs)
    stage2_steps = max(0, args.epochs - stage1_steps)

    for epoch in range(1, stage1_steps + 1):
        loss = train_model(model, optimizer, x_stage1, y_stage1, 1)
        log.append(make_log_row(epoch, "stage1", len(stage1), loss, model))

    for step in range(1, stage2_steps + 1):
        loss = train_model(model, optimizer, x_stage2, y_stage2, 1)
        epoch = stage1_steps + step
        if epoch % args.log_every == 0 or epoch == args.epochs:
            log.append(make_log_row(epoch, "stage2", len(stage2), loss, model))

    write_epoch_log(log)
    return predict(model, test_pairs)


def run_without_stages():
    model, optimizer = new_model(args.seed)
    log = []
    for epoch in range(1, args.epochs + 1):
        loss = train_model(model, optimizer, x_stage2, y_stage2, 1)
        if epoch % args.log_every == 0 or epoch == args.epochs:
            log.append(make_log_row(epoch, "normal", len(stage2), loss, model))
    write_epoch_log(log)
    return predict(model, test_pairs)


os.makedirs("predictions", exist_ok=True)
def write_predictions(filename, predictions):
    with open("predictions/" + filename, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["phon_lexeme", "prediction"])
        writer.writeheader()
        for i in range(len(test_rows)):
            writer.writerow({
                "phon_lexeme": test_rows[i]["phon_lexeme"],
                "prediction": " ".join(predictions[i]),
            })


if args.schedule == "staged":
    predictions = run_staged()
else:
    predictions = run_without_stages()

write_predictions(name + ".csv", predictions)
