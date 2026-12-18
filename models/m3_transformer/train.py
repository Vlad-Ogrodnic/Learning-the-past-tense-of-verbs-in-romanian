"""M3: a small Transformer trained from scratch to turn an infinitive into its participle,
one sound at a time (k ɨ n t á -> k ɨ n t á t).

Run from the repo root:
    python models/m3_transformer/train.py --schedule normal
    python models/m3_transformer/train.py --schedule gradual

--schedule normal:  every epoch uses all training verbs.
--schedule gradual: the vocabulary grows like a child's: the 400 most frequent verbs first,
                    then more and more verbs (by frequency), all of them by half of the epochs.

Writes:
    predictions/m3_transformer_<schedule>_seed<seed>.csv     test predictions, for evaluation/
    results/m3_transformer_<schedule>_seed<seed>_epochs.csv  one row per epoch (learning curves)
"""
import argparse
import os

import pandas as pd
import torch
import torch.nn as nn

parser = argparse.ArgumentParser()
parser.add_argument("--schedule", choices=["normal", "gradual"], default="normal")
parser.add_argument("--epochs", type=int, default=30)
parser.add_argument("--seed", type=int, default=1)
args = parser.parse_args()
torch.manual_seed(args.seed)

train = pd.read_csv("dataset/splits/train.csv", dtype=str)
test = pd.read_csv("dataset/splits/test.csv", dtype=str)
train["frequency"] = train["frequency"].astype(int)
train = train.sort_values("frequency", ascending=False).reset_index(drop=True)

# --- Turning words into numbers ---
# A word is a list of sounds (the data has one space between sounds).
# Every sound gets a number; 0, 1 and 2 are special: padding, start of word, end of word.
PAD, START, END = 0, 1, 2
all_words = pd.concat([train["phon_lexeme"], train["phon_form"], test["phon_lexeme"]])
sounds = sorted({s for word in all_words for s in word.split(" ")})
number = {s: i + 3 for i, s in enumerate(sounds)}
sound = {i: s for s, i in number.items()}


def to_tensor(words, start=False):
    # A list of words -> a table of numbers, one row per word, padded with PAD at the end.
    rows = [([START] if start else []) + [number[s] for s in w.split(" ")] + [END] for w in words]
    longest = max(len(r) for r in rows)
    return torch.tensor([r + [PAD] * (longest - len(r)) for r in rows])


# --- The model ---
class Model(nn.Module):
    def __init__(self, n_symbols, size=128):
        super().__init__()
        self.embed = nn.Embedding(n_symbols, size)  # sound number -> vector
        self.position = nn.Embedding(50, size)      # position in the word -> vector
        self.transformer = nn.Transformer(size, nhead=4, num_encoder_layers=2,
                                          num_decoder_layers=2, dim_feedforward=256,
                                          dropout=0.1, batch_first=True)
        self.out = nn.Linear(size, n_symbols)       # vector -> a score for every sound

    def vectors(self, x):
        return self.embed(x) + self.position(torch.arange(x.shape[1]))

    def forward(self, infinitives, participles_so_far):
        # The decoder may only look at the sounds before the one it predicts (no peeking).
        n = participles_so_far.shape[1]
        no_peeking = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
        h = self.transformer(self.vectors(infinitives), self.vectors(participles_so_far),
                             tgt_mask=no_peeking,
                             src_key_padding_mask=infinitives == PAD,
                             memory_key_padding_mask=infinitives == PAD)
        return self.out(h)


def predict(model, words):
    # Write the participle one sound at a time, always taking the highest-scoring sound.
    model.eval()
    infinitives = to_tensor(words)
    out = torch.full((len(words), 1), START)
    with torch.no_grad():
        for _ in range(25):
            scores = model(infinitives, out)[:, -1]  # scores for the next sound
            out = torch.cat([out, scores.argmax(dim=1, keepdim=True)], dim=1)
    model.train()
    results = []
    for row in out[:, 1:].tolist():
        if END in row:
            row = row[:row.index(END)]
        results.append(" ".join(sound[i] for i in row if i in sound))
    return results


def accuracy(model, verbs):
    correct = pd.Series(predict(model, verbs["phon_lexeme"])) == verbs["phon_form"].values
    return round(float(correct.mean()), 3)


# --- Training ---
model = Model(len(number) + 3)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss(ignore_index=PAD)  # padding is not scored

# For the learning curve: the irregular verbs among the 400 most frequent ones, i.e. those
# whose participle is not just infinitive + t (fi -> fost, face -> făcut; not cânta -> cântat).
first = train.head(400)
irregular = first[first["phon_form"] != first["phon_lexeme"] + " t"]

log = []
for epoch in range(1, args.epochs + 1):
    if args.schedule == "gradual":
        n = 400 + (len(train) - 400) * (epoch - 1) // (args.epochs // 2)
        seen = train.head(n)
    else:
        seen = train
    seen = seen.sample(frac=1, random_state=epoch)  # shuffle the order

    for i in range(0, len(seen), 64):  # 64 verbs at a time
        part = seen.iloc[i:i + 64]
        infinitives = to_tensor(part["phon_lexeme"])
        participles = to_tensor(part["phon_form"], start=True)  # START k ɨ n t á t END
        # Given START k ɨ n t á t, predict k ɨ n t á t END (each next sound).
        scores = model(infinitives, participles[:, :-1])
        loss = loss_fn(scores.reshape(-1, scores.shape[-1]), participles[:, 1:].reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    row = {"epoch": epoch, "verbs_seen": len(seen), "loss": round(loss.item(), 4),
           "irregular_accuracy": accuracy(model, irregular), "test_accuracy": accuracy(model, test)}
    log.append(row)
    print(row)

# --- Saving ---
name = f"m3_transformer_{args.schedule}_seed{args.seed}"
os.makedirs("predictions", exist_ok=True)
os.makedirs("results", exist_ok=True)
pd.DataFrame({"phon_lexeme": test["phon_lexeme"], "prediction": predict(model, test["phon_lexeme"])}
             ).to_csv(f"predictions/{name}.csv", index=False)
pd.DataFrame(log).to_csv(f"results/{name}_epochs.csv", index=False)
print(f"Saved predictions/{name}.csv and results/{name}_epochs.csv")
