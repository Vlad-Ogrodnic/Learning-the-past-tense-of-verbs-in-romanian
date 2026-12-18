"""
M2: a 2-layer BiLSTM encoder, a 2-layer LSTM decoder and Bahdanau attention.

Run from the repo root:
    python models/m2_seq2seq/seq2seq.py --schedule normal
    python models/m2_seq2seq/seq2seq.py --schedule gradual

--schedule normal:  every epoch uses all training verbs.
--schedule gradual: the vocabulary grows like a child's: the 400 most frequent verbs first,
                    then more and more verbs (by frequency), reaching all verbs by halfway.

Writes:
    predictions/m2_bilstm_attn_<schedule>_seed<seed>.csv
    results/m2_bilstm_attn_<schedule>_seed<seed>_epochs.csv  one row per epoch
"""

import argparse
import copy
import csv
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

parser = argparse.ArgumentParser()
parser.add_argument("--schedule", choices=["normal", "gradual"], default="normal")
parser.add_argument("--epochs", type=int, default=20)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
if args.epochs < 1:
    parser.error("--epochs must be at least 1")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(os.path.dirname(PROJECT_DIR))
TRAIN_PATH = os.path.join(REPO_DIR, "dataset", "splits", "train.csv")
TEST_PATH = os.path.join(REPO_DIR, "dataset", "splits", "test.csv")

SEED = args.seed
embedding_size = 300
hidden_size = 100
num_layers = 2
encoder_dropout = 0.3
batch_size = 20
learning_rate = 1.0 
n_epochs = args.epochs
eval_every = 5
NAME = "m2_bilstm_attn_%s_seed%d" % (args.schedule, SEED)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

SOS_token = 0
EOS_token = 1

class Lang:
    def __init__(self, name):
        self.name = name
        self.word2index = {}
        self.index2word = {0: "SOS", 1: "EOS"}
        self.n_words = 2  # SOS and EOS

    def addSentence(self, sentence):
        for word in sentence.split():
            if word not in self.word2index:
                self.word2index[word] = self.n_words
                self.index2word[self.n_words] = word
                self.n_words += 1

def readPairs(path, sort_by_frequency=False):
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required_columns = {"phon_lexeme", "phon_form"}
        if sort_by_frequency:
            required_columns.add("frequency")
        missing_columns = required_columns.difference(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(
                "Dataset %s is missing required columns: %s"
                % (path, ", ".join(sorted(missing_columns)))
            )
        for row in reader:
            src, tgt = row.get("phon_lexeme"), row.get("phon_form")
            if src and src.strip() and tgt and tgt.strip():
                rows.append(row)
    if sort_by_frequency:
        rows.sort(key=lambda row: int(row["frequency"]), reverse=True)
    return [(row["phon_lexeme"], row["phon_form"]) for row in rows]


def prepareData():
    pairs = readPairs(TRAIN_PATH)
    frequency_order = readPairs(TRAIN_PATH, sort_by_frequency=True)
    test_pairs = readPairs(TEST_PATH)
    if not pairs or not test_pairs:
        raise ValueError("Training and test splits must both contain usable pairs")

    # 90% train / 10% dev 
    random.Random(SEED).shuffle(pairs)
    cut = int(0.9 * len(pairs))
    train_pairs, dev_pairs = pairs[:cut], pairs[cut:]
    frequency_rank = {pair: rank for rank, pair in enumerate(frequency_order)}
    train_pairs.sort(key=lambda pair: frequency_rank[pair])

    input_lang, output_lang = Lang("source"), Lang("target")

    for src, _ in train_pairs + dev_pairs + test_pairs:
        input_lang.addSentence(src)
        output_lang.addSentence(src)  

    for _, tgt in train_pairs:
        output_lang.addSentence(tgt)

    print("symbols: source %d, target %d" % (input_lang.n_words, output_lang.n_words))
    print("train/dev/test:", len(train_pairs), len(dev_pairs), len(test_pairs))
    
    return input_lang, output_lang, train_pairs, dev_pairs, test_pairs


input_lang, output_lang, train_pairs, dev_pairs, test_pairs = prepareData()

# Room for the EOS symbol 
MAX_LENGTH = max(
    max(len(src.split()) + 2 for src, _ in train_pairs + dev_pairs + test_pairs),
    max(len(tgt.split()) + 1 for _, tgt in train_pairs),
)
print("MAX_LENGTH", MAX_LENGTH)

def indexesFromSentence(lang, sentence):
    return [lang.word2index[word] for word in sentence.split()]

def get_dataloader(pairs, shuffle=True, allow_unknown_targets=False):
    n = len(pairs)
    input_ids = np.zeros((n, MAX_LENGTH), dtype=np.int32)
    target_ids = np.zeros((n, MAX_LENGTH), dtype=np.int32)

    for idx, (inp, tgt) in enumerate(pairs):
        inp_ids = indexesFromSentence(input_lang, inp) + [EOS_token]

        if allow_unknown_targets:  
            tgt_ids = [output_lang.word2index.get(t, -1) for t in tgt.split()]
        else:
            tgt_ids = indexesFromSentence(output_lang, tgt)

        tgt_ids.append(EOS_token)
        input_ids[idx, :len(inp_ids)] = inp_ids
        target_ids[idx, :len(tgt_ids)] = tgt_ids
        
    data = TensorDataset(torch.LongTensor(input_ids).to(device), torch.LongTensor(target_ids).to(device))
    return DataLoader(data, batch_size=batch_size, shuffle=shuffle)

class EncoderRNN(nn.Module):
    def __init__(self, input_size, embedding_size, hidden_size, num_layers, dropout_p):
        super().__init__()
        self.embedding = nn.Embedding(input_size, embedding_size, padding_idx=0)

        self.lstm = nn.LSTM(embedding_size, hidden_size, num_layers=num_layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout_p if num_layers > 1 else 0.0)

        self.hidden_bridge = nn.Linear(2 * hidden_size, hidden_size)
        self.cell_bridge = nn.Linear(2 * hidden_size, hidden_size)

    def forward(self, input):
        lengths = input.ne(0).sum(dim=1)

        packed = nn.utils.rnn.pack_padded_sequence(self.embedding(input), lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_output, (hidden, cell) = self.lstm(packed)
        output, _ = nn.utils.rnn.pad_packed_sequence(packed_output, batch_first=True, total_length=input.size(1))
        
        # merge forward/backward final states into the decoder's initial state
        hidden = torch.tanh(self.hidden_bridge(torch.cat((hidden[0::2], hidden[1::2]), dim=2)))
        cell = torch.tanh(self.cell_bridge(torch.cat((cell[0::2], cell[1::2]), dim=2)))
        
        return output, (hidden, cell), input.ne(0)


class BahdanauAttention(nn.Module):
    def __init__(self, hidden_size, encoder_size):
        super().__init__()
        self.fc_hidden = nn.Linear(hidden_size, hidden_size)
        self.fc_encoder = nn.Linear(encoder_size, hidden_size)
        self.fc_alignment = nn.Linear(hidden_size, 1)

    def forward(self, query, keys, mask):
        scores = self.fc_alignment(torch.tanh(self.fc_hidden(query) + self.fc_encoder(keys)))
        scores = scores.squeeze(2).unsqueeze(1).masked_fill(~mask.unsqueeze(1), float("-inf"))
        return torch.bmm(F.softmax(scores, dim=-1), keys)  # context vector


class AttnDecoderRNN(nn.Module):
    def __init__(self, hidden_size, output_size, embedding_size, num_layers):
        super().__init__()
        encoder_size = 2 * hidden_size
        self.embedding = nn.Embedding(output_size, embedding_size, padding_idx=0)
        self.attention = BahdanauAttention(hidden_size, encoder_size)
        self.lstm = nn.LSTM(embedding_size + encoder_size, hidden_size,
                            num_layers=num_layers, batch_first=True)
        self.out = nn.Linear(hidden_size, output_size)

    def forward(self, encoder_outputs, encoder_hidden, encoder_mask, target_tensor=None):
        # Teacher-forced decoding for training
        if target_tensor is None:
            raise ValueError("target_tensor is required; use greedy_decode for inference")

        decoder_input = torch.full((encoder_outputs.size(0), 1), SOS_token,
                                   dtype=torch.long, device=encoder_outputs.device)
        hidden, outputs = encoder_hidden, []
        
        for i in range(target_tensor.size(1)):
            output, hidden = self.forward_step(
                decoder_input, hidden, encoder_outputs, encoder_mask)
            outputs.append(output)
            decoder_input = target_tensor[:, i:i + 1]

        return F.log_softmax(torch.cat(outputs, dim=1), dim=-1)

    def forward_step(self, decoder_input, hidden, encoder_outputs, encoder_mask):
        context = self.attention(
            hidden[0][-1].unsqueeze(1), encoder_outputs, encoder_mask)
        
        output, hidden = self.lstm(
            torch.cat((self.embedding(decoder_input), context), dim=2), hidden)
        
        return self.out(output), hidden

    @torch.no_grad()
    def greedy_decode(self, encoder_outputs, encoder_hidden, encoder_mask, max_length):
        batch_size = encoder_outputs.size(0)
        decoder_input = torch.full(
            (batch_size, 1), SOS_token, dtype=torch.long, device=encoder_outputs.device)
        hidden = encoder_hidden
        finished = torch.zeros(
            batch_size, dtype=torch.bool, device=encoder_outputs.device)
        sequences = []

        for _ in range(max_length):
            logits, hidden = self.forward_step(decoder_input, hidden, encoder_outputs, encoder_mask)
            logits[:, :, SOS_token] = float("-inf")
            
            next_tokens = logits.argmax(dim=-1).squeeze(1)
            next_tokens = torch.where(finished, torch.full_like(next_tokens, EOS_token), next_tokens)
            sequences.append(next_tokens)
            
            finished |= next_tokens.eq(EOS_token)
            decoder_input = next_tokens.unsqueeze(1)
            
            if finished.all():
                break

        sequences = torch.stack(sequences, dim=1).tolist()
        return [cutAtEOS(sequence) for sequence in sequences]

def cutAtEOS(ids):
    return ids[:ids.index(EOS_token)] if EOS_token in ids else ids


@torch.no_grad()
def predict(encoder, decoder, input_tensor):
    # Greedy decoding: one list of output symbol ids (without EOS) per word.
    encoder.eval()
    decoder.eval()

    encoder_outputs, encoder_hidden, encoder_mask = encoder(input_tensor)

    return decoder.greedy_decode(
        encoder_outputs, encoder_hidden, encoder_mask, MAX_LENGTH)


def accuracy(encoder, decoder, dataloader):
    # Exact-match accuracy: the whole predicted word must equal the gold word.
    correct = n = 0
    for input_tensor, target_tensor in dataloader:
        for pred, gold in zip(predict(encoder, decoder, input_tensor), target_tensor.tolist()):
            correct += pred == cutAtEOS(gold)
            n += 1
    return correct / n


def train(train_pairs, dev_dataloader, encoder, decoder):
    enc_opt = optim.Adadelta(encoder.parameters(), lr=learning_rate)
    dec_opt = optim.Adadelta(decoder.parameters(), lr=learning_rate)
    criterion = nn.NLLLoss(ignore_index=0)  
    best_acc, best_state, best_epoch, loss_total = -1, None, None, 0
    epoch_log = []

    for epoch in tqdm(range(1, n_epochs + 1)):
        encoder.train()
        decoder.train()
        epoch_loss = 0

        if args.schedule == "gradual":
            warmup_epochs = max(1, n_epochs // 2)
            n_seen = min(
                len(train_pairs),
                400 + (len(train_pairs) - 400) * (epoch - 1) // warmup_epochs,
            )
            epoch_pairs = train_pairs[:n_seen]
        else:
            epoch_pairs = train_pairs
        train_dataloader = get_dataloader(epoch_pairs, shuffle=True)

        for input_tensor, target_tensor in train_dataloader:
            enc_opt.zero_grad()
            dec_opt.zero_grad()
            outputs = decoder(*encoder(input_tensor), target_tensor)
            loss = criterion(outputs.view(-1, outputs.size(-1)), target_tensor.view(-1))
            loss.backward()
            enc_opt.step()
            dec_opt.step()
            epoch_loss += loss.item()

        mean_epoch_loss = epoch_loss / len(train_dataloader)
        loss_total += mean_epoch_loss
        dev_acc = ""

        if epoch % eval_every == 0:
            dev_acc = accuracy(encoder, decoder, dev_dataloader)
            print("Epoch %d: train loss %.4f, dev exact-match accuracy %.4f"
                  % (epoch, loss_total / eval_every, dev_acc))
            loss_total = 0
            if dev_acc > best_acc:  # keep the best model on the dev set
                best_acc = dev_acc
                best_state = (copy.deepcopy(encoder.state_dict()), copy.deepcopy(decoder.state_dict()))
                best_epoch = epoch

        epoch_log.append({
            "epoch": epoch,
            "verbs_seen": len(epoch_pairs),
            "loss": round(mean_epoch_loss, 4),
            "dev_accuracy": round(dev_acc, 4) if dev_acc != "" else "",
            "test_accuracy": "",
        })

    if best_state is not None:
        encoder.load_state_dict(best_state[0])
        decoder.load_state_dict(best_state[1])
        print("restored best dev model (dev acc %.4f)" % best_acc)
    return epoch_log, best_epoch or n_epochs


def saveEpochLog(epoch_log, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fields = ["epoch", "verbs_seen", "loss", "dev_accuracy", "test_accuracy"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(epoch_log)


def savePredictions(encoder, decoder, dataloader, pairs, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    predictions = [p for input_tensor, _ in dataloader for p in predict(encoder, decoder, input_tensor)]
    
    if len(predictions) != len(pairs):
        raise RuntimeError("Wrote predictions for %d of %d test pairs" % (len(predictions), len(pairs)))
    
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["phon_lexeme", "prediction"])

        for (src, _), pred in zip(pairs, predictions):
            writer.writerow([src, " ".join(output_lang.index2word[i] for i in pred)])

dev_dataloader = get_dataloader(dev_pairs, shuffle=False, allow_unknown_targets=True)
test_dataloader = get_dataloader(test_pairs, shuffle=False, allow_unknown_targets=True)

encoder = EncoderRNN(input_lang.n_words, embedding_size, hidden_size, num_layers, encoder_dropout).to(device)
decoder = AttnDecoderRNN(hidden_size, output_lang.n_words, embedding_size, num_layers).to(device)

print(NAME, "| parameters:",
      sum(p.numel() for p in encoder.parameters()) + sum(p.numel() for p in decoder.parameters()),
      "| device:", device)

epoch_log, best_epoch = train(train_pairs, dev_dataloader, encoder, decoder)

test_acc = accuracy(encoder, decoder, test_dataloader)
print("TEST: exact-match accuracy %.4f" % test_acc)
if epoch_log and best_epoch <= len(epoch_log):
    epoch_log[best_epoch - 1]["test_accuracy"] = round(test_acc, 4)
epoch_log_path = os.path.join(REPO_DIR, "results", NAME + "_epochs.csv")
saveEpochLog(epoch_log, epoch_log_path)
print("Saved epoch log:", epoch_log_path)

prediction_path = os.path.join(REPO_DIR, "predictions", NAME + ".csv")
savePredictions(encoder, decoder, test_dataloader, test_pairs, prediction_path)
print("Saved evaluation-ready predictions:", prediction_path)
print("Evaluate with: python evaluation/evaluate.py dataset/splits/test.csv predictions/%s.csv --by ending --weight frequency" % NAME)
print("Compare with: python evaluation/compare.py dataset/splits/test.csv predictions")

torch.save(encoder.state_dict(), os.path.join(PROJECT_DIR, "enc_%s.pth" % NAME))
torch.save(decoder.state_dict(), os.path.join(PROJECT_DIR, "dec_%s.pth" % NAME))
