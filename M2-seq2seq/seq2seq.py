from __future__ import unicode_literals, print_function, division
from io import open
import sys
import copy
import random
import os
import csv

import torch
import torch.nn as nn
from torch import optim
import torch.nn.functional as F

import numpy as np
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler

import time
import math

from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
FILTERED_PATH = os.path.abspath(os.path.join(PROJECT_DIR, "..", "dataset", "phon_lexeme-phon_form.csv"))

SEED = 0
embedding_size = 300
hidden_size = 100
num_layers = 2
encoder_dropout = 0.3
batch_size = 20
learning_rate = 1.0
n_epochs = 100
beam_width = 12
NAME = "bilstm_attn_adadelta_seed%d" % SEED

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

SOS_token = 0
EOS_token = 1

class Lang:
    def __init__(self, name):
        self.name = name
        self.word2index = {}
        self.word2count = {}
        self.index2word = {0: "SOS", 1: "EOS"}
        self.n_words = 2  # Count SOS and EOS

    def addSentence(self, sentence):
        for word in sentence.split(' '):
            self.addWord(word)

    def addWord(self, word):
        if word not in self.word2index:
            self.word2index[word] = self.n_words
            self.word2count[word] = 1
            self.index2word[self.n_words] = word
            self.n_words += 1
        else:
            self.word2count[word] += 1

def readLangs():
    print("Reading lines...")

    pairs = []
    with open(FILTERED_PATH, encoding='utf-8', newline='') as dataset:
        reader = csv.DictReader(dataset)
        required_columns = {'phon_lexeme', 'phon_form'}
       
        for row in reader:
            src, tgt = row.get('phon_lexeme'), row.get('phon_form')
            if not src or not tgt:
                continue
            pairs.append([' '.join(src.split()), ' '.join(tgt.split())])

    input_lang = Lang('source')
    output_lang = Lang('target')
    return input_lang, output_lang, pairs

def prepareData():
    input_lang, output_lang, pairs = readLangs()
    if not pairs:
        raise ValueError("No usable source/target pairs found in %s" % FILTERED_PATH)
    print("Read %s pairs" % len(pairs))
    print("Counting symbols...")
    for pair in pairs:
        input_lang.addSentence(pair[0])
        output_lang.addSentence(pair[1])
    print("Counted symbols:")
    print(input_lang.name, input_lang.n_words)
    print(output_lang.name, output_lang.n_words)
    return input_lang, output_lang, pairs

input_lang, output_lang, pairs = prepareData()

# (+1 for EOS) over source and target
MAX_LENGTH = max(max(len(p[0].split(' ')), len(p[1].split(' '))) for p in pairs) + 1
print("MAX_LENGTH", MAX_LENGTH)

def splitPairs(pairs, ratios=(0.8, 0.1, 0.1), seed=0):
    pairs = pairs[:]
    random.Random(seed).shuffle(pairs)
    n = len(pairs)
    a, b = int(ratios[0] * n), int((ratios[0] + ratios[1]) * n)
    return pairs[:a], pairs[a:b], pairs[b:]

train_pairs, dev_pairs, test_pairs = splitPairs(pairs)
print("train/dev/test:", len(train_pairs), len(dev_pairs), len(test_pairs))

class EncoderRNN(nn.Module):
    def __init__(self, input_size, embedding_size, hidden_size, num_layers, dropout_p):
        super(EncoderRNN, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.embedding = nn.Embedding(input_size, embedding_size, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout_p if num_layers > 1 else 0.0,
        )
        self.hidden_bridge = nn.Linear(2 * hidden_size, hidden_size)
        self.cell_bridge = nn.Linear(2 * hidden_size, hidden_size)

    def forward(self, input):
        lengths = input.ne(0).sum(dim=1)
        embedded = self.embedding(input)
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_output, (hidden, cell) = self.lstm(packed)
        output, _ = nn.utils.rnn.pad_packed_sequence(
            packed_output, batch_first=True, total_length=input.size(1)
        )

        hidden = torch.tanh(self.hidden_bridge(torch.cat((hidden[0::2], hidden[1::2]), dim=2)))
        cell = torch.tanh(self.cell_bridge(torch.cat((cell[0::2], cell[1::2]), dim=2)))
        return output, (hidden, cell), input.ne(0)

class BahdanauAttention(nn.Module):
    def __init__(self, hidden_size, encoder_size):
        super(BahdanauAttention, self).__init__()
        self.fc_hidden = nn.Linear(hidden_size, hidden_size)
        self.fc_encoder = nn.Linear(encoder_size, hidden_size)
        self.fc_alignment = nn.Linear(hidden_size, 1)

    def forward(self, query, keys, mask):
        alignment_vector = torch.tanh(self.fc_hidden(query) + self.fc_encoder(keys))
        scores = self.fc_alignment(alignment_vector)
        scores = scores.squeeze(2).unsqueeze(1)
        scores = scores.masked_fill(~mask.unsqueeze(1), float("-inf"))

        weights = F.softmax(scores, dim=-1)
        context = torch.bmm(weights, keys)

        return context, weights

class AttnDecoderRNN(nn.Module):
    def __init__(self, hidden_size, output_size, embedding_size, num_layers):
        super(AttnDecoderRNN, self).__init__()
        encoder_size = 2 * hidden_size
        self.num_layers = num_layers
        self.embedding = nn.Embedding(output_size, embedding_size, padding_idx=0)
        self.attention = BahdanauAttention(hidden_size, encoder_size)
        self.lstm = nn.LSTM(
            embedding_size + encoder_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.out = nn.Linear(hidden_size, output_size)

    def forward(self, encoder_outputs, encoder_hidden, encoder_mask, target_tensor=None):
        batch_size = encoder_outputs.size(0)
        decoder_input = torch.empty(batch_size, 1, dtype=torch.long, device=device).fill_(SOS_token)
        decoder_hidden = encoder_hidden
        decoder_outputs = []
        attentions = []

        for i in range(target_tensor.size(1) if target_tensor is not None else MAX_LENGTH):
            decoder_output, decoder_hidden, attn_weights = self.forward_step(
                decoder_input, decoder_hidden, encoder_outputs, encoder_mask
            )
            decoder_outputs.append(decoder_output)
            attentions.append(attn_weights)

            if target_tensor is not None:
                decoder_input = target_tensor[:, i].unsqueeze(1)
            else:
                _, topi = decoder_output.topk(1)
                decoder_input = topi.squeeze(-1).detach()

        decoder_outputs = torch.cat(decoder_outputs, dim=1)
        decoder_outputs = F.log_softmax(decoder_outputs, dim=-1)
        attentions = torch.cat(attentions, dim=1)

        return decoder_outputs, decoder_hidden, attentions

    def forward_step(self, input, hidden, encoder_outputs, encoder_mask):
        embedded = self.embedding(input)
        query = hidden[0][-1].unsqueeze(1)
        context, attn_weights = self.attention(query, encoder_outputs, encoder_mask)
        input_lstm = torch.cat((embedded, context), dim=2)

        output, hidden = self.lstm(input_lstm, hidden)
        output = self.out(output)

        return output, hidden, attn_weights

    @torch.no_grad()
    def beam_search(self, encoder_outputs, encoder_hidden, encoder_mask, beam_width, max_length):
        if beam_width < 1:
            raise ValueError("beam_width must be at least 1")

        batch_size, source_length, encoder_size = encoder_outputs.size()
        beam_size = min(beam_width, self.out.out_features - 1)
        hidden_size = encoder_hidden[0].size(-1)
        hidden = tuple(
            state.unsqueeze(2).expand(-1, -1, beam_size, -1).reshape(
                self.num_layers, batch_size * beam_size, hidden_size
            )
            for state in encoder_hidden
        )
        expanded_outputs = encoder_outputs.unsqueeze(1).expand(
            batch_size, beam_size, source_length, encoder_size
        ).reshape(batch_size * beam_size, source_length, encoder_size)
        expanded_mask = encoder_mask.unsqueeze(1).expand(
            batch_size, beam_size, source_length
        ).reshape(batch_size * beam_size, source_length)

        scores = encoder_outputs.new_full((batch_size, beam_size), float("-inf"))
        scores[:, 0] = 0
        sequences = torch.empty(
            batch_size, beam_size, 0, dtype=torch.long, device=encoder_outputs.device
        )
        finished = torch.zeros(
            batch_size, beam_size, dtype=torch.bool, device=encoder_outputs.device
        )
        decoder_input = torch.full(
            (batch_size * beam_size, 1), SOS_token, dtype=torch.long,
            device=encoder_outputs.device
        )

        for _ in range(max_length):
            logits, next_hidden, _ = self.forward_step(
                decoder_input, hidden, expanded_outputs, expanded_mask
            )
            log_probs = F.log_softmax(logits.squeeze(1), dim=-1).view(
                batch_size, beam_size, -1
            )
            log_probs[:, :, SOS_token] = float("-inf")
            log_probs = log_probs.masked_fill(finished.unsqueeze(-1), float("-inf"))
            log_probs[:, :, EOS_token] = torch.where(
                finished, torch.zeros_like(scores), log_probs[:, :, EOS_token]
            )

            candidate_scores = scores.unsqueeze(-1) + log_probs
            scores, candidates = candidate_scores.view(batch_size, -1).topk(beam_size, dim=-1)
            parents = candidates // self.out.out_features
            next_tokens = candidates % self.out.out_features

            if sequences.size(2):
                sequences = sequences.gather(
                    1, parents.unsqueeze(-1).expand(-1, -1, sequences.size(2))
                )
            sequences = torch.cat((sequences, next_tokens.unsqueeze(-1)), dim=-1)
            parent_finished = finished.gather(1, parents)
            finished = parent_finished | next_tokens.eq(EOS_token)

            state_indices = parents.unsqueeze(0).unsqueeze(-1).expand(
                self.num_layers, batch_size, beam_size, hidden_size
            )
            hidden = tuple(
                state.view(self.num_layers, batch_size, beam_size, hidden_size)
                .gather(2, state_indices)
                .reshape(self.num_layers, batch_size * beam_size, hidden_size)
                for state in next_hidden
            )
            decoder_input = next_tokens.reshape(batch_size * beam_size, 1)

            if finished.all():
                break

        best_sequences = sequences[torch.arange(batch_size, device=sequences.device), scores.argmax(1)]
        results = []
        for sequence in best_sequences.tolist():
            if EOS_token in sequence:
                sequence = sequence[:sequence.index(EOS_token) + 1]
            results.append(sequence)
        return results

def indexesFromSentence(lang, sentence):
    return [lang.word2index[word] for word in sentence.split(' ')]

def tensorFromSentence(lang, sentence, left_pad=False):
    indexes = indexesFromSentence(lang, sentence)
    indexes.append(EOS_token)
    pad = [0] * (MAX_LENGTH - len(indexes))
    indexes = pad + indexes if left_pad else indexes + pad
    return torch.tensor(indexes, dtype=torch.long, device=device).view(1, -1)

def tensorsFromPair(pair):
    input_tensor = tensorFromSentence(input_lang, pair[0], left_pad=True) 
    target_tensor = tensorFromSentence(output_lang, pair[1], left_pad=False)
    return (input_tensor, target_tensor)

def get_dataloader(batch_size, pairs, shuffle=True):
    n = len(pairs)
    input_ids = np.zeros((n, MAX_LENGTH), dtype=np.int32)
    target_ids = np.zeros((n, MAX_LENGTH), dtype=np.int32)

    for idx, (inp, tgt) in enumerate(pairs):
        inp_ids = indexesFromSentence(input_lang, inp)
        tgt_ids = indexesFromSentence(output_lang, tgt)
        inp_ids.append(EOS_token)
        tgt_ids.append(EOS_token)
        input_ids[idx, :len(inp_ids)] = inp_ids
        target_ids[idx, :len(tgt_ids)] = tgt_ids               

    data = TensorDataset(torch.LongTensor(input_ids).to(device),
                         torch.LongTensor(target_ids).to(device))
    sampler = RandomSampler(data) if shuffle else SequentialSampler(data)
    dataloader = DataLoader(data, sampler=sampler, batch_size=batch_size)
    return dataloader

def train_epoch(dataloader, encoder, decoder, encoder_optimizer,
                decoder_optimizer, criterion):
    encoder.train()
    decoder.train()

    total_loss = 0
    for data in dataloader:
        input_tensor, target_tensor = data

        encoder_optimizer.zero_grad()
        decoder_optimizer.zero_grad()

        encoder_outputs, encoder_hidden, encoder_mask = encoder(input_tensor)
        decoder_outputs, _, _ = decoder(
            encoder_outputs, encoder_hidden, encoder_mask, target_tensor
        )

        loss = criterion(
            decoder_outputs.view(-1, decoder_outputs.size(-1)),
            target_tensor.view(-1)
        )
        loss.backward()

        encoder_optimizer.step()
        decoder_optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)

def asMinutes(s):
    m = math.floor(s / 60)
    s -= m * 60
    return '%dm %ds' % (m, s)

def timeSince(since, percent):
    now = time.time()
    s = now - since
    es = s / (percent)
    rs = es - s
    return '%s (- %s)' % (asMinutes(s), asMinutes(rs))

def cutAtEOS(ids):
    return ids[:ids.index(EOS_token)] if EOS_token in ids else ids

def evaluateDataloader(encoder, decoder, dataloader):
    """Return exact-sequence accuracy using beam-search predictions."""
    encoder.eval()
    decoder.eval()
    correct, n = 0, 0
    with torch.no_grad():
        for input_tensor, target_tensor in dataloader:
            encoder_outputs, encoder_hidden, encoder_mask = encoder(input_tensor)
            predictions = decoder.beam_search(
                encoder_outputs, encoder_hidden, encoder_mask, beam_width, MAX_LENGTH
            )
            for pred, expected in zip(predictions, target_tensor.tolist()):
                pred, expected = cutAtEOS(pred), cutAtEOS(expected)
                correct += int(pred == expected)
                n += 1
    return correct / n

def train(train_dataloader, encoder, decoder, n_epochs, learning_rate=1.0,
          print_every=100, plot_every=100, dev_dataloader=None):
    start = time.time()
    plot_losses = []
    print_loss_total = 0  
    plot_loss_total = 0  

    encoder_optimizer = optim.Adadelta(encoder.parameters(), lr=learning_rate)
    decoder_optimizer = optim.Adadelta(decoder.parameters(), lr=learning_rate)
    criterion = nn.NLLLoss(ignore_index=0)   
                                             
    best_acc, best_state = -1, None

    for epoch in tqdm(range(1, n_epochs + 1)):
        loss = train_epoch(train_dataloader, encoder, decoder, encoder_optimizer, decoder_optimizer, criterion)
        print_loss_total += loss
        plot_loss_total += loss

        if epoch % print_every == 0:
            print_loss_avg = print_loss_total / print_every
            print_loss_total = 0
            print('%s (%d %d%%) %.4f' % (timeSince(start, epoch / n_epochs),
                                        epoch, epoch / n_epochs * 100, print_loss_avg))

            # Validation 
            if dev_dataloader is not None:
                dev_acc = evaluateDataloader(encoder, decoder, dev_dataloader)
                print("Epoch %d: train loss %.4f, dev exact-match accuracy %.4f"
                      % (epoch, print_loss_avg, dev_acc))
                if dev_acc > best_acc:       
                    best_acc = dev_acc
                    best_state = (copy.deepcopy(encoder.state_dict()), copy.deepcopy(decoder.state_dict()))

        if epoch % plot_every == 0:
            plot_loss_avg = plot_loss_total / plot_every
            plot_losses.append(plot_loss_avg)
            plot_loss_total = 0

    if best_state is not None:
        encoder.load_state_dict(best_state[0])
        decoder.load_state_dict(best_state[1])
        print("restored best dev model (dev acc %.4f)" % best_acc)

    showPlot(plot_losses)
    plt.savefig("loss_curve_%s.png" % NAME)

plt.switch_backend('agg')

def showPlot(points):
    plt.figure()
    fig, ax = plt.subplots()
    loc = ticker.MultipleLocator(base=0.2)
    ax.yaxis.set_major_locator(loc)
    plt.plot(points)

def evaluate(encoder, decoder, sentence, input_lang, output_lang):
    encoder.eval()
    decoder.eval()
    with torch.no_grad():
        input_tensor = tensorFromSentence(input_lang, sentence)

        encoder_outputs, encoder_hidden, encoder_mask = encoder(input_tensor)
        decoded_ids = decoder.beam_search(
            encoder_outputs, encoder_hidden, encoder_mask, beam_width, MAX_LENGTH
        )[0]

        decoded_words = []
        for idx in decoded_ids:
            if idx == EOS_token:
                decoded_words.append('<EOS>')
                break
            decoded_words.append(output_lang.index2word[idx])
    return decoded_words

def evaluateRandomly(encoder, decoder, n=10):
    for i in range(n):
        pair = random.choice(test_pairs)
        print('>', pair[0])
        print('=', pair[1])
        output_words = evaluate(encoder, decoder, pair[0], input_lang, output_lang)
        output_sentence = ' '.join(output_words)
        print('<', output_sentence)
        print('')

def saveTestPredictions(encoder, decoder, path):
    with open(path, 'w', encoding='utf-8', newline='') as predictions_file:
        writer = csv.writer(predictions_file, delimiter='\t', lineterminator='\n')
        writer.writerow(('source', 'expected', 'pred', 'correct'))
        for src, expected in test_pairs:
            pred = ' '.join(evaluate(encoder, decoder, src, input_lang, output_lang)).replace(' <EOS>', '')
            writer.writerow((src, expected, pred, int(pred == expected)))

train_dataloader = get_dataloader(batch_size, train_pairs, shuffle=True)
dev_dataloader = get_dataloader(batch_size, dev_pairs, shuffle=False)
test_dataloader = get_dataloader(batch_size, test_pairs, shuffle=False)

encoder = EncoderRNN(
    input_lang.n_words, embedding_size, hidden_size, num_layers, encoder_dropout
).to(device)
decoder = AttnDecoderRNN(
    hidden_size, output_lang.n_words, embedding_size, num_layers
).to(device)
print(NAME, "| parameters:", sum(p.numel() for p in encoder.parameters())
      + sum(p.numel() for p in decoder.parameters()), "| device:", device)

train(train_dataloader, encoder, decoder, n_epochs, learning_rate=learning_rate,
      print_every=20, plot_every=20, dev_dataloader=dev_dataloader)

encoder.eval()
decoder.eval()

test_acc = evaluateDataloader(encoder, decoder, test_dataloader)
print("TEST: exact-match accuracy %.4f" % test_acc)

evaluateRandomly(encoder, decoder)
saveTestPredictions(encoder, decoder, "test_predictions_%s.tsv" % NAME)

enc_path = "enc_%s.pth" % NAME
dec_path = "dec_%s.pth" % NAME
torch.save(encoder.state_dict(), enc_path)
torch.save(decoder.state_dict(), dec_path)

enc = EncoderRNN(
    input_lang.n_words, embedding_size, hidden_size, num_layers, encoder_dropout
)
enc.load_state_dict(torch.load(enc_path, map_location=torch.device('cpu')))  
enc.eval()  

dec = AttnDecoderRNN(
    hidden_size, output_lang.n_words, embedding_size, num_layers
)
dec.load_state_dict(torch.load(dec_path, map_location=torch.device('cpu'))) 
dec.eval()  

print(evaluate(enc.to(device), dec.to(device), test_pairs[0][0], input_lang, output_lang))
