"""
Wickelfeatures, a simplified and easy-to-follow version (no PyTorch).

The idea in 4 steps:
  1. Each sound has a few FEATURES (e.g. 'k' = stop, velar, voiceless).
  2. A WICKELPHONE is a sound together with its neighbors: (previous, center, next).
         'f a k' -> (#,f,a) (f,a,k) (a,k,#)       # = word boundary
  3. A WICKELFEATURE is one feature from each of the 3 sounds:
         (feature of previous, feature of center, feature of next)
     So one Wickelphone turns on several Wickelfeatures (not just one).
     This way similar sounds (e.g. 'p' and 'b') share Wickelfeatures
     => the network can generalize, which one-hot by position does not allow.
  4. A word = the 0/1 vector of all Wickelfeatures turned on by its Wickelphones.
     Order is implicit (there is no "position 3" anymore), as in R&M 1986.
"""
from itertools import product
import numpy as np

BOUNDARY = ('boundary', '#')          # special feature for the word boundary

# --------------------------------------------------------------------------
# 1. Feature table:  sound -> (manner, place, voice/height)
#    + 'stress' comes from the symbol (á, í, ú, é, ó, ɨ́ = stressed)
# --------------------------------------------------------------------------
FEATURES = {
    # symbol: (manner of articulation, place of articulation, voicing / height)
    # --- stops
    'p': ('stop', 'labial', 'voiceless'),  'b': ('stop', 'labial', 'voiced'),
    't': ('stop', 'coronal', 'voiceless'), 'd': ('stop', 'coronal', 'voiced'),
    'k': ('stop', 'velar', 'voiceless'),   'g': ('stop', 'velar', 'voiced'),
    # --- affricates
    'ʦ': ('affricate', 'coronal', 'voiceless'),
    'ʧ': ('affricate', 'palatal', 'voiceless'),
    'ʤ': ('affricate', 'palatal', 'voiced'),
    # --- fricatives
    'f': ('fricative', 'labial', 'voiceless'),  'v': ('fricative', 'labial', 'voiced'),
    's': ('fricative', 'coronal', 'voiceless'), 'z': ('fricative', 'coronal', 'voiced'),
    'ʃ': ('fricative', 'palatal', 'voiceless'), 'ʒ': ('fricative', 'palatal', 'voiced'),
    'h': ('fricative', 'velar', 'voiceless'),
    # --- nasals, liquids, glides
    'm': ('nasal', 'labial', 'voiced'),   'n': ('nasal', 'coronal', 'voiced'),
    'r': ('liquid', 'coronal', 'voiced'), 'l': ('liquid', 'coronal', 'voiced'),
    'j': ('glide', 'palatal', 'voiced'),  'w': ('glide', 'labial', 'voiced'),
    'E': ('glide', 'front', 'voiced'),    'O': ('glide', 'back', 'voiced'),  # e/o in diphthongs (ea, oa)
    # --- vowels (unstressed)
    'i': ('vowel', 'front', 'high'),   'e': ('vowel', 'front', 'mid'),
    'ə': ('vowel', 'central', 'mid'),  'a': ('vowel', 'central', 'low'),
    'ɨ': ('vowel', 'central', 'high'),
    'u': ('vowel', 'back', 'high'),    'o': ('vowel', 'back', 'mid'),
}
# stressed vowels = base vowel + stress
STRESSED = {'á': 'a', 'í': 'i', 'ú': 'u', 'é': 'e', 'ó': 'o', 'ɨ́': 'ɨ'}

DIMS = ['manner', 'place', 'voice/height', 'stress']


def phoneme_features(symbol):
    """'á' -> [('manner','vowel'), ('place','central'), ('voice/height','low'), ('stress','stressed')]"""
    if symbol == '#':
        return [BOUNDARY]
    stress = 'unstressed'
    base = symbol
    if symbol in STRESSED:
        base, stress = STRESSED[symbol], 'stressed'
    if base not in FEATURES:
        raise KeyError(f"Unknown sound '{symbol}': add it to FEATURES")
    manner, place, vh = FEATURES[base]
    return list(zip(DIMS, (manner, place, vh, stress)))


# --------------------------------------------------------------------------
# 2. Wickelphones and Wickelfeatures
# --------------------------------------------------------------------------
def wickelphones(phonemes):
    p = ['#'] + list(phonemes) + ['#']
    return [(p[i - 1], p[i], p[i + 1]) for i in range(1, len(p) - 1)]


def wickelfeatures_of_wickelphone(wp, reduce=True):
    """All combinations (feature of previous x center x next).
    reduce=True: as in R&M, keep only the triples where the two neighbors' features
    are from the SAME dimension (e.g. manner-manner). This cuts the number of units ~4x
    without losing much information (each feature still appears several times)."""
    prev, cur, nxt = wp
    out = []
    for fp, fc, fn in product(phoneme_features(prev), phoneme_features(cur), phoneme_features(nxt)):
        if reduce and BOUNDARY not in (fp, fn) and fp[0] != fn[0]:
            continue
        out.append((fp, fc, fn))
    return out


def wickelfeatures(phonemes, reduce=True):
    """The set of Wickelfeatures turned on by a word (a list of sounds)."""
    s = set()
    for wp in wickelphones(phonemes):
        s.update(wickelfeatures_of_wickelphone(wp, reduce))
    return s


# --------------------------------------------------------------------------
# 3. Vocabulary + encoding as a 0/1 vector
# --------------------------------------------------------------------------
def build_vocab(words, reduce=True):
    """words: list of lists of sounds -> dict {wickelfeature: index}"""
    feats = set()
    for w in words:
        feats |= wickelfeatures(w, reduce)
    return {f: i for i, f in enumerate(sorted(feats))}


def active_indices(phonemes, vocab, reduce=True):
    return sorted(vocab[f] for f in wickelfeatures(phonemes, reduce) if f in vocab)


def encode(words, vocab, reduce=True):
    """list of words -> 0/1 matrix (n_words, n_wickelfeatures)"""
    M = np.zeros((len(words), len(vocab)), dtype=np.float32)
    for r, w in enumerate(words):
        M[r, active_indices(w, vocab, reduce)] = 1.0
    return M


# --------------------------------------------------------------------------
# 4. Decoding: the network gives probabilities for Wickelfeatures, not letters.
#    We pick, among a few candidate forms, the one that fits best.
#    (R&M used a "binding network" for free generation - a possible next step.)
# --------------------------------------------------------------------------
SUFFIXES = [['á', 't'], ['í', 't'], ['ú', 't'], ['ɨ́', 't']]


def candidates(inf, gold=None):
    """Possible participle forms for an infinitive: infinitive+t, stem+suffix, (+ the correct form)."""
    c = {tuple(inf) + ('t',)}
    for k in (1, 2):
        for s in SUFFIXES:
            c.add(tuple(inf[:-k]) + tuple(s))
    if gold is not None:
        c.add(tuple(gold))
    return [list(x) for x in sorted(c)]


def decode(probs, cands, vocab, reduce=True):
    """probs: the network's probabilities (n_wickelfeatures,). Returns the candidate with the highest score.
    score = the (Bernoulli) log-likelihood of the candidate's 0/1 vector."""
    p = np.clip(probs, 1e-6, 1 - 1e-6)
    lp, l1p = np.log(p), np.log(1 - p)
    base = l1p.sum()
    best, best_score = None, -np.inf
    for c in cands:
        idx = active_indices(c, vocab, reduce)
        score = base + (lp[idx] - l1p[idx]).sum()
        if score > best_score:
            best, best_score = c, score
    return best
