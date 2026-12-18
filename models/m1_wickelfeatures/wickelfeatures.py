"""
Wickelfeatures, versiunea simplificata si usor de inteles (fara PyTorch).

Ideea in 4 pasi:
  1. Fiecare sunet are cateva TRASATURI (ex: 'k' = oprit, velar, fara voce, nepunctat).
  2. Un WICKELPHONE e un sunet impreuna cu vecinii lui:  (anterior, central, urmator).
         'f a k' -> (#,f,a) (f,a,k) (a,k,#)       # = limita cuvantului
  3. Un WICKELFEATURE e o trasatura din fiecare dintre cele 3 sunete:
         (trasatura anterior, trasatura central, trasatura urmator)
     Deci un Wickelphone aprinde mai multe Wickelfeatures (nu doar una).
     Asa sunete asemanatoare (ex: 'p' si 'b') au Wickelfeatures comune
     => reteaua poate generaliza, ceea ce one-hot pe pozitii nu permite.
  4. Un cuvant = vectorul 0/1 cu toate Wickelfeatures aprinse de Wickelphones lui.
     Ordinea e implicita (nu mai exista "pozitia 3"), la fel ca in R&M 1986.
"""
from itertools import product
import numpy as np

BOUNDARY = ('boundary', '#')          # trasatura speciala pentru limita cuvantului

# --------------------------------------------------------------------------
# 1. Tabelul de trasaturi:  sunet -> (manner, place, voice/height)
#    + 'stress' se deduce din simbol (á, í, ú, é, ó, ɨ́ = accentuate)
# --------------------------------------------------------------------------
FEATURES = {
    # simbol: (felul articularii, locul articularii, vocea / inaltimea)
    # --- oclusive
    'p': ('stop', 'labial', 'voiceless'),  'b': ('stop', 'labial', 'voiced'),
    't': ('stop', 'coronal', 'voiceless'), 'd': ('stop', 'coronal', 'voiced'),
    'k': ('stop', 'velar', 'voiceless'),   'g': ('stop', 'velar', 'voiced'),
    # --- africate
    'ʦ': ('affricate', 'coronal', 'voiceless'),
    'ʧ': ('affricate', 'palatal', 'voiceless'),
    'ʤ': ('affricate', 'palatal', 'voiced'),
    # --- fricative
    'f': ('fricative', 'labial', 'voiceless'),  'v': ('fricative', 'labial', 'voiced'),
    's': ('fricative', 'coronal', 'voiceless'), 'z': ('fricative', 'coronal', 'voiced'),
    'ʃ': ('fricative', 'palatal', 'voiceless'), 'ʒ': ('fricative', 'palatal', 'voiced'),
    'h': ('fricative', 'velar', 'voiceless'),
    # --- nazale, lichide, semivocale
    'm': ('nasal', 'labial', 'voiced'),   'n': ('nasal', 'coronal', 'voiced'),
    'r': ('liquid', 'coronal', 'voiced'), 'l': ('liquid', 'coronal', 'voiced'),
    'j': ('glide', 'palatal', 'voiced'),  'w': ('glide', 'labial', 'voiced'),
    'E': ('glide', 'front', 'voiced'),    'O': ('glide', 'back', 'voiced'),  # e/o din diftongi (ea, oa)
    # --- vocale (neaccentuate)
    'i': ('vowel', 'front', 'high'),   'e': ('vowel', 'front', 'mid'),
    'ə': ('vowel', 'central', 'mid'),  'a': ('vowel', 'central', 'low'),
    'ɨ': ('vowel', 'central', 'high'),
    'u': ('vowel', 'back', 'high'),    'o': ('vowel', 'back', 'mid'),
}
# vocalele accentuate = vocala de baza + stress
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
        raise KeyError(f"Sunet necunoscut '{symbol}': adauga-l in FEATURES")
    manner, place, vh = FEATURES[base]
    return list(zip(DIMS, (manner, place, vh, stress)))


# --------------------------------------------------------------------------
# 2. Wickelphones si Wickelfeatures
# --------------------------------------------------------------------------
def wickelphones(phonemes):
    p = ['#'] + list(phonemes) + ['#']
    return [(p[i - 1], p[i], p[i + 1]) for i in range(1, len(p) - 1)]


def wickelfeatures_of_wickelphone(wp, reduce=True):
    """Toate combinatiile (trasatura anterior x central x urmator).
    reduce=True: ca in R&M, pastram doar triplele in care trasaturile vecinilor sunt
    din ACEEASI dimensiune (ex: manner-manner). Reduce numarul de unitati ~4x,
    fara pierdere mare de informatie (fiecare trasatura apare in continuare de mai multe ori)."""
    prev, cur, nxt = wp
    out = []
    for fp, fc, fn in product(phoneme_features(prev), phoneme_features(cur), phoneme_features(nxt)):
        if reduce and BOUNDARY not in (fp, fn) and fp[0] != fn[0]:
            continue
        out.append((fp, fc, fn))
    return out


def wickelfeatures(phonemes, reduce=True):
    """Multimea de Wickelfeatures aprinse de un cuvant (lista de sunete)."""
    s = set()
    for wp in wickelphones(phonemes):
        s.update(wickelfeatures_of_wickelphone(wp, reduce))
    return s


# --------------------------------------------------------------------------
# 3. Vocabular + codare in vector 0/1
# --------------------------------------------------------------------------
def build_vocab(words, reduce=True):
    """words: lista de liste de sunete -> dict {wickelfeature: index}"""
    feats = set()
    for w in words:
        feats |= wickelfeatures(w, reduce)
    return {f: i for i, f in enumerate(sorted(feats))}


def active_indices(phonemes, vocab, reduce=True):
    return sorted(vocab[f] for f in wickelfeatures(phonemes, reduce) if f in vocab)


def encode(words, vocab, reduce=True):
    """lista de cuvinte -> matrice (n_cuvinte, n_wickelfeatures) cu 0/1"""
    M = np.zeros((len(words), len(vocab)), dtype=np.float32)
    for r, w in enumerate(words):
        M[r, active_indices(w, vocab, reduce)] = 1.0
    return M


# --------------------------------------------------------------------------
# 4. Decodare: reteaua da probabilitati pe Wickelfeatures, nu litere.
#    Alegem dintre cateva forme-candidat pe cea care se potriveste cel mai bine.
#    (R&M foloseau o "binding network" pentru generare libera - pas urmator.)
# --------------------------------------------------------------------------
SUFFIXES = [['á', 't'], ['í', 't'], ['ú', 't'], ['ɨ́', 't']]


def candidates(inf, gold=None):
    """Forme posibile de participiu pentru un infinitiv: infinitiv+t, tulpina+sufix, (+ forma corecta)."""
    c = {tuple(inf) + ('t',)}
    for k in (1, 2):
        for s in SUFFIXES:
            c.add(tuple(inf[:-k]) + tuple(s))
    if gold is not None:
        c.add(tuple(gold))
    return [list(x) for x in sorted(c)]


def decode(probs, cands, vocab, reduce=True):
    """probs: probabilitatile retelei (n_wickelfeatures,). Intoarce candidatul cu scor maxim.
    scor = log-verosimilitatea (Bernoulli) a vectorului 0/1 al candidatului."""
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
