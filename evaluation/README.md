# Evaluation

All models are trained on `dataset/splits/train.csv` and tested on `dataset/splits/test.csv`
(made by `dataset/make_split.py`). Each model writes its test predictions to `predictions/`
(format below), one file per run, e.g. `predictions/m3_transformer_normal_seed1.csv`.
Put nothing else in `predictions/`.

## Comparing all models: `compare.py`

```
python evaluation/compare.py dataset/splits/test.csv predictions
```

Scores every file in `predictions/` and writes:
- `results/comparison.csv`: one row per model, with all the metrics below, overall and per ending;
- `results/errors.csv`: every wrong prediction of every model (for qualitative examples).

## One model in detail: `evaluate.py`

`evaluate.py` compares a model's predicted participles with the correct (gold) ones.

```
python evaluation/evaluate.py dataset/splits/test.csv predictions/m3_transformer_normal_seed1.csv --by ending --weight frequency --out results/m3_details.csv
```

- `dataset/splits/test.csv`: the gold file, with columns
  `phon_lexeme, phon_form, lexeme, ending, frequency`.
- `predictions.csv`: one row per verb, with columns `phon_lexeme` (copied from the gold file)
  and `prediction`. A verb with no prediction counts as wrong.
- `--by ending`: also show the results per infinitive ending.
- `--weight frequency`: also show `token_accuracy`.
- `--out`: save one row per verb (gold, prediction, scores), to read the errors.

Spaces are removed before comparing, so `k ɨ n t á t` and `kɨntát` are the same word.
Stress marks count: `kɨntát` and `kɨ́ntat` are different.

## Predictions format

Every model must write one CSV file with one row per test verb:

```
phon_lexeme,prediction
b á t e,b ə t ú t
k ɨ n t á,k ɨ n t á t
```

- `phon_lexeme`: copy it unchanged from the gold file (do not strip stress or rewrite it),
  otherwise the verb is not matched and counts as missing.
- `prediction`: the predicted participle in the same phonetic notation as the gold
  `phon_form`, with stress marks. Spaces between sounds are optional.

## Metrics

| Column | Question it answers | Example |
|---|---|---|
| `verbs` | How many verbs are in this group? | |
| `accuracy` | Is the whole participle exactly right? Share of verbs, every verb counts the same. | *bate → bătut* ✓, *bate → batut* ✗ |
| `pattern_accuracy` | Is the ending type right (`s`, `ut`, `t`, `at`, `it`, `ât`), whatever the stem? | *bate → batut* ✓ (right `ut`), *bate → bas* ✗ |
| `mean_edit_distance` | How far is the prediction from the gold form, on average? Number of characters to insert, delete or replace (0 = correct). | *batut* vs *bătut* = 1 |
| `token_accuracy` | Like `accuracy`, but each verb counts as often as it appears in texts (`--weight`). How many participles would the model get right in real text? | *fi* (13.6M occurrences) weighs more than *abandona* |
| `macro accuracy` | Printed under each `--by` table: the mean of the groups' accuracies, so every group counts the same, however many verbs it has. | |

Why several: the infinitive ending predicts most participles, so a model can get a high
`accuracy` overall while failing on the hard verbs. Always look at the results per group.

Example, a trivial predictor (`-a/-i/-î` → add `t`; `-ea` → `-ut`; `-e` → `-s`):

| ending | verbs | accuracy | pattern_accuracy | token_accuracy |
|---|---|---|---|---|
| all | 7269 | 0.956 | 0.983 | 0.682 |
| a | 4627 | 0.999 | 1.000 | 1.000 |
| e | 283 | 0.046 | 0.661 | 0.042 |
| ea | 54 | 0.204 | 0.519 | 0.886 |
| i | 2271 | 0.998 | 0.998 | 0.455 |
| î | 34 | 1.000 | 1.000 | 1.000 |

Macro accuracy: 0.649. The `i` row has a low `token_accuracy` because of one verb,
*fi → \*fit*, which is very frequent.
