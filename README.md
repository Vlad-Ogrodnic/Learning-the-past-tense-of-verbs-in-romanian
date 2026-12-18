# Learning-the-past-tense-of-verbs-in-romanian

# How to reproduce the results

Install the libraries once:

```
pip install -r requirements.txt
```

Then run these steps in order. Steps 1 and 2 are already done (their output is in the repo),
so you can start at step 3.

1. Build the dataset (inside `dataset/`): writes `phon_lexeme-phon_form.csv`.
   ```
   cd dataset
   python all3cleans.py
   ```
2. Make the fixed train/test split (inside `dataset/`): writes `splits/train.csv` and `splits/test.csv`.
   ```
   python make_split.py
   cd ..
   ```
3. Train the models (from the repo root). Each one writes its test predictions to `predictions/`.
   ```
   python models/m0_analogy/predict.py
   python models/m1_wickelfeatures/train.py --train-verbs 420 --log-every 10
   python models/m1_wickelfeatures/train.py --train-verbs 0 --log-every 10
   python models/m1_wickelfeatures/train.py --schedule staged --train-verbs 420 --log-every 10
   python models/m1_wickelfeatures/train.py --schedule staged --train-verbs 0 --log-every 10
   python models/m2_seq2seq/seq2seq.py
   python models/m3_transformer/train.py --schedule normal
   python models/m3_transformer/train.py --schedule gradual
   ```
   M0 takes seconds; each M1, M2 and M3 run takes about 10-20 minutes on a laptop CPU.
4. Compare all models (from the repo root): writes `results/comparison.csv` and `results/errors.csv`.
   ```
   python evaluation/compare.py dataset/splits/test.csv predictions
   ```

See `evaluation/README.md` for what each metric means and the format a model's predictions must have.

# dataset
Here is a link for the dataset (with 7269 verbs): https://zenodo.org/records/21242751?preview_file=VeLeRo_forms.csv

it's also on the repo

both the infinitive and the participle are written phonetically (the spelled infinitive is kept in the `lexeme` column)

## the files
* [phon_lexeme-phon_form.csv](dataset/phon_lexeme-phon_form.csv): cleaned csv containg data of the form root:past_tense, both phonetically
* [VeLeRo_lexemes.csv](dataset/VeLeRo_lexemes.csv): contains data of the form root:frequency
* [VeLeRo_forms.csv](dataset/VeLeRo_forms.csv): includes all conjugations for the verbs and other things (not frequency)
* [all3cleans.py](dataset/all3cleans.py): run _this_ to generate the files from VeLeRo_forms.csv


# report
Here is the report:

https://www.overleaf.com/project/6b231b805f850f8dffb5fffa/share#9ba362993039fa1d28434b4846b90000e4a8949532944ed6

you can log-in and moddify the report in overleaf
