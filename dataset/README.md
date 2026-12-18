# Dataset


Here is a link for the dataset (with 7269 verbs): https://zenodo.org/records/21242751?preview_file=VeLeRo_forms.csv


## the files
* phon_lexeme-phon_form.csv: cleaned csv, one verb per row: `phon_lexeme` (infinitive) and `phon_form` (participle), both phonetically, plus `lexeme` (spelled infinitive), `ending` (a, e, ea, i, î) and `frequency`. This is the gold file for evaluation/evaluate.py
* VeLeRo_lexemes.csv: contains data of the form root:frequency
* VeLeRo_forms.csv: includes all conjugations for the verbs and other things (not frequency)
* all3cleans.py: run _this_ to generate the files from VeLeRo_forms.csv
