c1,c2,c3="clean lexeme-phon_form.py", "clean lexeme-phon_lexeme.py","clean phon_lexeme-phon_form.py"


with open(c1, mode='r', encoding='utf-8') as f1, \
     open(c2, mode='r', encoding='utf-8') as f2, \
     open(c3, mode='r', encoding='utf-8') as f3:
     for f in [f1,f2,f3]:
        exec(f.read())
