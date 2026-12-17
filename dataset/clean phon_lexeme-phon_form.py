import pandas as pd

# Joins the phonetic infinitive and the phonetic participle of each verb (by the spelled
# infinitive, `lexeme`), and adds its ending and corpus frequency.
participles = pd.read_csv('lexeme-phon_form.csv', dtype=str)
infinitives = pd.read_csv('lexeme-phon_lexeme.csv', dtype=str)
frequencies = pd.read_csv('VeLeRo_lexemes.csv', dtype=str).rename(columns={'lexeme_id': 'lexeme'})

verbs = infinitives.merge(participles, on='lexeme').merge(frequencies, on='lexeme', how='left')

# Infinitive ending, from the spelling: a, e, ea, i or î.
verbs['ending'] = verbs['lexeme'].map(lambda w: 'ea' if w.endswith('ea') else w[-1])

verbs = verbs[['phon_lexeme', 'phon_form', 'lexeme', 'ending', 'frequency']]
verbs.to_csv('phon_lexeme-phon_form.csv', index=False)
