import csv

input_file = 'VeLeRo_forms.csv'
output_file = 'lexeme:phon_lexeme.csv'

with open(input_file, mode='r', encoding='utf-8') as infile, \
     open(output_file, mode='w', encoding='utf-8', newline='') as outfile:
    
    reader = csv.DictReader(infile)
    
    fieldnames = ['lexeme', 'phon_lexeme']
    writer = csv.DictWriter(outfile, fieldnames=fieldnames)
    
    writer.writeheader()
    
    for row in reader:
        if row.get('cell') == 'inf':
            writer.writerow({
                'lexeme': row.get('lexeme'),#aci
                'phon_lexeme': row.get('phon_form')
            })

