import csv

input_file = 'lexeme-phon_form.csv'
input_file2 = 'lexeme-phon_lexeme.csv'
output_file = 'phon_lexeme-phon_form.csv'

with open(input_file, mode='r', encoding='utf-8') as infile, \
     open(input_file2, mode='r', encoding='utf-8') as infile2, \
     open(output_file, mode='w', encoding='utf-8', newline='') as outfile:
    
    reader = csv.DictReader(infile)
    reader2 = csv.DictReader(infile2)
    
    fieldnames = ['phon_lexeme', 'phon_form']
    writer = csv.DictWriter(outfile, fieldnames=fieldnames)
    
    writer.writeheader()
    
    for row,row2 in zip(reader,reader2):
        #if row.get('cell') == 'inf':
        writer.writerow({
            'phon_lexeme': row2.get('phon_lexeme'),#aci
            'phon_form': row.get('phon_form')
        })

