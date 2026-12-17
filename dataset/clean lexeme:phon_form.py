import csv

input_file = 'VeLeRo_forms.csv'
output_file = 'lexeme:phon_form.csv'

with open(input_file, mode='r', encoding='utf-8') as infile, \
     open(output_file, mode='w', encoding='utf-8', newline='') as outfile:
    
    reader = csv.DictReader(infile)
    
    fieldnames = ['lexeme', 'phon_form']
    writer = csv.DictWriter(outfile, fieldnames=fieldnames)
    
    writer.writeheader()
    
    for row in reader:
        if row.get('cell') == 'part':
            writer.writerow({
                'lexeme': row.get('lexeme'),
                'phon_form': row.get('phon_form')
            })

