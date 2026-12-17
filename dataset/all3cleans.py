
with open(c1, mode='r', encoding='utf-8') as f1, \
     open(c2, mode='r', encoding='utf-8') as f2, \
     open(c3, mode='r', encoding='utf-8') as f3:
     for c in [c1,c2,c3]:
        exec(c)
