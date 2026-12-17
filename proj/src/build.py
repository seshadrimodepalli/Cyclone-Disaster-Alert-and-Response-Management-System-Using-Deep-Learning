# Injects data/data.json into the template and writes ../index.html
d=open('../data/data.json', encoding='utf-8').read()
t=open('template.html', encoding='utf-8').read().replace('/*DATA*/null',d).replace(
    '/*TRK*/null',
    open('../data/tracks_full.json', encoding='utf-8').read(),
)
open('../index.html','w', encoding='utf-8').write(t); print('built index.html',len(t),'bytes')
