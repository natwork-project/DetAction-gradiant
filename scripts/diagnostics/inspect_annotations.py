from pymongo import MongoClient
col = MongoClient('mongodb://mongo:27017')['signaldb']['sigmf']
tot = {}
valores = {}
for d in col.find({}, {'metadata.annotations': 1}):
    for a in d.get('metadata', {}).get('annotations', []):
        lab = str(a.get('core:label', '')).strip()
        if not lab: continue
        tot[lab] = tot.get(lab, 0) + 1
        if lab.lower() != 'jamming': continue
        v = repr(a.get('core:freq_lower_edge'))[:30]
        valores[v] = valores.get(v, 0) + 1
print('anotaciones por label:', tot)
print()
print('valores de core:freq_lower_edge en JAMMING:')
for v, n in sorted(valores.items(), key=lambda x: -x[1])[:15]: print('   %6d x  %s' % (n, v))
