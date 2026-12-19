from engine import *
e=Engine()
assert len(e.docs)==5000 and len(set(e.plain))==5000
for q in ['"machine learning" AND neural NOT image','python OR java','database','pythn','how can computers understand human speech']:
 r=e.search(q,'Hybrid','','',5)
 print(q,r['total'],r['fix'],r['items'][0]['title'][:70] if r['total'] else '',flush=True)
 if 'NOT' in q:assert all(' image ' not in e.plain[d['id']] and ' machine learning ' in e.plain[d['id']] for d in r['items'])
metrics=e.evaluate()
Path('data/evaluation.json').write_text(json.dumps(metrics),'utf8')
print([(m['mode'],m['MRR']) for m in metrics])
