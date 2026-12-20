from pathlib import Path
import json
p=Path('cache/documents.json')
docs=json.loads(p.read_text('utf8'))
def norm(t):return ' '.join(t.lower().split())
titles={norm(d['title']) for d in docs}
urls={d['url'] for d in docs}
seen=set()
for i,d in enumerate(docs):
    if norm(d['text']) in seen:
        for file in sorted(Path('cache').glob(d['topic']+'[0-9]*.json'),reverse=True):
            for item in json.loads(file.read_text('utf8'))['results']:
                title=item['title'] or ''
                url=item['doi'] or item['id']
                words=sorted((j,w) for w,ii in (item['abstract_inverted_index'] or {}).items() for j in ii)
                body=' '.join(w for _,w in words)
                if len(words)>=60 and title and norm(title) not in titles and url not in urls and norm(body) not in seen and ' the ' in body:
                    d.update(text=body,url=url,title=title);urls.add(url);titles.add(norm(title));print(i);break
            else:continue
            break
    seen.add(norm(d['text']))
assert len(seen)==5000
p.write_text(json.dumps(docs,ensure_ascii=False),'utf8')
