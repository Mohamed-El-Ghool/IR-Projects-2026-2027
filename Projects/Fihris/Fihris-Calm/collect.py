import requests,json,time,re,hashlib
from pathlib import Path
out=Path('cache');out.mkdir(exist_ok=True)
docs=json.loads(Path('data/documents.json').read_text('utf8'))[:1000]
rows=[dict(title=d['title'],text=d['text'],url=d['url'],topic='Python',source='PEPs' if 'peps.' in d['url'] else 'Python Docs') for d in docs]
seen={d['title'].lower() for d in rows}
urls={d['url'] for d in rows}
for topic,q in zip(['Artificial Intelligence','Machine Learning','Data Science','Databases','Networks','Web Development','Information Retrieval','Algorithms'],['artificial intelligence','machine learning','data science','database systems','computer networks','web development','information retrieval','algorithms']):
 n=0
 for page in range(1,11):
  f=Path('cache')/(topic+str(page)+'.json')
  if not f.exists():
   r=requests.get('https://api.openalex.org/works',params={'filter':'primary_topic.field.id:17,has_abstract:true','search':q,'per_page':100,'page':page,'select':'id,title,abstract_inverted_index,doi'},timeout=35)
   if r.status_code!=200:print(r.status_code,r.text[:180],flush=True);break
   f.write_bytes(r.content);time.sleep(.25)
  for d in json.loads(f.read_text('utf8'))['results']:
   title=d['title'] or ''
   url=d['doi'] or d['id']
   if title.lower() in seen or url in urls or not title:continue
   words=sorted((i,w) for w,ii in (d['abstract_inverted_index'] or {}).items() for i in ii)
   if len(words)<50:continue
   body=' '.join(w for _,w in words)
   if not re.search(r'\b(the|and|of)\b',body):continue
   rows.append(dict(title=title,text=body,url=url,topic=topic,source='OpenAlex'))
   seen.add(title.lower());urls.add(url);n+=1
   if n==500:break
  if n==500:break
 print(topic,n,flush=True)
 (out/'documents.json').write_text(json.dumps(rows,ensure_ascii=False),'utf8')
