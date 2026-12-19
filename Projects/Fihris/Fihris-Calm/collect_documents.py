"""Collect public Python documentation and PEPs with requests + BeautifulSoup.
Run: python collect_documents.py --limit 1000
No authentication, uploads, or private course files are used.
"""
import argparse, concurrent.futures, hashlib, json, re, threading, time
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urldefrag, urljoin, urlparse
from urllib.robotparser import RobotFileParser
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'corpus'
CACHE = ROOT / 'cache' / 'crawl-cache'
AGENT = 'FihrisCourseProject/1.0 (educational document retrieval)'
SEEDS = ['https://docs.python.org/3/', 'https://peps.python.org/']
LOCK = threading.Lock()
LAST = {}
ROBOTS = {}
LOG = []

def canonical(url):
    p = urlparse(urldefrag(url)[0])
    if p.scheme != 'https' or p.query: return None
    if p.netloc == 'docs.python.org':
        if not p.path.startswith('/3/'): return None
        if p.path == '/3/': return 'https://docs.python.org/3/'
        if not p.path.endswith('.html') or any(x in p.path for x in ['/search.html','/genindex','/py-modindex','/whatsnew/changelog','/_']): return None
    elif p.netloc == 'peps.python.org':
        if p.path != '/' and not re.fullmatch(r'/pep-\d{4}/',p.path): return None
    else: return None
    return p._replace(query='',fragment='').geturl()

def download(url):
    domain=urlparse(url).netloc
    with LOCK:
        delay=max(0, LAST.get(domain,0)+0.3-time.monotonic())
        LAST[domain]=time.monotonic()+delay
    if delay: time.sleep(delay)
    response=requests.get(url,headers={'User-Agent':AGENT},timeout=(10,35))
    response.raise_for_status()
    return response

def fetch(url):
    start=time.monotonic()
    try:
        if not ROBOTS[urlparse(url).netloc].can_fetch(AGENT,url): return {'url':url,'status':'robots_disallowed'}
        key=hashlib.sha256(url.encode()).hexdigest()
        cache=CACHE/(key+'.html')
        if cache.exists(): html=cache.read_text(encoding='utf-8'); cached=True
        else:
            response=download(url)
            if not canonical(response.url): return {'url':url,'status':'redirect_outside_scope'}
            if 'text/html' not in response.headers.get('Content-Type',''): return {'url':url,'status':'non_html'}
            html=response.content.decode('utf-8'); cache.write_text(html,encoding='utf-8'); cached=False
        # Repair legacy cache entries decoded by requests as ISO-8859-1.
        if any(marker in html for marker in ('Â¶','â\x80','Ã')):
            try:
                html=html.encode('latin-1').decode('utf-8')
                cache.write_text(html,encoding='utf-8')
            except (UnicodeEncodeError,UnicodeDecodeError): pass
        soup=BeautifulSoup(html,'html.parser')
        links=sorted({v for a in soup.select('a[href]') if (v:=canonical(urljoin(url,a['href'])))})
        article=soup.select_one('div.body') if 'docs.python.org' in url else soup.select_one('article')
        article=article or soup.select_one('main')
        if not article: return {'url':url,'status':'no_article','links':links}
        title_node=article.find('h1') or soup.title
        title=title_node.get_text(' ',strip=True).replace('¶','').strip() if title_node else url
        for el in article.select('script,style,nav,header,footer,.headerlink,.sidebar,.related,.toc-backref'): el.decompose()
        text='\n'.join(line for s in article.get_text('\n').splitlines() if (line:=re.sub(r'\s+',' ',s).strip()))
        words=len(re.findall(r'\b\w+\b',text))
        return {'url':url,'status':'ok','links':links,'title':title,'text':text,'word_count':words,'cached':cached,'elapsed_ms':round((time.monotonic()-start)*1000)}
    except Exception as exc: return {'url':url,'status':'error','error':str(exc)}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--limit',type=int,default=1000);args=parser.parse_args()
    if not 1<=args.limit<=5000: parser.error('limit must be 1..5000')
    OUT.mkdir(exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True);(OUT/'Documents').mkdir(exist_ok=True)
    for base in SEEDS:
        host=urlparse(base).netloc; robots_url=f'https://{host}/robots.txt'
        try: robots_text=download(robots_url).text
        except requests.HTTPError as exc:
            if exc.response.status_code==404: robots_text='# robots.txt returned HTTP 404; no restrictions supplied.\nUser-agent: *\nAllow: /\n'
            else: raise
        rp=RobotFileParser();rp.parse(robots_text.splitlines());ROBOTS[host]=rp
        (OUT/(host+'-robots.txt')).write_text(robots_text,encoding='utf-8')
    queue=deque(SEEDS);queued=set(SEEDS);seen=set();hashes=set();docs=[];date=datetime.now(timezone.utc).isoformat()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        while queue and len(docs)<args.limit and len(seen)<args.limit*3:
            batch=[]
            while queue and len(batch)<8:
                url=queue.popleft()
                if url not in seen: seen.add(url);batch.append(url)
            for result in executor.map(fetch,batch):
                for link in result.pop('links',[]):
                    if link not in queued: queued.add(link);queue.append(link)
                body=result.pop('text',None)
                if body and result.get('word_count',0)>=80 and result['url'] not in SEEDS and not result['url'].endswith(('/contents.html','/license.html','/copyright.html','/about.html','/bugs.html')):
                    digest=hashlib.sha256(re.sub(r'\s+',' ',body).strip().lower().encode()).hexdigest()
                    if digest in hashes: result['status']='duplicate'
                    elif len(docs)<args.limit:
                        hashes.add(digest);doc_id=f'doc-{len(docs)+1:04d}'
                        doc={'id':doc_id,'title':result['title'],'text':body,'url':result['url'],'source':urlparse(result['url']).netloc,'language':'en','word_count':result['word_count'],'sha256':digest,'retrieved_at':date,'category':'Python documentation' if 'docs.python.org' in result['url'] else 'Python Enhancement Proposal'}
                        docs.append(doc);(OUT/'Documents'/(doc_id+'.txt')).write_text(body,encoding='utf-8')
                elif body: result['status']='short_or_index'
                LOG.append(result)
            (OUT/'documents.json').write_text(json.dumps(docs,ensure_ascii=False),encoding='utf-8')
            print(json.dumps({'documents':len(docs),'visited':len(seen),'queued':len(queue),'sources':dict(Counter(d['source'] for d in docs))}),flush=True)
    (OUT/'crawl-log.json').write_text(json.dumps(LOG,ensure_ascii=False,indent=2),encoding='utf-8')
    report={'documents':len(docs),'unique_urls':len({d['url'] for d in docs}),'unique_text_hashes':len(hashes),'words':sum(d['word_count'] for d in docs),'sources':dict(Counter(d['source'] for d in docs)),'statuses':dict(Counter(r['status'] for r in LOG)),'requested_limit':args.limit,'retrieved_at':date,'min_words':min((d['word_count'] for d in docs),default=0),'max_words':max((d['word_count'] for d in docs),default=0),'method':'requests + BeautifulSoup; main article text; whole pages; exact normalized-text deduplication; robots checked; >=0.3 seconds between requests to each host. No near-duplicate removal.'}
    (OUT/'collection-report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report),flush=True)

if __name__=='__main__': main()
