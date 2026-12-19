import React,{useState as state,useEffect as effect} from 'react'
import {createRoot} from 'react-dom/client'
import {Search,Library,Layers,ChartNoAxesColumn,Users,Clock,Bookmark,Upload,ArrowUpRight,X,Sparkles,ArrowRight,SlidersHorizontal,Download,ChevronDown,BookOpen,Network,Database,Code,Brain,Cpu,Globe,ChartSpline,FileText,History} from 'lucide-react'
import {motion} from 'framer-motion'
import {BarChart,Bar,XAxis,YAxis,ResponsiveContainer,Cell} from 'recharts'
import './style.css'
const modes=['Hybrid','Semantic','BM25','TF-IDF','Porter'],nav={Search,Library,Index:Layers,Evaluation:ChartNoAxesColumn,Team:Users}
const examples=['Neural networks','Python decorators','How do search engines rank pages?']
const num=x=>x?.toLocaleString('en-US'),fmt=x=>x?.toFixed(3)
async function api(path,params={},opts={}){
 const r=await fetch('/api/'+path+'?'+new URLSearchParams(params),opts)
 if(!r.ok)throw Error((await r.json().catch(()=>({}))).detail||'Please try again.')
 return r.json()
}
function memory(key,start){
 const [v,set]=state(()=>JSON.parse(localStorage.getItem(key)||'null')??start)
 return [v,x=>{localStorage.setItem(key,JSON.stringify(x));set(x)}]
}
function Wave(){
 return <svg aria-hidden="true" className="wave" viewBox="0 0 1440 460" preserveAspectRatio="none"><defs><linearGradient id="a"><stop stopColor="#84beba"/><stop offset=".14" stopColor="#6397aa"/><stop offset=".35" stopColor="#6d9da2" stopOpacity=".05"/><stop offset=".64" stopColor="#668a95" stopOpacity=".04"/><stop offset=".87" stopColor="#7e9aaf"/><stop offset="1" stopColor="#98b6bb"/></linearGradient></defs>
 {Array.from({length:66},(_,i)=><path key={i} d={'M -10 '+(95+i*3)+' C 175 '+(55+5*i)+' 220 '+(465-i*4)+' 550 265 S 960 420 1180 '+(240+i*.9)+' S 1340 '+(50+i*4)+' 1460 '+(95+i*2.4)} fill="none" stroke="url(#a)" opacity={.26+.24*Math.sin(i/8)} strokeWidth={i%3?1:1.6} strokeDasharray={i%3?'1 4':'none'}/>)}</svg>
}
function Evaluation({data,run}){
 const best=[...data].sort((a,b)=>b.MAP-a.MAP)[0]
 return <><article><h2>Ranking comparison</h2><p>15 known-item queries · One assigned target per query. MAP and MRR coincide here because only one document is labeled relevant.</p>
 <ResponsiveContainer width="100%" height={195}><BarChart data={data}><XAxis dataKey="mode" stroke="#a7adc5" fontSize={12}/><YAxis domain={[0,1]} stroke="#a7adc5" width={32}/><Bar dataKey="MAP" radius={[7,7,0,0]} label={{fill:'white',formatter:fmt}} maxBarSize={96}>{data.map(r=><Cell key={r.mode} fill={r===best?'#008b87':'#54758b'}/>)}</Bar></BarChart></ResponsiveContainer>
 <h3>Highest MAP@10 · {best.mode}</h3><div className="scroll"><table><thead><tr>{['Mode','P@10','Recall@10','P@5','MAP@10','MRR@10'].map(x=><th key={x}>{x}</th>)}</tr></thead><tbody>{data.map(r=><tr key={r.mode}><td>{r.mode}</td>{[r.precision,r.recall,r.p5,r.MAP,r.MRR].map((v,i)=><td key={i}>{fmt(v)}</td>)}</tr>)}</tbody></table></div></article>
 <h2>Query breakdown · {best.mode}</h2>{best.rows.map(r=><article key={r.q}><button onClick={()=>run(r.q,best.mode)}>{r.q} <ArrowRight/></button><p>{r.target} · {r.rank?'Rank '+r.rank:'Outside top 10'}</p></article>)}</>
}
function Team(){
 const [people,set]=memory('team',['Collection','Preprocessing','Indexing','Ranking','Semantic search','Interface','Evaluation'].map((role,i)=>({name:'Member '+(i+1),role})))
 function edit(i,obj){set(people.map((p,j)=>i===j?{...p,...obj}:p))}
 return <><p>Customize names and portraits on this browser.</p><section>{people.map((p,i)=><article key={i}><label className="avatar">{p.pic?<img src={p.pic}/>:p.name.slice(0,1)}<input hidden type="file" accept="image/*" onChange={e=>{let f=e.target.files[0];if(!f)return;let img=new Image();img.onload=()=>{let c=document.createElement('canvas');c.width=c.height=160;let s=Math.min(img.width,img.height);c.getContext('2d').drawImage(img,(img.width-s)/2,(img.height-s)/2,s,s,0,0,160,160);edit(i,{pic:c.toDataURL('image/jpeg')});URL.revokeObjectURL(img.src)};img.src=URL.createObjectURL(f)}}/></label><input aria-label="Name" value={p.name} onChange={e=>edit(i,{name:e.target.value})}/><p>{p.role}</p></article>)}</section></>
}
function App(){
 const [page,P]=state('Search'),[q,Q]=state(''),[term,T]=state(''),[mode,M]=state('Hybrid'),[info,I]=state(),[data,D]=state(),[err,E]=state(''),[topic,A]=state(''),[source,S]=state(''),[k,K]=state(10),[offset,O]=state(0),[hints,H]=state([]),[focus,F]=state(false),[modal,B]=state(''),[doc,L]=state(),[busy,U]=state(false),[saved,V]=memory('saved',[]),[history,R]=memory('history',[])
 const home=page==='Search'&&!term,lib=['Library','Saved'].includes(page),search=page==='Search'&&!home
 function go(p,t='',a=''){P(p);Q(t);T(t);A(a);S('');O(0);B('');F(false);E('');window.scrollTo(0,0)}
 function run(t,m=mode){t=t.trim().slice(0,300);if(!t)return;M(m);go('Search',t);R([t,...history.filter(x=>x!==t)].slice(0,30))}
 const fail=e=>E(e.message)
 effect(()=>{api('info').then(I).catch(fail);const esc=e=>{if(e.key==='Escape')B('')};window.addEventListener('keydown',esc);return()=>window.removeEventListener('keydown',esc)},[])
 effect(()=>{let ok=true;H([]);if(!focus||!q.trim())return;let timer=setTimeout(()=>api('hints',{q}).then(x=>ok&&H(x)).catch(()=>{}),150);return()=>{ok=false;clearTimeout(timer)}},[q,focus])
 effect(()=>{let ok=true;D(null);E('');if(home||page==='Team')return
 const path=lib?'library':search?'search':page==='Index'?'index':'eval'
 let timer=setTimeout(()=>api(path,{q:search?term:q,mode,topic,source,k,page:offset,ids:page==='Saved'?saved.join(',')||'-1':''}).then(x=>ok&&D({...{page},x})).catch(e=>ok&&fail(e)),lib||page==='Index'?140:0)
 return()=>{ok=false;clearTimeout(timer)}
 },[page,term,mode,topic,source,k,offset,info,lib||page==='Index'?q:'',page==='Saved'?saved:null])
 const d=data?.page===page?data.x:null
 async function open(id){try{L(await api('doc/'+id));B('Read')}catch(e){fail(e)}}
 async function upload(files){if(!files.length||busy)return;U(true);E('');try{let body=new FormData();for(let f of files)body.append('files',f);await api('upload',{}, {method:'POST',headers:{'X-Fihris':'local'},body});I(await api('info'));go('Library','','My files')}catch(e){fail(e)}finally{U(false)}}
 function save(r){return <button aria-label="Save document" title="Save document" onClick={()=>V(saved.includes(r.id)?saved.filter(i=>i!==r.id):[r.id,...saved])}><Bookmark fill={saved.includes(r.id)?'#90c7bc':'none'}/></button>}
 function link(r){return <button className="link" onClick={()=>open(r.id)}>{r.title}<ArrowUpRight/></button>}
 function filter(label,value,set,obj){return <select aria-label={label} value={value} onChange={e=>{set(e.target.value);O(0)}}><option value="">All {label}</option>{Object.keys(obj||{}).map(x=><option key={x}>{x}</option>)}</select>}
 const warn=err&&<p role="alert">{err}</p>
 return <><header><div className="row wrap"><button className="brand" onClick={()=>go('Search')}><span><Layers/></span>Fihris<small>v3</small></button>
 <nav>{Object.entries(nav).map(([p,Icon])=><button key={p} className={page===p?'active':''} onClick={()=>go(p)}><Icon/>{p}</button>)}</nav>
 <div className="row"><button title="History" aria-label="History" onClick={()=>B('History')}><History/></button><button title="Saved" aria-label="Saved" onClick={()=>go('Saved')}><Bookmark/></button><button className="primary" onClick={()=>B('Upload')}><Upload/>Upload</button></div></div></header>
 {home&&<Wave/>}
 <main>{page==='Search'?<div className={home?'hero':'compact'}>
 {home&&<><div className="badge"><i/> {num(info?.count)||'…'} documents indexed</div><h1>Search beyond <em>keywords.</em></h1><p>Explore research and technical docs by meaning, keywords, or both.</p></>}
 <form onSubmit={e=>{e.preventDefault();run(q)}}><Search/><input maxLength={300} aria-label="Search" placeholder="Ask a question or search for a topic…" value={q} onChange={e=>Q(e.target.value)} onFocus={()=>F(true)} onBlur={()=>setTimeout(()=>F(false),180)}/>
 {q&&<button type="button" aria-label="Clear" onClick={()=>Q('')}><X/></button>}
 <label><Sparkles/><select aria-label="Search mode" value={mode} onChange={e=>M(e.target.value)}>{modes.map(x=><option key={x}>{x}</option>)}</select></label><button aria-label="Submit search" className="primary"><b>Search</b><ArrowRight/></button>
 {focus&&hints.length>0&&<div className="hints">{hints.map((x,i)=><button key={i} type="button" onClick={()=>run(x)}><Search/>{x}</button>)}</div>}</form>
 {home&&<div className="examples">Try {examples.map(x=><button key={x} onClick={()=>run(x)}>{x}<ArrowUpRight/></button>)}</div>}</div>:<h2>{page==='Index'?'Inverted index':page}</h2>}
 {warn}
 {home&&info&&<><div className="row between"><h2>Explore topics</h2><button className="accent" onClick={()=>go('Library')}>View library <ArrowRight/></button></div><section>{Object.entries(info.topics).map(([name,n],i)=>{
 const Icon=[Code,Brain,Cpu,ChartSpline,Database,Network,Globe,BookOpen,Layers,FileText][i]||FileText
 return <button key={name} className="card" style={{'--c':['#91c8c1','#adb9d8','#d4b5a6','#9ac7b0','#d6c49f','#95bbcf'][i%6]}} onClick={()=>go('Library','',name)}><Icon/><div>{name}<p>{num(n)} documents</p></div><svg viewBox="0 0 100 100">{Array.from({length:19},(_,j)=><ellipse key={j} cx="53" cy="50" rx={20+i%4*4} ry="45" transform={'rotate('+(j*(4+i)+i*30)+' 53 50)'}/>)}</svg></button>
 })}</section><p className="footer">{num(info.terms)} unique terms · Local MiniLM embeddings · 384 dimensions</p></>}
 {(lib||page==='Index')&&<input className="filter" placeholder={lib?'Filter titles…':'Enter a term prefix…'} value={q} onChange={e=>{Q(e.target.value);O(0)}}/>}
 {(lib||search)&&<div className="row filters"><SlidersHorizontal/>{filter('topics',topic,A,info?.topics)}{filter('sources',source,S,info?.sources)}{search&&<select aria-label="Results" value={k} onChange={e=>K(e.target.value)}>{[5,10,20,50,100].map(x=><option value={x} key={x}>Top {x}</option>)}</select>}
 {d&&<a download="fihris.json" href={'data:application/json;charset=utf-8,'+encodeURIComponent(JSON.stringify(d.items,null,2))}><Download/>Export visible</a>}</div>}
 {!home&&page!=='Team'&&!d&&!err&&<p>Loading…</p>}
 {page==='Team'&&<Team/>}
 {d&&page==='Evaluation'&&<Evaluation data={d} run={run}/>}
 {d&&page==='Index'&&<><p>Up to 60 terms by document frequency · First five postings per term</p>{!d.length&&'No terms found.'}{d.map(r=><details key={r.term}><summary>{r.term} · {num(r.df)} documents</summary>{r.docs.map(x=><p key={x.id}>#{x.id} · TF {x.tf} {link(x)}</p>)}</details>)}</>}
 {d&&search&&<>{d.fix&&<button className="accent" onClick={()=>run(d.fix)}>Did you mean “{d.fix}”?</button>}<details><summary>Search pipeline · {mode}</summary><div className="steps">{[term,...(mode==='Semantic'?[]:[d.pipeline.filtered.join(' '),d.pipeline.terms.join(' ')]),...(['Semantic','Hybrid'].includes(mode)?['MiniLM · 384D']:[]),d.pipeline.candidates+' candidates',d.total+' after filters'].map((x,i)=><motion.span initial={{opacity:0,y:6}} animate={{opacity:1,y:0}} transition={{delay:i*.1}} key={i}>{x||'—'} → </motion.span>)}</div><p>Use uppercase AND, OR, NOT and "exact phrases". Boolean expressions constrain results before display.</p></details></>}
 {d&&(search||lib)&&<><p>{num(d.total)} results {search&&'· '+d.ms+' ms'}{!d.total&&' · Try different words or filters.'}</p>
 {d.items.map((r,i)=><article key={r.id}><div className="row between"><small>{search&&'#'+(i+1)+'   ·   '}{r.source} · {r.topic}</small>{save(r)}</div>{link(r)}
 {search&&<><p>{r.snippet}</p>{r.url&&<a href={r.url} target="_blank" rel="noreferrer">{r.url}</a>}<details><summary>Score {fmt(r.score)} · Why this result?</summary>
 {r.semantic!=null&&<p>Embedding cosine {fmt(r.semantic)} {mode==='Hybrid'&&'· 55% cosine + 45% normalized BM25'}</p>}
 {mode!=='Semantic'&&<div className="scroll"><table><thead><tr>{['Term','TF','DF','IDF','TF-IDF','Query weight','BM25'].map(x=><th key={x}>{x}</th>)}</tr></thead><tbody>{r.details.map(t=><tr key={t.term}><td>{t.term}</td><td>{t.tf}</td><td>{t.df}</td>{[t.idf,t.weight,t.query,t.bm25].map((x,j)=><td key={j}>{fmt(x)}</td>)}</tr>)}</tbody></table></div>}</details></>}</article>)}
 {lib&&<div className="row"><button disabled={!offset} onClick={()=>{O(offset-1);window.scrollTo(0,0)}}>Previous</button>{offset+1}<button disabled={(offset+1)*24>=d.total} onClick={()=>{O(offset+1);window.scrollTo(0,0)}}>Next</button></div>}</>}
 </main>
 {modal&&<div className="overlay" onClick={()=>B('')}><div role="dialog" className="dialog" onClick={e=>e.stopPropagation()}><div className="row between"><h2>{modal}</h2><button aria-label="Close" onClick={()=>B('')}><X/></button></div>{warn}
 {modal==='History'&&<>{history.map(x=><p key={x}><button onClick={()=>run(x)}><Clock/>{x}</button></p>)}{history.length?<button className="accent" onClick={()=>R([])}>Clear history</button>:'Your recent searches will appear here.'}</>}
 {modal==='Upload'&&<label className="drop" onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();upload(e.dataTransfer.files)}}><Upload/>{busy?'Indexing documents…':'Drop files here or click to browse'}<p>PDF · DOCX · TXT · JSON<br/>10 MB each · 100 documents per batch<br/>Stored locally on this computer</p><input hidden type="file" disabled={busy} multiple accept=".pdf,.docx,.txt,.json" onChange={e=>upload(e.target.files)}/></label>}
 {modal==='Read'&&<><div className="row between"><h3>{doc.title}</h3>{save(doc)}</div>{doc.url&&<a href={doc.url} target="_blank" rel="noreferrer">Open source ↗</a>}<p className="body">{doc.text}</p><h3>Similar documents</h3>{doc.related.map(x=><p key={x.id}>{link(x)}</p>)}</>}
 </div></div>}</>
}
createRoot(document.getElementById('root')).render(<App/>)
