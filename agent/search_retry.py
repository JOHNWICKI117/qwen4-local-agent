"""Bounded provider fallback without weakening explicit primary-source constraints."""
from functools import lru_cache
import json,re,time
import httpx
import search_mcp as core
import page_reader as pr
from urllib.parse import urlsplit
from urllib.error import URLError
from xml.etree.ElementTree import ParseError
from document_text import CJK

FAIL=(OSError,TimeoutError,ValueError,TypeError,KeyError,ParseError,httpx.HTTPError)
initial_cik=core.sec_cik
initial_filings=core.sec_filings
initial_fact=core.sec_fact

@lru_cache(maxsize=1)
def issuer_list():
    return list(json.loads(pr.download('https://www.sec.gov/files/company_tickers.json').body).values())

def issuer_key(issuer):
    s=issuer.strip().upper() if isinstance(issuer,str) else ''
    if not s or not re.fullmatch(r'[A-Z0-9. &-]{1,72}',s):raise ValueError('Use a public stock ticker or CIK.')
    if s.isdecimal():return initial_cik(s)
    try:
        rows=issuer_list()
        exact=[r for r in rows if r['ticker']==s]
        if not exact and len(s)>=4:
            remove=r'[^A-Z0-9]+(?:CORP(?:ORATION)?|INC|LTD|PLC|CO)\.?$'
            exact=[r for r in rows if re.sub(remove,'',r['title'].upper().strip())==s]
        ids={str(r['cik_str']).zfill(10) for r in exact}
        if len(ids)==1:return ids.pop()
    except FAIL:pass
    return initial_cik(s)

def sec_fact(issuer,tag,period_end):
    # The primary company-concept endpoint can fail or omit historical tags.
    cik=issuer_key(issuer)
    try:
        original=initial_fact(cik,tag,period_end)
        if original['observations']:return original
    except FAIL:
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9]{0,150}',tag):raise ValueError('Expected US-GAAP concept.')
        core.date.fromisoformat(period_end)
        original={'tag':tag,'observations':[]}
    url=f'https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json'
    try:
        batch=json.loads(pr.download(url).body)
        facts=batch['facts']['us-gaap']
        for label in [tag]+[t for t in ['RevenueFromContractWithCustomerExcludingAssessedTax','Revenues','SalesRevenueNet']
                           if tag in {'RevenueFromContractWithCustomerExcludingAssessedTax','Revenues','SalesRevenueNet'} and t!=tag]:
            hits=[]
            for unit,items in facts.get(label,{}).get('units',{}).items():
                for row in items:
                    if row.get('end')!=period_end or row.get('form') not in ('10-K','10-K/A'):continue
                    if row.get('start') and (core.date.fromisoformat(period_end)-core.date.fromisoformat(row['start'])).days<300:continue
                    hits.append(dict(row,unit=unit))
            if hits:
                return dict(issuer=batch['entityName'],tag=label,requested_tag=tag,url=url,observations=hits[:12],
                    evidence='SEC companyfacts fallback. Check definition before using a different tag.')
    except FAIL:pass
    return dict(original,next_step='Check the exact period_end and issuer. Read the annual filing tables, including Exhibit 13 before XBRL.')

def relax(q):
    text=re.sub(r'(?i)\b(?:site|filetype|inurl|intitle):\S+',' ',q)
    text=re.sub(r'["“”(){}《》,，。?!？]+',' ',text)
    text=re.sub(r'请帮我|查找|搜索|帮我|请问|官方网站|原始资料|查询',' ',text)
    for key,value in CJK.items():
        if not key.isascii():text=text.replace(key,' '+value+' ')
    words=list(dict.fromkeys(re.findall(r'[\w.-]+',text)))
    if len(words)>6:words=words[:6]
    result=' '.join(words)
    if result.strip()==q and len(words)>=3:result=' '.join(words[:-1])
    return result.strip()

def filing_hits(query,limit):
    yr=re.search(r'(?:19[9]\d|20\d\d)',query)
    if not yr or not re.search(r'10-?[KQ]|annual report|财报|年报|exhibit|SEC\b',query,re.I):return []
    clean=re.sub(r'(?i)(10-?[kq]|fy\s*|annual report|edgar|exhibit|SEC\b|site:\S+)',' ',query)
    names=re.findall(r'\b[A-Za-z][A-Za-z.-]{1,20}\b',clean)
    rows=issuer_list()
    for token in names[:4]:
        ids={r['cik_str'] for r in rows if token.upper()==r['ticker'] or
             (len(token)>=4 and r['title'].upper().split()[0]==token.upper())}
        if len(ids)!=1:continue
        meta=initial_filings(str(ids.pop()),int(yr[0]),form='10-Q' if re.search('10-?Q',query,re.I) else '10-K')
        return [dict(title=meta['issuer']+' '+f['form']+' '+f['period_end'],url=f['url'],
                     source='SEC EDGAR',snippet='Filing index: '+f['index_url']) for f in meta['filings'][:limit]]
    return []

def search(query,max_results=5,kind='auto',book=None):
    if not isinstance(query,str) or not 1<=len(query.strip())<=400 or type(max_results)!=int or not 1<=max_results<=8:
        raise ValueError('Use a short query and 1–8 results.')
    if book is not None:
        if not isinstance(book,str) or not re.fullmatch(r'[\u3400-\u9fff]{1,40}',book.strip()):raise ValueError('Invalid book.')
        kind='primary'
    q=query.strip()
    alt=relax(q) or q
    methods={'auto':[core.duckduckgo,core.news,core.reference],'news':[core.news,core.duckduckgo],
             'reference':[core.reference,core.duckduckgo],'primary':[core.wikisource]}
    if kind not in methods:raise ValueError('Unknown search kind.')
    engines=methods[kind]
    plan=[]
    if kind=='auto' and re.search(r'10-?[KQ]|annual report|财报|年报|exhibit|SEC\b',q,re.I):plan.append((filing_hits,q))
    plan.extend([(engines[0],q)])
    # Keep restrictions on book/primary searches. Do not claim relaxed snippets prove a fact.
    if kind=='primary':
        if alt!=q:plan.append((core.wikisource,alt))
        elif len(q)>4:plan.append((core.wikisource,q[:max(2,len(q)//2)]))
    else:
        plan.extend((fn,alt) for fn in engines[1:])
        if q!=alt:plan.append((engines[0],alt))
    start=time.monotonic()
    seen=set()
    attempts=[]
    providers=[]
    results=[]
    for fn,term in plan:
        if time.monotonic()-start>21 or len(results)>=max_results:break
        name=fn.__name__
        attempt=dict(provider=name,query=term[:175])
        attempts.append(attempt)
        try:
            rows=fn(term,max_results,book) if fn is core.wikisource else fn(term,max_results)
            before=len(results)
            for row in rows:
                dst=pr.public_url(row['url'])
                if not row.get('title') or dst in seen or len(dst)>1500:continue
                snippet=dict(row,url=dst,title=row['title'][:170],snippet=row.get('snippet','')[:420])
                if sum(len(json.dumps(x,ensure_ascii=False)) for x in results+[snippet])>7000:break
                results.append(snippet)
                seen.add(dst)
                if len(results)>=max_results:break
            attempt['status']='results' if len(results)>before else 'no_matches'
            if len(results)>before:
                providers.append(name)
                break
        except FAIL as exc:attempt['status']='http_'+str(exc.code) if hasattr(exc,'code') else 'unavailable'
    out=dict(evidence='search_snippets_only',providers=providers,attempts=attempts,results=results)
    if not results:out['next_step']='Try a known official URL or SEC ticker with sec_filings. Failed lookups do not prove absence.'
    return out
