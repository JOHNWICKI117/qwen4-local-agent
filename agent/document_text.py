"""Character-addressable full DOM text, independent of article summarisation."""
from functools import lru_cache
from itertools import islice
import re
from lxml import html as lh
import page_reader as pr

# Literal labels. Narrow exact matches come first, variants only on a miss.
ALIASES = {
    'revenue': ['revenues','net sales','total revenue','total revenues','sales revenue'],
    'gross profit': ['gross margin','gross income'],
    'operating cash flow': ['net cash provided by operating activities','cash flows from operating activities',
                             'net cash from operating activities','cash provided by operating activities'],
    'capital expenditures': ['purchases related to property','purchases of property','additions to property',
                             'capital expenditure','payments to acquire property'],
}
CJK = {'营收':'revenue','营业收入':'revenue','收入':'revenue','净销售额':'net sales',
       '毛利润':'gross profit','毛利':'gross profit','经营现金流':'operating cash flow',
       '经营活动现金流':'operating cash flow','现金流量表':'statements of cash flows',
       '利润表':'statements of income','资本开支':'capital expenditures','资本支出':'capital expenditures',
       'capex':'capital expenditures','ocf':'operating cash flow'}

def terms(query, expand=False):
    parts=[pr.clean(s) for s in query.split('|') if s.strip()]
    if not parts or len(parts)>12:raise ValueError('Use 1 to 12 literal phrases separated by |.')
    out=[]
    for part in parts:
        key=CJK.get(part.casefold(),part.casefold())
        out.append(part)
        if expand:
            out.append(key)
            out.extend(ALIASES.get(key,()))
            if key=='net sales':out.extend(['revenue','revenues'])
    return list(dict.fromkeys(out))

def pattern(phrases):
    # Each separator accepts punctuation and spacing but cannot eat letters.
    pieces=[]
    for part in phrases:
        tokens=re.findall(r'\w+',part)
        if not tokens:pieces.append(re.escape(part));continue
        pieces.append(r'[\s|$€%.,()—–:+/&-]{1,32}'.join(re.escape(t) for t in tokens))
    return re.compile('|'.join(pieces),re.I)

def decoded(result):
    raw=result.body
    if not raw or b'\x00' in raw[:512]:raise ValueError('No readable text. For PDF use open_url on the PDF itself.')
    try:return raw.decode('utf-8-sig')
    except UnicodeDecodeError:
        charset=re.search(r'charset\s*=\s*["\x27]?([a-z0-9_-]+)',result.headers.get('content-type','').lower()+' '+raw[:1600].decode('ascii','ignore').lower())
        enc=charset.group(1) if charset else 'cp1252'
        return raw.decode(enc if enc in {'gbk','gb2312','gb18030','big5','shift_jis','iso-8859-1','cp1252'} else 'cp1252','replace')

def plaintext(data):
    # Preserve SGML preformatted filings as-is. Avoid stripping the old fixed-width tables.
    if re.match(r'^\s*<(?:SEC-DOCUMENT|DOCUMENT)>',data,re.I) and '<html' not in data.lower():
        return True
    return not re.search(r'<(?:html|body|article|main|table|div|p|h[1-6]|a|span)(?:\s|>)',data,re.I)

def fulltext(data):
    if plaintext(data):return '',data
    data=re.sub(r'^\s*<\?xml[^>]*\?>','',data,count=1,flags=re.I)
    tree=lh.fromstring(data,parser=lh.HTMLParser(no_network=True,recover=True))
    title=pr.clean(tree.xpath('string(//title[1])'))[:190]
    for node in tree.xpath('//*[self::script or self::style or self::template or self::noscript or self::head or @hidden or @aria-hidden="true" or name()="ix:header" or name()="ix:hidden"]'):
        if node.getparent() is not None:node.drop_tree()
    for node in tree.xpath('//*[@style]'):
        if re.search(r'(?:^|;)\s*(?:display:\s*none|visibility:\s*hidden)\b',node.get('style'),re.I) and node.getparent() is not None:
            node.drop_tree()
    chunks=[]
    for event,el in lh.etree.iterwalk(tree,events=('start','end')):
        tag=el.tag
        if not isinstance(tag,str):
            if event=='end' and el.tail:chunks.append(el.tail)
            continue
        if tag in ('p','div','br','tr','li','h1','h2','h3','h4','h5','h6','section','pre','table','article'):
            chunks.append('\n')
        elif tag in ('td','th') and event=='start':chunks.append(' | ')
        chunk=el.text if event=='start' else el.tail
        if chunk:chunks.append(chunk)
    return title,'\n'.join(s for line in ''.join(chunks).splitlines() if (s:=pr.clean(line)))

def excerpt(text,query='',offset=0,limit=6200,find=False,start=None):
    n=len(text)
    out=dict(total_characters=n)
    if start is not None or not query:
        if find:raise ValueError('view=find requires query. Use view=text with start for absolute positions.')
        a=start if start is not None else offset
        if a>n:raise ValueError(f'Character position exceeds document length {n}.')
        b=min(a+limit,n)
        return dict(out,start=a,end=b,next_offset=b if b<n else None,content=text[a:b])
    for expand in (False,True):
        choices=terms(query,expand)
        if any('\u3400'<=c<='\u9fff' for c in query):
            from opencc import OpenCC
            choices=list(dict.fromkeys(choices+[OpenCC(k).convert(v) for k in ('s2t','t2s') for v in choices if re.search('[\u3400-\u9fff]',v)]))
        rx=pattern(choices)
        if rx.search(text):break
    out.update(query=query,mode='related_terms' if expand else 'literal',match_index=offset)
    if expand:out['alternatives']=choices[:12]
    # Count all matches. Never retain an unbounded hit list, including on a 32 MiB source.
    count=0
    showing=[]
    end=0
    more=None
    for m in rx.finditer(text):
        i=count
        count+=1
        if i<offset or more is not None:continue
        pos=m.start()
        if find:
            if len(showing)>=min(18,max(1,limit//320)):
                more=i
            else:showing.append(dict(index=i,position=pos,context=text[max(0,pos-85):pos+145]))
        elif i==offset:
            a=max(0,pos-min(530,limit//4))
            end=min(n,a+limit)
            out.update(start=a,end=end,position=pos,content=text[a:end])
        elif pos>=end:more=i
    out.update(matches=count,next_offset=more)
    if find:out['hits']=showing
    if not count or offset>=count:
        out.update(content='',note='No match in this range. Try one label, view=tables, or view=attachments. A miss cannot prove absence.')
    return out
