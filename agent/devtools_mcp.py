"""Minimal read-only MCP server. No shell, no installation, no execution of user code."""
import ast,sys,json,re,urllib.request as u
from urllib.error import HTTPError
from collections import Counter

def spec(name,description,fields,required,remote):
    return dict(name=name,description=description,inputSchema=dict(type='object',properties=fields,
           required=required,additionalProperties=False),annotations={'readOnlyHint':True,'openWorldHint':remote,'destructiveHint':False})
TOOLS=[
    spec('pypi_info','Look up a PUBLIC Python package release at pypi.org, without installing anything. '
        'Use exact project name and optional exact version. For missing or unavailable results do not guess.',
        {'project':{'type':'string','maxLength':90},'version':{'type':'string','maxLength':60}},['project'],True),
    spec('syntax_check','Parse a short Python snippet locally to find syntax errors or list declarations. '
        'Never runs code. Success does not prove runtime behavior. Use real newlines in the source.',
        {'source':{'type':'string','maxLength':6000}},['source'],False)]
class NoRedirect(u.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None
def pypi_info(project,version=None):
    if not isinstance(project,str) or not re.fullmatch('[a-zA-Z0-9](?:[a-zA-Z0-9._-]{0,88}[a-zA-Z0-9])?',project):
        raise ValueError('Expected a public project name only')
    if version is not None and (not isinstance(version,str) or not re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9.!+_-]{0,59}',version)):
        raise ValueError('Use an exact release number or omit version')
    name=re.sub(r'[-_.]+','-',project).lower()
    url='https://pypi.org/pypi/'+name+('/'+version if version else '')+'/json'
    try:
        with u.build_opener(NoRedirect()).open(u.Request(url,headers={'Accept':'application/json','User-Agent':'LocalQwenMetadata/1.0'}),timeout=12) as r:
            if r.headers.get_content_type()!='application/json':raise ValueError('Unexpected PyPI response')
            raw=r.read(4*1024*1024+1)
    except HTTPError as e:
        if e.code==404:return dict(status='not_found',http=404,url=url)
        raise ValueError('Registry unavailable, HTTP '+str(e.code)) from e
    except OSError as e:raise ValueError('Registry unavailable, retry later') from e
    if len(raw)>4*1024*1024:raise ValueError('Too large, specify a version')
    data=json.loads(raw)
    v=data['info']
    if re.sub(r'[-_.]+','-',v['name']).lower()!=name:raise ValueError('Unexpected project')
    kinds=Counter(z['packagetype'] for z in data['urls'])
    return dict(status='ok',url=url,name=v['name'],version=v['version'],requires_python=v.get('requires_python'),
                yanked=v.get('yanked'),wheels=kinds['bdist_wheel'],sdists=kinds['sdist'])
def syntax_check(source):
    if not isinstance(source,str) or len(source)>6000:raise ValueError('Expected short Python text')
    try:
        tree=ast.parse(source)
    except SyntaxError as e:
        return dict(parsed=False,line=e.lineno,column=e.offset,error=e.msg[:150],executed=False)
    return dict(parsed=True,executed=False,python=sys.version.split(' ')[0],
                declarations=[node.name for node in tree.body if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef))][:30])
def dispatch(method,params):
    if method=='initialize':
        return dict(protocolVersion=params.get('protocolVersion','2025-06-18'),capabilities={'tools':{}},serverInfo=dict(name='coding-checks',version='1.0'))
    if method=='tools/list':return dict(tools=TOOLS)
    if method=='ping':return {}
    if method!='tools/call':raise NotImplementedError
    try:
        fn={'pypi_info':pypi_info,'syntax_check':syntax_check}[params['name']]
        result=fn(**params.get('arguments',{}))
        return {'content':[dict(type='text',text=json.dumps(result,ensure_ascii=False))]}
    except (KeyError,ValueError,TypeError,OSError,RecursionError) as e:
        return dict(isError=True,content=[dict(type='text',text=str(e)[:200])])
def main():
    for line in sys.stdin:
        try:
            req=json.loads(line)
            if not isinstance(req,dict) or 'id' not in req:continue
            answer={'id':req['id'],'jsonrpc':'2.0'}
            try:answer['result']=dispatch(req['method'],req.get('params') or {})
            except NotImplementedError:answer['error']={'code':-32601,'message':'unknown method'}
            print(json.dumps(answer,ensure_ascii=False),flush=True)
        except (KeyError,ValueError,TypeError):continue
if __name__=='__main__':main()
