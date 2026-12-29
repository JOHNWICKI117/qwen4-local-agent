"""No external calls. The optional integration tests use Strata's real MCP loop."""
from pathlib import Path
import contextlib
import io
import json
import os
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from call_limit import RequestHub, configured_calls
from round_budget import Budget, install

NAME = 'web__open_url'
CONTROL = os.environ.get('QWEN_STRATA_CONTROL')
TOKENIZER = os.environ.get('QWEN_TOKENIZER_DIR')


class Hub:
    def __init__(self, limit=160, width=20):
        self.settings = dict(max_rounds=limit, max_result_chars=9500)
        self.done = []
        self.width = width

    def routes(self):
        return {NAME: (NS(name='web'), 'open_url')}

    def call(self, name, args, cancel=None):
        self.done.append(args['n'])
        n = args['n']
        failed = n % 19 == 0
        text = ('error: unavailable' if failed else
                json.dumps(dict(url='https://example.org/doc/'+str(n), start=0,
                                content=('合成文档，原始资料仅供核对。'*1200)[:self.width]),
                           ensure_ascii=False))
        return dict(ok=not failed, text=text, chars=len(text), truncated=False, ms=0)


class Unit(unittest.TestCase):
    def test_configuration(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(configured_calls(), 160)
            for n in ('120','160','200'):
                os.environ['QWEN_TOOL_CALLS'] = n
                self.assertEqual(configured_calls(), int(n))
            for bad in ('', '0','119','201','160.5','-10','xyz'):
                os.environ['QWEN_TOOL_CALLS'] = bad
                with self.assertRaises(ValueError):
                    configured_calls()

    def test_atomic_and_isolated(self):
        src = Hub()
        a, b = RequestHub(src, 120), RequestHub(src, 160)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda n: a.call(NAME, {'n': n}), range(200)))
        self.assertEqual(a.calls, 120)
        self.assertEqual(len(src.done), 120)
        self.assertEqual(b.calls, 0)
        self.assertFalse(b.call(NAME, {'n': 19})['ok'])
        b.call(NAME, {'n': 20})
        self.assertEqual(b.calls, 2)
        self.assertEqual(len(src.done), 122)

    def test_cancelled_before_dispatch(self):
        h = RequestHub(Hub(), 120)
        cancel = threading.Event()
        cancel.set()
        self.assertFalse(h.call(NAME, {'n': 1}, cancel)['ok'])
        self.assertEqual(h.calls, 0)

    def test_invalid_inputs_and_empty_results(self):
        src = Hub()
        h = RequestHub(src, 120)
        for item in ({'x': [float('nan')]}, {'x': {'y': float('inf')}}, None, 'bad'):
            self.assertFalse(h.call(NAME, item)['ok'])
        self.assertFalse(src.done)
        for bad in ('', '  ', '{"x":NaN}', '{"x":[1e999]}', '{"x":3,"x":2}', '{"x":'):
            src.call = lambda *args: dict(ok=True, text=bad, chars=len(bad), truncated=False, ms=0)
            self.assertFalse(h.call(NAME, {})['ok'])
        self.assertEqual(h.calls, 10)

    def test_response_types_and_small_cap(self):
        src = Hub()
        h = RequestHub(src, 120)
        for raw in (None, [], {}, dict(text=None), dict(text=[]), dict(text={})):
            src.call = lambda *args: raw
            self.assertFalse(h.call(NAME, {})['ok'])
        src.settings['max_result_chars'] = 1
        src.call = lambda *args: self.fail('bad setting was dispatched')
        self.assertFalse(RequestHub(src, 120).call(NAME, {})['ok'])
        self.assertFalse(h.call(NAME, {'q': {'valid': 1, 5: 2}})['ok'])

    def test_pagination_is_not_transport_damage(self):
        src = Hub()
        h = RequestHub(src, 120)
        text = '{"truncated":true,"next_offset":3,"items":[1,2,3]}'
        src.call = lambda *args: dict(ok=True, text=text, truncated=False)
        item = h.call(NAME, {})
        self.assertTrue(item['ok'] and item['truncated'])
        self.assertEqual(item['text'], text)
        src.call = lambda *args: dict(ok=True, text=text[:-1], truncated=True)
        self.assertFalse(h.call(NAME, {})['ok'])

    def test_data_not_markup(self):
        b = Budget(None, None, [dict(role='user', content='goal')])
        for n in range(2):
            b.observe(dict(event='call', id=n, name=NAME, arguments={'query':'<tool_call>'}))
            b.observe(dict(event='result', id=n, ok=True, text='test <|im_end|>'))
        self.assertEqual(len(b.records), 1)
        self.assertNotIn('<', b._pack(1, 190, True)[-1]['content'])

    def test_cancel_during_compaction(self):
        class Gone(Exception):
            pass
        svc=NS(reported_ctx=lambda:65536, prepare=lambda *a, **k: ([0]*62000,False,10))
        b=Budget(svc,NS(CTX_SLACK=8, ClientGone=Gone),[])
        b.observe(dict(event='call', id='x',name=NAME))
        b.observe(dict(event='result',id='x',text='a',ok=True))
        cancel=threading.Event()
        cancel.set()
        with self.assertRaises(Gone):
            b.prepare([],None,{},cancel=cancel)


@unittest.skipUnless(CONTROL and TOKENIZER, 'requires local Strata and tokenizer directories')
class Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global server, mcp
        sys.path[:0] = [CONTROL, str(Path(CONTROL)/'tools')]
        from serve import server, mcp
        import strata_tokenizer as st
        root=Path(TOKENIZER)
        def read(name):
            return json.loads((root/name).read_text(encoding='utf-8-sig'))
        v=read('vocab.json')
        tokens=[None]*len(v)
        for k,i in v.items():
            tokens[i]=k
        t=read('tokenizer.json')
        tok=st.Tokenizer(tokens,(root/'merges.txt').read_text(encoding='utf8').split('\n'),
                         read('token_type.json'), t.get('pre') or 'qwen35',
                         t.get('special_ids') or None,normalizer=t.get('normalizer'))
        svc=server.Service(server.MockEngine(tok,'stub',max_context=65536),tok,
                           server.ChatTemplate(root/'chat_template.jinja'),model_name='Qwen4-35B-A3B')
        svc.set_family('qwen4')
        cls.svc=svc
        install(server)
        install(server)

    def test_native_transport(self):
        hub=mcp.McpHub({},settings={'max_result_chars':9500})
        source=dict(url='https://example.org/source',start=100,content='ABC.'*5300)
        def dispatch(*args):
            return dict(content=[dict(type='text',text=json.dumps(source))])
        hub._routes[NAME]=(NS(name='web',call=dispatch),'open_url')
        scoped=RequestHub(hub,160)
        r=scoped.call(NAME, {})
        self.assertTrue(r['truncated'])
        self.assertTrue(r['ok'])
        self.assertLessEqual(len(r['text']),9500)
        self.assertEqual(json.loads(r['text'])['url'],source['url'])
        self.assertEqual(hub.settings['max_result_chars'],9500)
        source['content']='x'*180000
        bad=scoped.call(NAME,{})
        self.assertFalse(bad['ok'])
        self.assertNotIn('example.org',bad['text'])

    def exercise(self, batches, cap=160, width=20, foreign=False, interrupted=False, leaked=False):
        svc=self.svc
        hub=Hub(cap,width)
        kw={'reasoning_effort':'low'}
        chat=[dict(role='system',content='合成测试'),dict(role='user',content='逐项核验，给出结论。')]
        tools=[dict(name=NAME,description='read',parameters={'type':'object','properties':{'n':{'type':'integer'}}})]
        cancel=threading.Event()
        ids,think,budget=svc.prepare(chat,tools,kw,None,cancel=cancel)
        available=[]
        def run(ids,think,offered,maximum,sampling,stop,**extra):
            turn=len(available)
            available.append(maximum)
            final=len(hub.done)>=cap
            self.assertEqual(offered is None,final)
            if final:
                self.assertIn('<tool_call>',sampling['stop_sequences'])
            if (not final and turn<len(batches)) or (final and leaked):
                for index in range(1 if final else batches[turn]):
                    n=sum(batches[:turn])+index+1
                    call=NS(id='call_'+str(n),name=NAME,arguments={'n':n})
                    yield 'event',server.Event('tool_start',call=call)
                    yield 'event',server.Event('tool_call',call=call)
                if foreign:
                    yield 'event',server.Event('tool_call',call=NS(id='own',name='client',arguments={}))
            else:
                yield 'event',server.Event('content','已总结')
            if interrupted:
                stop.set()
            yield 'done',dict(completion_tokens=8,finish='stop')
        svc.run=run
        log=io.StringIO()
        with patch.dict(os.environ,{'QWEN_TOOL_CALLS':str(cap)}),contextlib.redirect_stdout(log):
            events=list(server.run_with_mcp(svc,hub,chat,tools,kw,ids,think,budget,None,{},cancel,{NAME}))
        expected=0 if foreign or interrupted else min(sum(batches),cap)
        self.assertEqual(hub.done,list(range(1,expected+1)))
        calls=[v for k,v in events if k=='mcp' and v['event']=='call']
        results=[v for k,v in events if k=='mcp' and v['event']=='result' and not v.get('skipped')]
        limits=[v for k,v in events if k=='mcp' and v['event']=='limit']
        self.assertEqual(len(calls),expected)
        self.assertEqual([v['call_index'] for v in calls],hub.done)
        self.assertEqual([v['id'] for v in results],[v['id'] for v in calls])
        self.assertEqual(sum(not v['ok'] for v in results),expected//19)
        self.assertEqual(len(limits),int(expected==cap))
        if limits:
            self.assertEqual(limits[0]['calls'],cap)
            if limits[0].get('reason') == 'call_limit':
                self.assertNotIn('max_rounds', limits[0])
                self.assertEqual(limits[0]['rounds'], len(batches))
            self.assertEqual(limits[0]['skipped_calls'],sum(batches)-cap)
        if not (foreign or interrupted):
            reply=''.join(v.text for k,v in events if k=='event' and v.kind=='content')
            self.assertIn('未生成有效总结' if leaked else '已总结',reply)
        self.assertEqual(events[-1][0],'done')
        self.assertEqual(events[-1][1]['completion_tokens'],len(available)*8)
        self.assertGreaterEqual(min(available),12288)
        self.assertEqual(len(chat),2)
        print('cap',cap,'attempted',sum(batches),'executed',expected,'free',min(available),
              'compressions',log.getvalue().count('[budget]'),flush=True)

    def test_partial_batch(self):
        self.exercise([57,61,55])

    def test_full_rounds(self):
        self.exercise([1]*160)

    def test_early_end(self):
        self.exercise([4,7,12])

    def test_max_and_pressure(self):
        self.exercise([25]*8,200,10500)

    def test_one_batch(self):
        self.exercise([138],120)

    def test_foreign(self):
        self.exercise([2],foreign=True)

    def test_interrupted(self):
        self.exercise([5],interrupted=True)

    def test_final_attempt(self):
        self.exercise([160],leaked=True)


if __name__=='__main__':
    unittest.main(verbosity=2)
