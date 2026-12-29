"""Offline end-to-end evaluation of table parsing, MCP serialization and paging."""
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import public_reader as reader


class Reader(unittest.TestCase):
    def test_large_table(self):
        # Every row must cross the parser, provider and serialized MCP envelope.
        doc = '<p>Income statement</p><p>(In millions)</p><table>'
        doc += '<tr><th>Line</th><th>2026</th><th>2025</th><th>2024</th></tr>'
        doc += ''.join('<tr><td>Revenue item %d %s</td><td>%d</td><td>(%d)</td><td>%d</td></tr>' %
                       (i,'A'*90,3000+i,2000+i,1000+i) for i in range(121))
        doc += '</table>'
        url = 'https://example.org/statement'
        visited=set()
        offset=0
        rows=[]
        def fixture(offset=0):
            return dict(reader._table(doc, 'Revenue', None, offset, 50),url=url)
        with patch.object(reader,'read_page',fixture):
            while offset is not None:
                self.assertNotIn(offset,visited)
                visited.add(offset)
                reply=reader.dispatch('tools/call',dict(name='open_url',arguments={'offset':offset}))
                self.assertFalse(reply.get('isError'))
                text=reply['content'][0]['text']
                self.assertLessEqual(len(text),9300)
                page=json.loads(text)
                self.assertEqual(page['url'],url)
                self.assertEqual(page['offset'],offset)
                for t in page['tables']:
                    self.assertIn('million', t['unit'].lower())
                    for r in t['rows']:
                        rows.append(r)
                offset=page.get('next_offset')
                if offset is not None:
                    self.assertEqual(offset,len(rows))
        self.assertEqual(len(rows),121)
        self.assertGreater(len(visited),3)
        for i,row in enumerate(rows):
            self.assertTrue(row['label'].startswith(f'Revenue item {i} '))
            self.assertIn(f'({2000+i})',str(row))
            self.assertIn(str(3000+i),str(row))
            self.assertIn(str(1000+i),str(row))

    def test_optional_dependency_missing(self):
        with patch.object(reader, 'read_page', side_effect=ImportError('pymupdf')):
            reply = reader.dispatch('tools/call', dict(name='open_url', arguments={}))
        self.assertTrue(reply['isError'])
        self.assertIn('dependency', reply['content'][0]['text'])

    def test_truncated_error(self):
        source=dict(url='https://example.org/page',report=dict(url='https://example.org/ix',
            tables=[dict(headers=['Year','2026'],rows=[dict(label='x'*30000,values=['2'])])]))
        view=reader.compact(source)
        self.assertTrue(view['truncated'])
        self.assertNotIn('next_offset',view)
        self.assertLess(len(str(view)),9300)

if __name__=='__main__':
    unittest.main()
