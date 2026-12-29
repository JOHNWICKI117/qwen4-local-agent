"""Smoke tests with local, optional SEC fixtures; no external services needed."""
from pathlib import Path
import json
import unittest

from financial_tables import tables


DATA = Path(__file__).with_name('validation')
SAMPLE = """
<div>Income statement</div><p>(In millions, except per share data)</p>
<table>
<tr><th rowspan="2">Item</th><th colspan="3">Year ended</th></tr>
<tr><th>2025</th><th>2024</th><th>2023</th></tr>
<tr><th scope="row">Net<br>sales</th><td>$12,345</td><td></td><td>1,234</td></tr>
<tr><td>Loss</td><td>(2,345)</td><td></td><td>—</td></tr>
</table>
"""


class Statements(unittest.TestCase):
    def test_headers_and_blanks(self):
        group = tables(SAMPLE, '=net sales')['tables'][0]
        self.assertEqual(group['headers'], ['Year ended / 2025', 'Year ended / 2024', 'Year ended / 2023'])
        self.assertEqual(group['unit'], '(In millions, except per share data)')
        self.assertEqual(group['title'], 'Income statement')
        self.assertEqual(group['rows'][0]['values'], ['12,345', '', '1,234'])
        self.assertEqual(tables(SAMPLE, '营收')['total_rows'], 1)
        self.assertEqual(tables(SAMPLE, '2024')['total_rows'], 2)

    def test_split_currency_and_parentheses(self):
        source = """<table><tr><td>Metric</td><td colspan=3>FY2025</td><td colspan=2>FY2024</td></tr>
        <tr><td>Loss</td><td>(</td><td>20</td><td>)</td><td>3.4</td><td>%</td></tr></table>"""
        group = tables(source)['tables'][0]
        self.assertEqual(group['headers'], ['FY2025', 'FY2024'])
        self.assertEqual(group['rows'][0]['values'], ['(20)', '3.4%'])

    def test_year_as_row_label(self):
        source = """<table><tr><th>Year</th><th>Region</th><th>Sales</th></tr>
        <tr><td>2025</td><td rowspan=2>US</td><td>1,000</td></tr>
        <tr><td>2024</td><td>800</td></tr></table>"""
        group = tables(source)['tables'][0]
        self.assertEqual(group['headers'], ['Region', 'Sales'])
        self.assertEqual([r['label'] for r in group['rows']], ['2025', '2024'])
        self.assertEqual([r['values'] for r in group['rows']], [['US', '1,000'], ['US', '800']])

    def test_pages(self):
        source = SAMPLE + SAMPLE
        first = tables(source, limit=2)
        self.assertEqual(first['total_rows'], 4)
        self.assertEqual(first['next_offset'], 2)
        second = tables(source, offset=first['next_offset'])
        self.assertIsNone(second['next_offset'])
        self.assertEqual(second['tables'][0]['table_index'], 1)
        self.assertEqual(tables(source, '=loss', table_index=1)['total_rows'], 1)
        for kw in ({'limit': -1}, {'table_index': True}, {'offset': -10}):
            with self.assertRaises(ValueError):
                tables(source, **kw)

    def test_fixed_width(self):
        source = """Selected data (In thousands)
<TABLE>
<CAPTION>        July 28, 2001    July 29, 2000
<S>                    <C>            <C>
Net sales        $22,293          $ 7,403
Net income       $(1,014)         $ 2,668
</TABLE>"""
        group = tables(source, '=net income')['tables'][0]
        self.assertEqual(group['headers'], ['July 28, 2001', 'July 29, 2000'])
        self.assertEqual(group['rows'][0]['values'], ['(1,014)', '2,668'])

    def test_budget(self):
        source = '<table><tr><th>Item</th><th>2024</th></tr>' + ''.join(
            f'<tr><td>{"row "*145}{n}</td><td>{n}</td></tr>' for n in range(50)) + '</table>'
        offset = 0
        seen = []
        while offset is not None:
            page = tables(source, limit=50, offset=offset)
            self.assertLess(len(json.dumps(page, ensure_ascii=False)), 7200)
            for group in page['tables']:
                seen.extend(int(row['values'][0]) for row in group['rows'])
            offset = page['next_offset']
        self.assertEqual(seen, list(range(50)))

    @unittest.skipUnless((DATA/'nvda.html').exists(), 'Optional SEC annual report fixture')
    def test_nvidia_fy26(self):
        source = (DATA/'nvda.html').read_text(encoding='utf-8')
        expected = {
            'Revenue': ['215,938', '130,497', '60,922'],
            'Gross profit': ['153,463', '97,858', '44,301'],
            'Net cash provided by operating activities': ['102,718', '64,089', '28,090'],
            'Purchases related to property and equipment and intangible assets':
                ['(6,042)', '(3,236)', '(1,069)'],
        }
        result = tables(source, '|'.join('=' + key for key in expected))
        found = {}
        for group in result['tables'][:2]:
            self.assertEqual([s[-4:] for s in group['headers']], ['2026', '2025', '2024'])
            self.assertIn('millions', group['unit'])
            self.assertEqual(group['currency_symbols'], ['$'])
            found.update((r['label'], r['values']) for r in group['rows'])
        self.assertEqual(found, expected)
        first = tables(source, '经营现金流|资本开支', limit=1)['tables'][0]['rows'][0]
        self.assertEqual(first['values'], ['102,718','64,089','28,090'])

    @unittest.skipUnless((DATA/'cisco.html').exists(), 'Optional SEC exhibit fixture')
    def test_cisco_ex13(self):
        source = (DATA/'cisco.html').read_text(encoding='utf-8')
        group = tables(source, '=net sales')['tables'][0]
        self.assertEqual([s[-4:] for s in group['headers']], ['2001','2000','1999','1998','1997'])
        self.assertEqual(group['rows'][0]['values'], ['22,293','18,928','12,173','8,489','6,452'])
        self.assertIn('millions', group['unit'])


if __name__ == '__main__':
    unittest.main()
