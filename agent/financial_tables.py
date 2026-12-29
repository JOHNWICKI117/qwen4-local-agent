"""Read public statement tables without executing scripts or following links.

Header and value positions share the same physical grid, including spanning cells.
Old EDGAR <TABLE><S><C> fixed-width statements need a separate parser.
"""
from __future__ import annotations

import json
import re
from typing import NamedTuple

from lxml import html as lhtml


class Cell(NamedTuple):
    left: int
    right: int       # exclusive
    text: str
    heading: bool = False


_YEAR = re.compile(r'(?<!\d)(?:19|20)\d{2}(?!\d)')
_DATE = re.compile(r'(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z.]*'
                   r'\s+\d{1,2},?\s+)?(?:19|20)\d{2}\b', re.I)
_UNIT = re.compile(r'\b(?:thousands?|millions?|billions?|trillions?|percentages?|USD|EUR|CNY|RMB|GBP)\b'
                   r'|单位|千元|万元|百万元|亿元|万股|% of', re.I)
_SYMBOL = re.compile(r'[$£¥€]')
_NUMBER = re.compile(r'[\s$€£¥(+-]*[−–—-]?\s*(?:\d[\d,.\s]*|\.\d+)\s*[%％]?\s*\)?'
                     r'|(?:-|--|—|–|−|N/?A|N/M)', re.I)
_LEGACY_VALUE = re.compile(r'(?<!\S)(?:[$€£¥]\s*)?(?:\(?[−-]?(?:\d[\d,.]*|\.\d+)%?\)?|--?|—)(?=\s|$)')
_TOKEN = re.compile(r'[\W_]+')
_ALIASES = {
    'revenue': ('revenue', 'net sales', 'net revenues', 'total revenues', 'sales revenue'),
    'gross profit': ('gross profit', 'gross margin'),
    'operating cash flow': ('net cash provided by operating activities',
                            'net cash from operating activities', 'cash flow from operations'),
    'capex': ('capital expenditures', 'purchases of property', 'purchases related to property',
              'additions to property', 'payments to acquire property'),
}
_METRICS = {'营收': 'revenue', '营业收入': 'revenue', '收入': 'revenue', 'revenues': 'revenue',
            '毛利': 'gross profit', '毛利润': 'gross profit', '经营现金流': 'operating cash flow',
            '经营活动现金流': 'operating cash flow', 'cfo': 'operating cash flow',
            '资本开支': 'capex', '资本支出': 'capex', 'capital expenditures': 'capex'}


def _clean(s):
    return ' '.join((s or '').replace('\u200b', '').split())


def _norm(s):
    return _TOKEN.sub(' ', s.casefold()).strip()


def _context(table):
    """Use only immediately adjacent headings and units, never a prior table."""
    lines = []
    node = table
    for _ in range(3):
        parent = node.getparent()
        if parent is None:
            break
        prev = node.getprevious()
        for _ in range(7):
            text = prev.tail if prev is not None else parent.text
            lines.extend(s for s in reversed((text or '')[-350:].splitlines()) if s.strip())
            if prev is None or prev.tag == 'table' or len(lines) >= 3:
                break
            if isinstance(prev.tag, str):
                if prev.find('.//table') is not None:
                    break
                text = _clean(prev.text_content())
                if text:
                    lines.append(text)
            if len(lines) >= 3:
                break
            prev = prev.getprevious()
        if lines or prev is not None:
            break
        node = parent
    return [_clean(s) for s in lines[:3] if len(s.strip()) < 240]


def _span(cell, field):
    raw = cell.get(field, '1').strip()
    n = int(raw) if raw.isascii() and raw.isdigit() and len(raw) < 6 else 1
    return min(1000, max(1, n))


def _grid(rows):
    spans = []
    grid = []
    for number, row in enumerate(rows):
        spans = [(end, cell) for end, cell in spans if end > number]
        cells = [c for end, c in spans]
        occupied = sorted(cells)
        x = 0
        header = row.getparent().tag == 'thead'
        for elem in row.xpath('./th | ./td'):
            while occupied and x >= occupied[0].left:
                x = max(x, occupied.pop(0).right)
            right = x + _span(elem, 'colspan')
            c = Cell(x, right, _clean(elem.text_content()),
                     header or (elem.tag == 'th' and elem.get('scope') != 'row'))
            n = _span(elem, 'rowspan')
            if n > 1:
                spans.append((number + n, c))
            cells.append(c)
            x = right
        nonempty = sorted(c for c in cells if c.text)
        if nonempty:
            grid.append((number, nonempty))
    return grid


def _legacy(text):
    """Preserve column count; do not slide a missing observation under another year."""
    grid = []
    count = 0
    prefix = ''
    for number, line in enumerate(text.expandtabs(8).splitlines()):
        if not line.strip() or not any(c.isalnum() for c in line):
            continue
        dates = _DATE.findall(line)
        if len(dates) >= 2 and not grid:
            count = len(dates)
            grid.append((number, [Cell(i, i+1, d, True) for i, d in enumerate(dates, 1)]))
            continue
        if not count:
            continue
        values = list(_LEGACY_VALUE.finditer(line))
        if not values:
            prefix = _clean(line)[:130]
            continue
        if len(values) < count:
            prefix = ''
            continue
        values = values[-count:]
        label = _clean(prefix + ' ' + line[:values[0].start()]).rstrip('. ')
        prefix = ''
        if not label:
            continue
        cells = [Cell(0, 1, label)]
        cells.extend(Cell(i, i+1, _SYMBOL.sub('', m.group()).strip()) for i, m in enumerate(values, 1))
        grid.append((number, cells))
    return grid


def _is_number(s):
    return bool(_NUMBER.fullmatch(s))


def _head_count(grid):
    for i, (_, cells) in enumerate(grid):
        if all(c.heading for c in cells):
            continue
        dates = [c for c in cells if _YEAR.search(c.text)]
        nums = [c for c in cells if _is_number(c.text)]
        if dates and all(c in dates for c in nums) and (not i or len(dates) > 1 or not nums):
            continue
        if nums:
            return i
        if i and any(c.heading for c in grid[0][1]) and len(cells) >= 2:
            return i
    # No numeric data: retain text columns after the first row of headings.
    return 1 if len(grid) > 1 else 0


def _anchors(rows, numeric, headings):
    """Prefer the narrowest data cell spanning each column (e.g. $ | 123 | ))."""
    ranges = {(c.right-c.left, c.left, c.right) for _, cells in rows for c in cells
              if not numeric or _is_number(c.text)}
    anchors = set()
    for _, left, right in sorted(ranges):
        if not any(left <= x < right for x in anchors):
            anchors.add(right-1)
        if len(anchors) > 128:
            break
    # Distinguish the stub (row label) from a year/value column. Header-only
    # years with no observations still need a blank in each row.
    first = min((cells[0] for _, cells in rows), key=lambda c: (c.left, c.right))
    year_label = any(c.left == first.left and _norm(c.text) in
                     {'year', 'fiscal year', 'fy', 'date', '年份', '年度'} for c in headings)
    label = not _is_number(first.text) or year_label
    if len(anchors) > 1 and label:
        anchors = {x for x in anchors if x >= first.right}
    for c in sorted(headings, key=lambda c: c.right-c.left):
        if len(anchors) >= 128:
            break
        if label and c.left < first.right:
            continue
        if not any(c.left <= x < c.right for x in anchors):
            anchors.add(c.right-1)
    return sorted(anchors)


def _join(cells):
    return ' / '.join(dict.fromkeys(c.text for c in cells if c.text.strip()))


def _cell_value(cells, x):
    for i, c in enumerate(cells):
        if c.left <= x < c.right:
            value = _SYMBOL.sub('', c.text).strip() if _is_number(c.text) else c.text
            if i and cells[i-1].text == '(' and not value.startswith('('):
                value = '(' + value
            if i+1 < len(cells) and cells[i+1].text in {')', '%', '％'}:
                suffix = cells[i+1].text
                if not value.endswith(suffix):
                    value += suffix
            return value
    return ''


def _parse(table, index):
    trs = table.xpath('./tr|./thead/tr|./tbody/tr|./tfoot/tr')
    context = _context(table)
    grid = _grid(trs) if trs else _legacy(table.text_content())
    if not grid:
        return None
    n = _head_count(grid)
    body = grid[n:]
    if not body:
        return None
    numeric = any(_is_number(c.text) for _, cells in body for c in cells)
    caption = table.find('caption')
    title = _clean(caption.text_content()) if trs and caption is not None else ''
    inside = [_join(cells) for _, cells in grid[:n] if len(cells) == 1]
    unit = next((s for s in [*inside, *context] if _UNIT.search(s)), '')
    title = title or next((s for s in context if s != unit and not s.isdigit()), '')
    unit = unit or (title if _UNIT.search(title) else '')
    headings = [c for _, cells in grid[:n] for c in cells if c.text != unit]
    anchors = _anchors(body, numeric, headings)
    if not anchors:
        return None
    keys = [_join(c for c in headings if c.left <= x < c.right) or f'col {i}'
            for i, x in enumerate(anchors, 1)]
    info = dict(table_index=index, title=title[:200], unit=unit[:180],
                headers=keys, label_header=_join(c for c in headings if c.right <= anchors[0]),
                format='html' if trs else 'edgar_fixed_width')
    symbols = sorted(set(_SYMBOL.findall(table.text_content())))
    if symbols:
        info['currency_symbols'] = symbols
    data = []
    for number, cells in body:
        label = _join(c for c in cells if c.right <= anchors[0] and c.text not in {'(', ')', '$', '€', '£', '¥'})
        values = [_cell_value(cells, x) for x in anchors]
        if label or any(values):
            data.append(dict(row=number, label=label, values=values))
    return info, data


def _terms(query):
    terms, exact = set(), set()
    for token in re.split(r'[|;；、]', query):
        if token.strip().startswith("="):
            term = _norm(token)
            if term:
                exact.add(term)
            continue
        token = _norm(token)
        if token:
            terms.add(token)
            terms.update(_ALIASES.get(_METRICS.get(token, token), ()))
    return terms, exact


def _matched(info, rows, filters):
    terms, exact = filters
    header = _norm(' '.join([info['title'], info['unit'], info['label_header'], *info['headers']]))
    all_rows = not (terms or exact) or any(t in header for t in terms)
    score = 0
    selected = []
    for row in rows:
        label = _norm(row['label'])
        text = label + ' ' + _norm(' '.join(row['values']))
        hit = label in exact or any(t in text for t in terms)
        if hit or all_rows:
            selected.append(row)
            if hit and any(row['values']):
                score = max(score, 4 if label in terms or label in exact else 1)
    # Show observations before section headings that merely mention a metric.
    if score and not all_rows:
        selected.sort(key=lambda row: not any(row['values']))
    if score:
        score += min(5, len(set(_YEAR.findall(' '.join(info['headers'])))))
        if '%' in str(selected) or 'percent' in info['unit'].casefold():
            score -= 3
        if re.search(r'Consolidated Statements|Selected Financial Data', info['title'], re.I):
            score += 10
    return score, selected


def _bounded(info, row):
    """Avoid splitting JSON across MCP messages, even for an exceptionally wide table."""
    def clip(s, n):
        return s if len(s) <= n else s[:n-1] + '…'
    columns = len(info['headers'])
    width = min(240, 2100 // max(1, columns))
    meta = dict(info, headers=[clip(s, width) for s in info['headers']],
                label_header=clip(info['label_header'], 160))
    record = dict(row, label=clip(row['label'], 500), values=[clip(s, width) for s in row['values']])
    if info != meta or row != record:
        meta['truncated_cell'] = True
    return meta, record


def tables(html: str, query: str = '', table_index: int | None = None,
           offset: int = 0, limit: int = 20) -> dict:
    """Zero-based indices. Search across all tables before paginating matching rows."""
    if not isinstance(html, str) or not isinstance(query, str) or len(query) > 500:
        raise ValueError('Expected HTML and a query of up to 500 characters.')
    if any(type(v) is not int or v < 0 for v in (offset, limit)) or not 1 <= limit <= 50:
        raise ValueError('Expected offset >= 0 and 1 <= limit <= 50.')
    if table_index is not None and (type(table_index) is not int or table_index < 0):
        raise ValueError('Expected a zero-based table_index.')
    parser = lhtml.HTMLParser(encoding='utf-8', no_network=True, recover=True)
    doc = lhtml.document_fromstring((html or '<html></html>').encode('utf-8'), parser=parser)
    for node in doc.xpath('//script|//style|//noscript|//template'):
        node.drop_tree()
    for br in doc.xpath('//br'):
        br.tail = '\n' + (br.tail or '')
    found = doc.xpath('//table')
    terms = _terms(query)
    matches = []
    for i, table in enumerate(found):
        if table_index is not None and i != table_index:
            continue
        parsed = _parse(table, i)
        if parsed is None:
            continue
        info, rows = parsed
        score, selected = _matched(info, rows, terms)
        if selected:
            matches.append((score, info, selected))
    matches.sort(key=lambda t: -t[0])
    count = sum(len(rows) for _, _, rows in matches)
    result = dict(table_count=len(found), matched_tables=len(matches), total_rows=count,
                  offset=offset, next_offset=None, tables=[])
    emitted = 0
    seen = 0
    for _, info, rows in matches:
        group = None
        for row in rows:
            seen += 1
            if seen <= offset:
                continue
            meta, record = _bounded(info, row)
            if group is None:
                group = dict(meta, rows=[])
                result['tables'].append(group)
            if meta.get('truncated_cell'):
                group['truncated_cell'] = True
            group['rows'].append(record)
            if len(json.dumps(result, ensure_ascii=False)) > 6950 and emitted:
                group['rows'].pop()
                if not group['rows']:
                    result['tables'].pop()
                result['next_offset'] = offset + emitted
                return result
            emitted += 1
            if emitted == limit:
                result['next_offset'] = offset + emitted if offset+emitted < count else None
                return result
    if not count:
        result['note'] = 'No matching structured rows. Try a short row label or search the full text.'
    return result
