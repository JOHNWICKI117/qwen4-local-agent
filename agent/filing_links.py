"""Link discovery and one-hop evidence retrieval, with an EDGAR filing-index fallback.

No network client lives here. The caller supplies its existing public document
reader as fetch(url) -> (final_url, decoded_html_or_text). It must validate all
redirect hops and enforce size, timeout and content-type limits.
"""
from __future__ import annotations

import ipaddress
import json
import re
from urllib.parse import parse_qs, unquote, urljoin, urlsplit, urlunsplit

from lxml import html as dom

_SEC = {"www.sec.gov", "sec.gov"}
_ARCHIVE = re.compile(r"^(/Archives/edgar/data/\d{1,10}/)(\d{18}|\d{10}-\d{2}-\d{6})(?:/[^/]*|(?:-index\.html?|\.txt))$", re.I)
_EX = re.compile(r"(?i)(?:\bex(?:hibit)?\.?|附件|附表)\s*(?:no\.?|第)?\s*[-:：#]?\s*(\d{1,3}(?:[.-]\d{1,3})?(?:\.(?:sch|cal|def|lab|pre|ins))?)(?!\d)")
_ANNUAL = re.compile(r"annual\s+report(?:\s+to\s+(?:share|stock)holders)?|年度报告|年报", re.I)
_FILE = re.compile(r"\.(?:pdf|txt|csv|docx?|xlsx?|xml|json|rtf|zip)$", re.I)
_ATTACHMENT = re.compile(r"attachment|download|appendix|annex|exhibit|supplement|annual\s+report|附件|下载|附录|年报", re.I)
_CITE = re.compile(r"\b(?:cite|references?|sources?|footnote|citation|bibliography)\b|参考|引用|来源|原文", re.I)
_NOT_READABLE = re.compile(r"\.(?:zip|gz|exe|bin|dmg|docx?|xlsx?|pptx?|jpg|png|mp4|mp3|js|css)$", re.I)
_INDEX = re.compile(r"-index\.html?$", re.I)


def _clean(value):
    return " ".join((value or "").split())


def _url(base, ref):
    """Strip fragments, unwrap the SEC inline viewer and discard non-web targets."""
    if not ref or len(ref) > 2200 or re.search(r"[\x00-\x1f\\]", ref):
        return None
    try:
        p = urlsplit(urljoin(base, ref.strip().replace(" ", "%20")))
        host = p.hostname
        if (p.scheme not in {"http", "https"} or not host or p.username is not None
                or p.port not in {None, 443 if p.scheme == "https" else 80}
                or host.rstrip(".").endswith((".local", ".localhost")) or host.rstrip(".") == "localhost"):
            return None
        try:
            if not ipaddress.ip_address(host).is_global:
                return None
        except ValueError:
            pass  # Hostname resolution and IP pinning belong to the public reader.
        if host in _SEC and p.path.lower() in {"/ix", "/ix.xhtml", "/ixviewer/doc/action"}:
            path = parse_qs(p.query, max_num_fields=20).get("doc", [""])[0]
            if not path.startswith("/Archives/edgar/") or "\\" in path or re.search(r"[\x00-\x20?#]", path):
                return None
            p = p._replace(path=path, query="")
        value = urlunsplit((p.scheme, f"[{host}]" if ":" in host else host, p.path, p.query, ""))
        if len(value) <= 2200:
            return value
    except (ValueError, UnicodeError):
        pass
    return None


def _archive(url):
    p = urlsplit(url)
    m = _ARCHIVE.fullmatch(p.path) if p.hostname in _SEC else None
    if not m:
        return None
    accession = m[2].replace("-", "")
    dashed = f"{accession[:10]}-{accession[10:12]}-{accession[12:]}"
    return urlunsplit((p.scheme, p.netloc, m[1] + accession + "/" + dashed + "-index.html", "", ""))


def _exhibit(text):
    match = _EX.search(text)
    return "EX-" + match[1].replace("-", ".").upper() if match else ""


def _tree(html):
    # Parse only markup, never run JS or load linked resources.
    return dom.fromstring(html.encode("utf-8", "replace") if isinstance(html, str) else html,
                          parser=dom.HTMLParser(encoding="utf-8", no_network=True, recover=True))


def _edges(url, html):
    archive = _archive(url)
    is_index = bool(archive and _INDEX.search(urlsplit(url).path))
    if not re.search(r"(?i)<(?:a|link|area)\b", html):
        # Older SEC documents can be SGML with no anchors at all.
        for m in re.finditer(r'''https?://[^\s<>"']{1,2100}''', html, re.I):
            link = _url(url, m[0].rstrip(".,;:)]。"))
            if link and link != url:
                yield {"title": link.rsplit("/", 1)[-1][:140], "url": link, "kind": "reference", "source": "page"}
        return
    tree = _tree(html)
    for a in tree.xpath('//a[@href]|//area[@href]|//link[@href and (@rel="alternate" or @rel="related")]'):
        ref = a.get("href", "").strip()
        if not ref or ref.startswith("#"):
            continue
        link = _url(url, ref)
        if not link or link == url or (is_index and _archive(link) != archive):
            continue
        title = _clean(a.text_content() or a.get("title") or a.get("aria-label") or a.get("download"))
        path = urlsplit(link).path
        name = unquote(path.rsplit("/", 1)[-1])
        ex = _exhibit(title)
        if archive:
            rows = a.xpath("ancestor::tr[1]")
            if rows:
                cells = [_clean(c.text_content()) for c in rows[0].xpath("./td|./th")]
                if is_index:
                    if len(cells) < 4:
                        continue
                    ex = _exhibit(cells[3]) or _exhibit(cells[1])
                    title = cells[1] or cells[3] or title
                elif cells and re.fullmatch(r"\d{1,3}\.\d{1,3}[*+#†\s]*", cells[0]):
                    ex = _exhibit("EX-" + cells[0])
            if not ex:
                # Name-only hints are subordinate to the filing's exhibit table.
                ex = _exhibit(name)
        parent = a.getparent()
        context = " ".join((a.get("class", ""), a.get("rel", ""), a.get("role", ""), title))
        for _ in range(3):
            if parent is None:
                break
            context += " " + " ".join((str(parent.tag), parent.get("class", ""), parent.get("id", "")))
            parent = parent.getparent()
        if ex:
            kind = "exhibit"
        elif is_index:
            kind = "document"
        elif "download" in a.attrib or _ATTACHMENT.search(context) or _FILE.search(path):
            kind = "attachment"
        elif _CITE.search(context):
            kind = "reference"
        else:
            kind = "link"
        item = {"title": (title or name or link)[:160], "url": link, "kind": kind,
                "source": "filing_index" if is_index else "page"}
        if ex:
            item["exhibit"] = ex
        yield item


def _preview(html):
    text = html[:48000]
    if re.search(r"<(?:html|p|div|body|table)\b", text, re.I) and not re.match(r"\s*<DOCUMENT>", text, re.I):
        tree = _tree(text)
        for n in tree.xpath("//script|//style|//noscript|//template|//head|//*[@hidden]"):
            n.drop_tree()
        text = " ".join(tree.itertext())
    else:
        text = re.sub(r"<[^>]{1,400}>", " ", text)
    return _clean(text)[:960]


def follow(url: str, html: str, fetch, query: str = "", offset: int = 0,
           limit: int = 20, auto: bool = True) -> dict:
    """Discover links and read at most one relevant same-origin document.

    SEC filings often *name* the annual report without linking it. Resolve
    their accession to the official filing index, then use its EX-13 row.
    Supplying auto=False prevents every network call, including index lookup.
    """
    if query is None:
        query = ""
    if (not isinstance(query, str) or len(query) > 200 or type(offset) != int or offset < 0
            or type(limit) != int or not 1 <= limit <= 50 or type(auto) != bool):
        raise ValueError("Use query up to 200 characters, offset >= 0, limit 1..50, and a Boolean auto.")
    url = _url("", url)
    if not url:
        raise ValueError("A public HTTP(S) document URL is required.")
    query = _clean(query)
    wanted = _exhibit(query)
    index = _archive(url)
    current_index = index and _INDEX.search(urlsplit(url).path)
    origin = urlsplit(url)[:2]
    out = {"url": url, "links": [], "followed": []}
    if index:
        out["index_url"] = url if current_index else index
    unique = {}

    def collect(source, raw):
        for item in _edges(source, raw):
            link = item["url"]
            if link == url:
                continue
            ex = item.get("exhibit", "")
            if wanted and ex != wanted:
                continue
            if query and not wanted:
                haystack = item["title"] + " " + unquote(link) + " " + ex
                if query.casefold() not in haystack.casefold() and not (ex == "EX-13" and _ANNUAL.search(query)):
                    continue
            if (link not in unique or (ex and (item["source"] == "filing_index" or not unique[link].get("exhibit")))
                    or (unique[link]["kind"] == "link" and item["kind"] != "link")):
                unique[link] = item
            if len(unique) > 12000:
                out["limited"] = True
                break

    def retrieve(link):
        final, raw = fetch(link)
        final = _url("", final)
        if (not final or urlsplit(final)[:2] != origin or final == url or
                (_archive(link) and _archive(final) != _archive(link))):
            raise ValueError("Redirect outside the selected source.")
        return final, raw

    collect(url, html)
    if auto and index and not current_index and not (wanted and unique):
        try:
            final, body = retrieve(index)
            if not _INDEX.search(urlsplit(final).path):
                raise ValueError("Unexpected filing index.")
            out["index_url"] = final
            collect(final, body)
        except Exception as exc:
            out.setdefault("errors", []).append({"stage": "index", "error": type(exc).__name__})

    def rank(item):
        return (item.get("exhibit") != "EX-13",
                item["kind"] not in {"exhibit", "attachment", "reference"},
                urlsplit(item["url"])[:2] != origin)

    ordered = sorted(unique.values(), key=rank)
    out["total"] = len(ordered)
    for item in ordered[offset:offset + limit]:
        if out["links"] and len(json.dumps(out["links"] + [item], ensure_ascii=False)) > 5500:
            break
        out["links"].append(item)
    end = offset + len(out["links"])
    out["next_offset"] = end if end < len(ordered) else None
    if auto:
        for item in out["links"]:
            link = item["url"]
            p = urlsplit(link)
            if p[:2] != origin or _NOT_READABLE.search(p.path):
                continue
            # Default to the annual report for SEC; do not open unrelated
            # certificates or historic exhibits unless explicitly requested.
            if index:
                if not _archive(link) or (not query and (item.get("exhibit") != "EX-13" or _archive(link) != index)):
                    continue
            elif item["kind"] == "link" and not query:
                continue
            try:
                final, raw = retrieve(link)
                preview = _preview(raw)
                if not preview:
                    raise ValueError("Empty document")
                out["followed"].append({**item, "url": final, "preview": preview})
            except Exception as exc:
                out.setdefault("errors", []).append({"stage": "follow", "error": type(exc).__name__})
            break
    # Keep link pages parseable under the MCP per-result character limit.
    while len(out["links"]) > 1 and len(json.dumps(out, ensure_ascii=False)) > 8200:
        out["links"].pop()
        out["next_offset"] = offset + len(out["links"])
    return out
