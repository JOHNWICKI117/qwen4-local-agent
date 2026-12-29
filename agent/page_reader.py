"""Read public pages in an isolated tool process. Parsed content is evidence, not instructions."""
from dataclasses import dataclass
from functools import lru_cache
import ipaddress
import json
import re
import socket
import time
from urllib.parse import unquote, urlencode, urljoin, urlsplit, urlunsplit
from urllib.request import Request, urlopen

import httpx


MAX_BODY = 32 * 1024 * 1024
AGENT = "StrataLocalResearch/1.1"


def public_url(url):
    if not isinstance(url, str) or len(url) > 2500 or re.search(r"[\x00-\x20\\]", url):
        raise ValueError("Provide a valid public HTTP or HTTPS URL.")
    parts = urlsplit(url)
    if (parts.scheme not in {"https", "http"} or not parts.hostname or parts.username or parts.password
            or parts.port not in (None, 443 if parts.scheme == "https" else 80)):
        raise ValueError("Only public HTTP(S) URLs on their default ports are supported.")
    return urlunsplit(parts._replace(fragment=""))


@lru_cache(maxsize=256)
def public_ips(host, port, minute):
    addresses = {entry[4][0] for entry in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)}
    if not addresses or any(not ipaddress.ip_address(addr).is_global for addr in addresses):
        raise ValueError("This address does not resolve exclusively to public Internet IPs.")
    return sorted(addresses, key=lambda addr: ":" in addr)


@dataclass
class Download:
    url: str
    status: int
    headers: dict
    body: bytes


def request_public(client, url, method="GET", limit=MAX_BODY, accept=None):
    """Pin the request to an IP that was checked. TLS still verifies the original hostname."""
    for _ in range(6):
        url = public_url(url)
        parsed = httpx.URL(url)
        host = parsed.raw_host.decode("ascii")
        port = 443 if parsed.scheme == "https" else 80
        addresses = public_ips(host, port, int(time.monotonic()) // 60)
        for address in addresses[:3]:
            try:
                with client.stream(method, parsed.copy_with(host=address),
                                   headers={"Host": host, "Accept": accept or "*/*"},
                                   extensions={"sni_hostname": host}) as res:
                    headers = dict(res.headers)
                    if res.is_redirect and headers.get("location"):
                        url = urljoin(url, headers["location"])
                        break
                    data = bytearray()
                    if method != "HEAD" and res.status_code < 400:
                        if int(headers.get("content-length", "0") or "0") > limit:
                            raise ValueError("Source exceeds the per-document size limit.")
                        for chunk in res.iter_bytes():
                            data.extend(chunk)
                            if len(data) > limit:
                                raise ValueError("Source exceeds the per-document size limit.")
                    return Download(url, res.status_code, headers, bytes(data))
            except (httpx.ConnectError, httpx.ConnectTimeout):
                continue
        else:
            raise ValueError("Could not connect securely to this source.")
    raise ValueError("Too many redirects.")


def new_client():
    return httpx.Client(trust_env=False, follow_redirects=False,
                        timeout=httpx.Timeout(12, connect=3), headers={"User-Agent": AGENT})


@lru_cache(maxsize=3)
def download(url):
    with new_client() as client:
        result = request_public(client, url, accept="text/html, application/pdf, text/plain, */*")
    if result.status >= 400:
        raise ValueError(f"The source returned HTTP {result.status}. Try a public issuer copy or another original source.")
    return result


@lru_cache(maxsize=12)
def wikisource_document(url):
    path = urlsplit(url).path
    prefix, _, name = path[1:].partition("/")
    if prefix not in {"wiki", "zh", "zh-hans", "zh-hant", "zh-cn", "zh-tw"} or not name:
        return None
    # Only this fixed, public Wikimedia API uses the system's ordinary HTTPS route.
    # Arbitrary addresses and browser subresources still use the pinned-IP reader.
    params = {"action": "parse", "page": unquote(name), "prop": "text",
              "format": "json", "formatversion": 2, "disablelimitreport": 1}
    api = "https://zh.wikisource.org/w/api.php?" + urlencode(params)
    with urlopen(Request(api, headers={"User-Agent": AGENT, "Accept": "application/json"}), timeout=10) as response:
        body = response.read(3 * 1024 * 1024 + 1)
    if len(body) > 3 * 1024 * 1024:
        raise ValueError("The Wikisource volume exceeds the document size limit.")
    parsed = json.loads(body).get("parse")
    if not parsed or not parsed.get("text"):
        raise ValueError("Wikisource did not return that volume. Check its title or volume number.")
    return Download(url, 200, {"content-type": "text/html"}, parsed["text"].encode("utf-8"))


def render(url):
    """Use the installed Edge browser only for JavaScript-rendered public sites."""
    from playwright.sync_api import sync_playwright

    from playwright.sync_api import TimeoutError as BrowserTimeout

    with sync_playwright() as api, new_client() as client:
        # A dead proxy also blocks traffic the browser might initiate outside routed GET/HEAD requests.
        browser = api.chromium.launch(channel="msedge", headless=True,
                                      proxy={"server": "http://127.0.0.1:9"},
                                      args=["--proxy-bypass-list=<-loopback>"])
        try:
            context = browser.new_context(service_workers="block", accept_downloads=False)
            context.route_web_socket("**/*", lambda route: route.close())
            budget = 24

            def handle(route):
                nonlocal budget
                request = route.request
                if (budget <= 0 or request.resource_type in {"image", "font", "media", "manifest"}
                        or request.method not in {"GET", "HEAD"}):
                    route.abort()
                    return
                budget -= 1
                try:
                    loaded = request_public(client, request.url, request.method, 4 * 1024 * 1024,
                                            request.headers.get("accept"))
                except (OSError, ValueError, httpx.HTTPError):
                    route.abort()
                    return
                # The HTTP client already decoded compressed body bytes.
                headers = {k: v for k, v in loaded.headers.items() if k in {
                    "content-type", "access-control-allow-origin", "content-security-policy",
                }}
                route.fulfill(status=loaded.status, headers=headers, body=loaded.body)

            context.route("**/*", handle)
            page = context.new_page()
            page.goto(url, wait_until="domcontentloaded", timeout=14000)
            try:
                page.wait_for_load_state("networkidle", timeout=5500)
            except BrowserTimeout:
                pass
            return public_url(page.url), page.content()
        finally:
            browser.close()


def clean(text):
    return " ".join((text or "").split())


@lru_cache(maxsize=128)
def phrase_pattern(query):
    variants = [query]
    if re.search(r"[\u3400-\u9fff]", query):
        from opencc import OpenCC
        variants.extend(OpenCC(variant).convert(query) for variant in ("s2t", "t2s"))
    separator = r"[\s|$€%.,()—–:+/-]+"
    patterns = []
    for variant in dict.fromkeys(variants):
        terms = re.findall(r"\w+", variant)
        patterns.append(separator.join(map(re.escape, terms)) if terms else re.escape(variant.strip()))
    return re.compile(r"(?<![a-z0-9])(?:" + "|".join(patterns) + r")(?![a-z0-9])", re.IGNORECASE)


def matches(text, query):
    return not query or bool(phrase_pattern(query).search(text))


def link_matches(label, url, query):
    return not query or query.casefold() in f"{label} {url}".casefold()


def parts_of(text, offset, limit, query=None):
    if query:
        # Keep original layout but find text phrases across wrapped lines.
        pattern = phrase_pattern(query)
        hits = list(pattern.finditer(text))
        if not hits:
            return {"query": query, "matches": 0, "content": "",
                    "note": "No matching passage. Try one distinctive label or figure, or use view=tables. "
                            "When using query, offset is a match number, not a character position."}
        if offset >= len(hits):
            return {"query": query, "matches": len(hits), "content": ""}
        hit = hits[offset]
        start = max(0, hit.start() - min(700, limit // 4))
        end = start + limit
        next_match = next((i for i, candidate in enumerate(hits[offset + 1:], offset + 1)
                           if candidate.start() >= end), None)
        return {"query": query, "matches": len(hits), "match_index": offset,
                "content": text[start:end], "next_offset": next_match}
    end = offset + limit
    return {"content": text[offset:end], "total_characters": len(text),
            "next_offset": end if end < len(text) else None}


def extracted_html(data, base):
    from lxml import html
    from trafilatura import extract

    tree = html.fromstring(data, base_url=base)
    title = clean(tree.xpath("string(//title[1])"))
    text = extract(data, url=base, output_format="markdown", include_comments=False,
                   include_links=True, include_tables=True, favor_recall=True) or ""
    root = next(iter(tree.xpath("//main | //article | //body")), tree)
    for node in root.xpath(".//script | .//style | .//noscript | .//template"):
        node.drop_tree()
    fallback = "\n".join(clean(line) for line in root.xpath(".//text()") if clean(line))
    if not text or len(text) < 220:
        text = max((text, fallback), key=len)
    return tree, title, text


def citation_links(tree, base, query, limit):
    seen = set()
    links = []
    for a in tree.xpath("//a[@href]"):
        label = clean(a.text_content())
        if not label:
            continue
        try:
            url = public_url(urljoin(base, a.get("href")))
        except (TypeError, ValueError):
            continue
        if url == base or url in seen or not link_matches(label, url, query):
            continue
        seen.add(url)
        links.append({"title": label[:150], "url": url})
        if len(links) >= limit:
            break
    return links


def tables_from_html(tree, query):
    tables = []
    for index, table in enumerate(tree.xpath("//table"), 1):
        rows = []
        for row in table.xpath("./tr | ./thead/tr | ./tbody/tr | ./tfoot/tr"):
            cells = [clean(cell.text_content()) for cell in row.xpath("./td | ./th")]
            if any(cells):
                rows.append(" | ".join(cells))
        content = "\n".join(rows)
        if content and matches(content, query):
            tables.append(f"### Table {index}\n{content}")
    return tables


def read_pdf(body, view, query, page, offset, limit):
    from pymupdf import open as open_pdf

    with open_pdf(stream=body, filetype="pdf") as document:
        if document.needs_pass:
            raise ValueError("The PDF requires a password.")
        if page and page > len(document):
            raise ValueError(f"This PDF has {len(document)} pages.")
        indexes = [page - 1] if page else range(len(document))
        if view == "links":
            links = []
            seen = set()
            for index in indexes:
                sheet = document[index]
                for item in sheet.get_links():
                    if not item.get("uri"):
                        continue
                    try:
                        url = public_url(item["uri"])
                    except ValueError:
                        continue
                    label = clean(sheet.get_textbox(item["from"]))
                    if url in seen or not link_matches(label, url, query):
                        continue
                    seen.add(url)
                    links.append({"title": label[:150], "url": url, "page": index + 1})
                    if len(links) > offset + 24:
                        return {"page_count": len(document), "links": links[offset:offset + 24], "next_offset": offset + 24}
            return {"page_count": len(document), "links": links[offset:offset + 24], "next_offset": None}
        pages = []
        for index in indexes:
            sheet = document[index]
            text = sheet.get_text(sort=True)
            if matches(text, query):
                pages.append((index, text))
        detail = {"page_count": len(document), "matched_pages": [index + 1 for index, _ in pages][:30]}
        if view == "tables":
            if not (page or query):
                raise ValueError("For PDF tables, specify a page or a phrase found on the relevant pages.")
            # Interpret offset as an index into matching pages for PDF table view.
            if offset >= len(pages):
                return {**detail, "content": ""}
            index, original = pages[offset]
            sheet = document[index]
            tables = sheet.find_tables().tables or sheet.find_tables(strategy="text").tables
            chunks = [table.to_markdown() for table in tables]
            detail.update({"page": index + 1, "table_count": len(chunks),
                           "next_offset": offset + 1 if offset + 1 < len(pages) else None})
            return {**detail, "content": ("\n\n".join(chunks) or original)[:limit],
                    "table_method": "detected" if chunks else "original page text"}
        if not any(clean(text) for _, text in pages) and not query:
            return {**detail, "content": "", "note": "No embedded text found. This may be a scanned PDF."}
        text = "\n\n".join(f"[PDF page {index + 1}]\n{value}" for index, value in pages)
        block = parts_of(text, offset, limit, query)
        if query and block.get("content") and "match_index" in block:
            pattern = phrase_pattern(query)
            hit = block["match_index"]
            for index, value in pages:
                count = sum(1 for _ in pattern.finditer(value))
                if hit < count:
                    detail["page"] = index + 1
                    break
                hit -= count
        return {**detail, **block}


def open_url(url, view="text", query=None, offset=0, page=None, max_chars=6500, render_js="auto"):
    url = public_url(url)
    if view not in {"text", "tables", "links"} or render_js not in {"auto", "always", "never"}:
        raise ValueError("Invalid document view or rendering mode.")
    if type(offset) is not int or offset < 0 or type(max_chars) is not int or not 500 <= max_chars <= 10000:
        raise ValueError("Use a nonnegative offset and max_chars from 500 to 10000.")
    if query is not None and (not isinstance(query, str) or not 1 <= len(query.strip()) <= 180):
        raise ValueError("The optional query must contain 1–180 characters.")
    if page is not None and (type(page) is not int or page < 1):
        raise ValueError("Use a one-based PDF page number.")
    wiki = urlsplit(url).hostname == "zh.wikisource.org" and url.startswith("https://")
    result = wikisource_document(url) if wiki else None
    method = "mediawiki_api" if result else "http"
    result = result or download(url)
    evidence = {"requested_url": url, "url": result.url, "evidence": "original_document", "method": method}
    ctype = result.headers.get("content-type", "").lower()
    if "application/pdf" in ctype or result.body[:5] == b"%PDF-":
        return {**evidence, "format": "pdf", **read_pdf(result.body, view, query, page, offset, max_chars)}
    if "text/plain" in ctype or result.url.lower().endswith(".txt"):
        text = result.body.decode("utf-8", errors="replace")
        return {**evidence, "format": "text", **parts_of(text, offset, max_chars, query)}
    if "html" not in ctype and not result.body.lstrip().startswith(b"<"):
        raise ValueError("Unsupported source format. Open an HTML page, PDF or plain text file.")
    tree, title, text = extracted_html(result.body, result.url)
    query_missing = (query is not None and (
        (view == "links" and not citation_links(tree, result.url, query, 1))
        or (view == "tables" and not tables_from_html(tree, query))
        or (view == "text" and not matches(text, query))
    ))
    if render_js == "always" or (render_js == "auto" and (len(text) < 260 or (query_missing and len(text) < 1800))):
        try:
            final_url, rendered = render(result.url)
            candidate, rendered_title, rendered_text = extracted_html(rendered, final_url)
            improved = (len(rendered_text) > len(text) or (query_missing and (
                (view == "links" and citation_links(candidate, final_url, query, 1))
                or (view == "tables" and tables_from_html(candidate, query))
                or (view == "text" and matches(rendered_text, query))
            )))
            if render_js == "always" or improved:
                tree, title, text = candidate, rendered_title or title, rendered_text
                evidence.update(method="playwright", url=final_url)
        except Exception as exc:
            evidence["browser_status"] = f"Rendering did not complete ({type(exc).__name__})."
    if view == "links":
        links = citation_links(tree, evidence["url"], query, offset + 25)
        return {**evidence, "format": "html", "title": title,
                "links": links[offset:offset + 24], "next_offset": offset + 24 if len(links) > offset + 24 else None}
    if view == "tables":
        tables = tables_from_html(tree, query)
        return {**evidence, "format": "html", "title": title, "tables_found": len(tables),
                **parts_of("\n\n".join(tables), offset, max_chars)}
    return {**evidence, "format": "html", "title": title, **parts_of(text, offset, max_chars, query),
            "links": citation_links(tree, evidence["url"], None, 8)}
