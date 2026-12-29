"""Offline regression tests. Use the reader virtual environment, no external requests."""
import json
from pathlib import Path
import unittest

from filing_links import follow

FIXTURES = Path(__file__).with_name("validation")
BASE = "https://www.sec.gov/Archives/edgar/data/858877/000109581101505065/"
TEN_K = BASE + "f75710e10-k.txt"
INDEX = BASE + "0001095811-01-505065-index.html"
EX13 = BASE + "f75710ex13.txt"
NVDA = "https://www.sec.gov/Archives/edgar/data/1045810/000104581026000021/nvda-20260125.htm"
PAGE = "https://example.org/docs/start.html"


class Retrieval(unittest.TestCase):
    def setUp(self):
        self.calls = []

    def source(self, name):
        target = FIXTURES / (name + ".html")
        if not target.is_file():
            self.skipTest("Missing original filing " + name)
        return target.read_text(encoding="utf-8")

    def archives(self, url):
        self.calls.append(url)
        return url, self.source({INDEX: "ciscoindex", EX13: "cisco"}[url])

    def test_cisco_incorporation(self):
        source = self.source("cisco10k")
        for query in ("", "Exhibit 13", "EX-13", "年度报告", "附件13"):
            with self.subTest(query=query):
                self.calls.clear()
                result = follow(TEN_K, source, self.archives, query)
                self.assertEqual(self.calls, [INDEX, EX13])
                self.assertNotIn("errors", result)
                self.assertEqual(result["links"][0]["exhibit"], "EX-13")
                self.assertEqual(result["links"][0]["source"], "filing_index")
                self.assertNotIn(TEN_K, [item["url"] for item in result["links"]])
                self.assertTrue(all(item["url"].startswith(BASE) for item in result["links"]))
                self.assertEqual(len(result["followed"]), 1)
                self.assertEqual(result["followed"][0]["url"], EX13)
                preview = result["followed"][0]["preview"]
                for token in ("In millions", "Net sales", "22,293", "18,928", "12,173", "8,489", "6,452"):
                    self.assertIn(token, preview)
                if query:
                    self.assertEqual(result["total"], 1)

    def test_index_is_not_downloaded_twice(self):
        out = follow(INDEX, self.source("ciscoindex"), self.archives, "Exhibit no. 13")
        self.assertEqual(self.calls, [EX13])
        self.assertEqual(out["followed"][0]["url"], EX13)

    def test_nvda_exhibit_row(self):
        out = follow(NVDA, self.source("nvda"), self.archives, "Exhibit 31.2", auto=False)
        self.assertEqual(self.calls, [])
        self.assertEqual(out["total"], 1)
        self.assertEqual(out["links"][0]["exhibit"], "EX-31.2")
        self.assertTrue(out["links"][0]["url"].endswith("nvda-2026xex312.htm"))
        self.assertIn("Chief Financial Officer", out["links"][0]["title"])

    def test_reference_attachment_dedup_and_validation(self):
        def read(url):
            self.calls.append(url)
            return url, "<html><script>untrusted()</script><p>Annual proof</p></html>"

        raw = """
        <a href="../faq">FAQ</a>
        <a href="javascript:void(0)">Script</a>
        <a href="file:///C:/data">File</a>
        <a href="http://127.0.0.1/">Loopback</a>
        <a href="http://user:secret@example.org/">Credentials</a>
        <a href="https://other.org/report.pdf">Third-party attachment</a>
        <ol class="references"><li><a href="../faq#part">Cited reference</a></li></ol>
        <a download href="./financial.pdf#page=8">Attachment</a>
        <a href="./financial.pdf">Duplicate</a>
        <a href="#note">Footnote</a>"""
        out = follow(PAGE, raw, read)
        self.assertEqual(out["total"], 3)
        self.assertEqual(self.calls, ["https://example.org/faq"])
        self.assertEqual(out["followed"][0]["kind"], "reference")
        self.assertEqual(out["followed"][0]["preview"], "Annual proof")
        out = follow(PAGE, raw, read, "financial.pdf")
        self.assertEqual(out["total"], 1)
        self.assertEqual(self.calls[-1], "https://example.org/docs/financial.pdf")
        self.assertEqual(out["followed"][0]["kind"], "attachment")
        out = follow(PAGE, raw, read, "Third-party")
        self.assertEqual(out["total"], 1)
        self.assertEqual(out["followed"], [])
        self.assertEqual(len(self.calls), 2)

    def test_redirect_and_network_error(self):
        def refused(url):
            raise TimeoutError

        raw = '<a href="report.txt">Sources</a>'
        out = follow(PAGE, raw, lambda u: ("https://elsewhere.org/", "untrusted"))
        self.assertEqual(out["followed"], [])
        self.assertEqual(out["errors"][0]["stage"], "follow")
        out = follow(TEN_K, "incorporated by reference", refused)
        self.assertEqual(out["followed"], [])
        self.assertEqual(out["errors"][0]["stage"], "index")

    def test_paging_and_document_identity(self):
        raw = "".join(f'<a href="file{i}.txt">{"a"*200}</a>' for i in range(50))
        entries = []
        offset = 0
        while offset is not None:
            page = follow(PAGE, raw, self.archives, offset=offset, limit=50, auto=False)
            self.assertLessEqual(len(json.dumps(page, ensure_ascii=False)), 8200)
            entries.extend(item["url"] for item in page["links"])
            offset = page["next_offset"]
        self.assertEqual(self.calls, [])
        self.assertEqual(len(set(entries)), 50)
        with self.assertRaises(ValueError):
            follow(PAGE, raw, self.archives, auto="false")
        with self.assertRaises(ValueError):
            follow(PAGE, raw, self.archives, offset=-2)

    def test_exact_exhibit_and_inline_viewer(self):
        raw = ('<a href="/ix?doc=/Archives/edgar/data/858877/000109581101505065/f75710ex13.txt">'
               'Exhibit 13</a><a href="other.txt">Exhibit 130</a>')
        out = follow(TEN_K, raw, self.archives, "EX-13")
        self.assertEqual(self.calls, [EX13])
        self.assertEqual(out["total"], 1)
        self.assertEqual(out["links"][0]["url"], EX13)


if __name__ == "__main__":
    unittest.main()
