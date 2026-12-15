"""Live Internet access & clean webpage reader for Aiko (Phase 2).

Combines zero-API-key multi-source search so Aiko stays up to date 24/7 regardless
of whether she is running on Gemini or Groq fallback:
1. DuckDuckGo HTML organic web search (unwraps clean target URLs & snippets).
2. Google News RSS live headlines (up-to-the-minute dated news in Vietnamese & English).
3. Wikipedia REST/OpenSearch summaries (authoritative facts & definitions).
4. SSRF-safe clean HTML article/documentation reader (`fetch_webpage_text`).
"""
import datetime as dt
from html import unescape
from html.parser import HTMLParser
import ipaddress
import re
import socket
import urllib.parse
import xml.etree.ElementTree as ET

import requests

from riko.wake import fold_ascii

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
_VI_DIACRITIC_RE = re.compile(r"[ăâđêôơưĂÂĐÊÔƠƯáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]")
_URL_IN_TEXT_RE = re.compile(r"https?://[^\s<>\"')]+", re.IGNORECASE)

# Explicit cues that the user wants fresh internet / real-time information
_AUTO_SEARCH_CUES = (
    "len mang", "tra cuu", "tra google", "tim tren mang", "tim giup", "tim kiem",
    "tin tuc", "thoi tiet", "gia vang", "gia bitcoin", "gia xang", "ty gia", "co phieu",
    "moi nhat", "hom nay co tin", "hien tai gia", "ket qua tran", "lich thi dau",
    "search the web", "look up online", "google ", "latest news", "current weather",
    "weather in ", "bitcoin price", "stock price", "who won ", "what happened today",
    "release date", "newest version",
)


def is_vietnamese_query(text: str) -> bool:
    if _VI_DIACRITIC_RE.search(text or ""):
        return True
    folded = f" {fold_ascii(text)} "
    vi_markers = (" hom nay ", " thoi tiet ", " tin tuc ", " gia ", " la gi ", " cua ", " viet nam ", " ha noi ", " sai gon ")
    return any(m in folded for m in vi_markers)


def extract_urls(text: str) -> list[str]:
    return [m.group(0).rstrip(".,;!?") for m in _URL_IN_TEXT_RE.finditer(text or "")]


def should_auto_search(user_text: str) -> tuple[bool, str]:
    """Return `(True, clean_query)` when the user's message clearly requests live web info."""
    raw = (user_text or "").strip()
    if not raw:
        return False, ""
    folded = fold_ascii(raw)
    if any(cue in folded for cue in _AUTO_SEARCH_CUES):
        # Strip conversational wake prefixes so the search query is sharp
        q = re.sub(
            r"(?i)^(hey\s+|hi\s+|ê\s+|này\s+)?(aiko|ai\s*c[oôơ]|aico)(\s+ơi|\s+à|\s+nhé)?[,.\s]*",
            "",
            raw,
        ).strip()
        q = re.sub(
            r"(?i)^(lên mạng\s+|tra cứu\s+|tra google\s+|tìm trên mạng\s+|tìm kiếm\s+|tìm\s+|hãy\s+)+"
            r"(giúp\s*(mình|tôi|anh|em)?\s*)?",
            "",
            q,
        )
        q = re.sub(r"(?i)\s+(nhé|nha|với|đi|ạ)$", "", q.strip(" ?!."))
        return True, (q.strip() or raw)
    return False, ""


def _is_safe_public_url(url: str) -> bool:
    """Prevent SSRF: allow only http/https pointing to public global IP addresses."""
    try:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return False
        host = parsed.hostname.lower()
        if host in ("localhost", "0.0.0.0") or host.endswith((".local", ".internal")):
            return False
        infos = socket.getaddrinfo(host, None)
        for info in infos:
            ip_str = info[4][0]
            ip_obj = ipaddress.ip_address(ip_str)
            if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_reserved or ip_obj.is_multicast:
                return False
        return True
    except Exception:
        return False


def _unwrap_ddg_url(href: str) -> str:
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    parsed = urllib.parse.urlparse(href)
    if "duckduckgo.com" in parsed.netloc:
        qs = urllib.parse.parse_qs(parsed.query)
        if "uddg" in qs and qs["uddg"]:
            return urllib.parse.unquote(qs["uddg"][0])
    return href


def _search_ddg_html(query: str, limit: int = 4) -> list[dict]:
    """Query DuckDuckGo's lightweight HTML endpoint for organic web snippets."""
    results = []
    try:
        resp = requests.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query},
            headers={"User-Agent": USER_AGENT, "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7"},
            timeout=6,
        )
        if resp.status_code != 200:
            return []
        html = resp.text
        blocks = html.split('class="result__body"')
        for blk in blocks[1 : limit + 3]:
            a_match = re.search(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', blk, re.S)
            if not a_match:
                continue
            url = _unwrap_ddg_url(unescape(a_match.group(1)))
            title = re.sub(r"<[^>]+>", "", a_match.group(2))
            title = re.sub(r"\s+", " ", unescape(title)).strip()

            s_match = re.search(r'class="result__snippet"[^>]*>(.*?)</(?:a|div|span)>', blk, re.S)
            snippet = ""
            if s_match:
                snippet = re.sub(r"<[^>]+>", "", s_match.group(1))
                snippet = re.sub(r"\s+", " ", unescape(snippet)).strip()

            if title and url.startswith("http"):
                results.append({"source": "web", "title": title, "url": url, "snippet": snippet[:320]})
                if len(results) >= limit:
                    break
    except Exception:
        pass
    return results


def _search_google_news_rss(query: str, is_vi: bool, limit: int = 3) -> list[dict]:
    """Fetch fresh real-time news headlines via Google News RSS (fast, zero CAPTCHA)."""
    results = []
    try:
        params = (
            {"q": query, "hl": "vi", "gl": "VN", "ceid": "VN:vi"}
            if is_vi
            else {"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"}
        )
        url = "https://news.google.com/rss/search?" + urllib.parse.urlencode(params)
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=5)
        if resp.status_code != 200:
            return []
        root = ET.fromstring(resp.content)
        for item in root.findall("./channel/item")[:limit]:
            title = (item.findtext("title") or "").strip()
            pub = (item.findtext("pubDate") or "").strip()
            link = (item.findtext("link") or "").strip()
            src_el = item.find("source")
            publisher = (src_el.text.strip() if src_el is not None and src_el.text else "News")
            if title:
                date_short = " ".join(pub.split()[:4]) if pub else ""
                snippet = f"[{publisher} · {date_short}] {title}".strip()
                results.append({"source": "news", "title": title, "url": link, "snippet": snippet[:300]})
    except Exception:
        pass
    return results


def _search_wikipedia(query: str, is_vi: bool, limit: int = 2) -> list[dict]:
    """Query Wikipedia's search API for concise factual background."""
    results = []
    lang = "vi" if is_vi else "en"
    try:
        api = f"https://{lang}.wikipedia.org/w/api.php"
        resp = requests.get(
            api,
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": limit,
                "format": "json",
            },
            headers={"User-Agent": "AikoAssistant/2.0 (Educational personal assistant)"},
            timeout=5,
        )
        if resp.status_code != 200:
            return []
        items = ((resp.json().get("query") or {}).get("search")) or []
        for it in items[:limit]:
            title = (it.get("title") or "").strip()
            raw_snip = re.sub(r"<[^>]+>", "", it.get("snippet") or "")
            snip = re.sub(r"\s+", " ", unescape(raw_snip)).strip()
            if title and snip:
                page_url = f"https://{lang}.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
                results.append({"source": "wikipedia", "title": f"{title} (Wikipedia)", "url": page_url, "snippet": snip[:320]})
    except Exception:
        pass
    return results


def web_search(query: str, max_results: int = 5) -> dict:
    """Run live multi-source web + news + encyclopedia search and return structured results."""
    q = (query or "").strip()
    if not q:
        return {"query": "", "results": [], "formatted": "No search query provided."}

    is_vi = is_vietnamese_query(q)
    ddg = _search_ddg_html(q, limit=4)
    news = _search_google_news_rss(q, is_vi=is_vi, limit=3)
    wiki = _search_wikipedia(q, is_vi=is_vi, limit=2)

    merged = []
    seen_titles = set()
    q_folded = fold_ascii(q)
    news_first = any(w in q_folded for w in ("tin tuc", "moi nhat", "hom nay", "news", "latest", "today", "gia "))
    ordered = [*news[:3], *ddg[:3], *wiki[:1]] if news_first else [*ddg[:3], *news[:2], *wiki[:1], *ddg[3:], *news[2:]]
    for item in ordered:
        key = fold_ascii(item["title"])[:60]
        if not key or key in seen_titles:
            continue
        seen_titles.add(key)
        merged.append(item)
        if len(merged) >= max_results:
            break

    now_str = dt.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M (%A)")
    if not merged:
        return {
            "query": q,
            "results": [],
            "formatted": f"[Current local time: {now_str}] Web search for {q!r} returned no direct snippets.",
        }

    lines = [f"[Live Internet Search Results for {q!r} | Current time: {now_str}]"]
    for idx, r in enumerate(merged, 1):
        snip = r["snippet"] or r["title"]
        lines.append(f"{idx}. [{r['source'].upper()}] {r['title']} — {snip} (URL: {r['url']})")
    return {
        "query": q,
        "results": merged,
        "formatted": "\n".join(lines),
    }


class _ReadableHTMLParser(HTMLParser):
    _SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "header", "aside", "form"}

    def __init__(self):
        super().__init__()
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
        elif t == "title":
            self._in_title = True
        elif t in ("p", "br", "li", "h1", "h2", "h3", "h4", "tr", "div", "article", "section"):
            self.text_parts.append("\n")

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._in_title:
            self.title_parts.append(data)
        elif self._skip_depth == 0:
            s = data.strip()
            if s:
                self.text_parts.append(s + " ")


def fetch_webpage_text(url: str, max_chars: int = 3200) -> dict:
    """Safely download a public webpage and extract clean readable text."""
    target = (url or "").strip()
    if not _is_safe_public_url(target):
        return {"url": target, "title": "", "text": "", "error": "Blocked non-public or invalid URL."}

    try:
        resp = requests.get(
            target,
            headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5"},
            timeout=8,
        )
        resp.raise_for_status()
        ctype = (resp.headers.get("Content-Type") or "").lower()
        raw_bytes = resp.content[:450_000]  # cap download parse size at 450 KB
        encoding = resp.encoding or "utf-8"
        raw_text = raw_bytes.decode(encoding, errors="replace")

        if "html" not in ctype and "<html" not in raw_text[:500].lower():
            clean = re.sub(r"\s+", " ", raw_text).strip()[:max_chars]
            return {"url": target, "title": target, "text": clean, "error": ""}

        parser = _ReadableHTMLParser()
        parser.feed(raw_text)
        title = re.sub(r"\s+", " ", "".join(parser.title_parts)).strip()[:180]
        body = "".join(parser.text_parts)
        body = re.sub(r"[ \t]+", " ", body)
        body = re.sub(r"\n{2,}", "\n", body).strip()[:max_chars]
        return {"url": target, "title": title or target, "text": body, "error": ""}
    except Exception as err:
        return {"url": target, "title": "", "text": "", "error": f"{type(err).__name__}: {err}"}

