"""Short public searches and read-only previews. No login, scripts or redirects."""
from html.parser import HTMLParser
import http.client
import ipaddress
import json
import re
import socket
import ssl
import time
import signal
import threading
from contextlib import contextmanager
from urllib.parse import urlsplit, parse_qs, urlencode, quote

MAX_BYTES = 192 * 1024


def public_url(url):
    p = urlsplit(url)
    host = p.hostname or ""
    if (p.scheme != "https" or p.username is not None or p.password is not None
            or p.port not in (None,443) or "." not in host or len(url)>2000
            or not re.fullmatch(r"[a-z0-9.-]+",host) or host.endswith((".local",".internal",".localhost"))
            or any(ord(c)<33 for c in url)):
        raise ValueError("Expected public HTTPS result")
    return host, (p.path or "/") + ("?"+p.query if p.query else "")


@contextmanager
def deadline(seconds):
    # Socket timeouts alone do not cover DNS or slow headers on the desktop.
    if (threading.current_thread() is not threading.main_thread()
            or not hasattr(signal,"setitimer") or signal.getitimer(signal.ITIMER_REAL)[0]):
        raise TimeoutError("Search requires an available main-thread deadline")
    def expire(*_):
        raise TimeoutError("Network deadline")
    old = signal.signal(signal.SIGALRM,expire)
    try:
        signal.setitimer(signal.ITIMER_REAL,seconds)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,old)


def fetch(url, timeout):
    host, path = public_url(url)
    end = time.monotonic()+timeout
    # Pin the checked public address while TLS still verifies the original host.
    addresses = socket.getaddrinfo(host,443,type=socket.SOCK_STREAM)
    if not addresses:
        raise OSError("No address")
    for *_, addr in addresses:
        ip = ipaddress.ip_address(addr[0])
        if not ip.is_global or ip.is_multicast or getattr(ip,"ipv4_mapped",None):
            raise ValueError("Non-public result")
    remaining = end-time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    conn = http.client.HTTPSConnection(host,timeout=remaining,context=ssl.create_default_context())
    ip = next((a[4][0] for a in addresses if a[0]==socket.AF_INET), addresses[0][4][0])
    conn._create_connection = lambda address, timeout, *a, **kw: socket.create_connection((ip,443),timeout)
    try:
        conn.request("GET",path,headers={"User-Agent":"LabyrinthStudy/1.0 (https://github.com/qcruz/Labyrinth)",
                                         "Accept-Encoding":"identity"})
        response = conn.getresponse()
        if response.status != 200 or response.headers.get_content_type() not in (
                "text/html","text/plain","application/json","application/xhtml+xml"):
            raise ValueError("Unsupported response")
        raw = bytearray()
        while len(raw)<MAX_BYTES:
            if time.monotonic() >= end:
                raise TimeoutError
            part = response.read1(min(8192,MAX_BYTES-len(raw)))
            if not part:
                break
            raw.extend(part)
        return raw.decode("utf8","replace")
    finally:
        conn.close()


class Reader(HTMLParser):
    def __init__(self):
        super().__init__()
        self.results, self.words, self.link = {}, [], None
        self.ignore = None

    def handle_starttag(self, tag, attrs):
        if tag in ("style","script","noscript","svg","template"):
            self.ignore = tag
        if self.ignore:
            return
        attrs = dict(attrs)
        if tag == "a" and "result__a" in (attrs.get("class") or "").split():
            self.link = (attrs.get("href") or "", [])

    def handle_data(self, text):
        if not self.ignore:
            self.words.extend(text.split())
            if self.link:
                self.link[1].append(text)

    def handle_endtag(self,tag):
        if tag == self.ignore:
            self.ignore = None
        if tag == "a" and self.link:
            url, parts = self.link
            self.link = None
            try:
                url = parse_qs(urlsplit(url).query).get("uddg",[url])[0]
                public_url(url)
            except ValueError:
                return
            title = " ".join("".join(parts).split())[:96]
            if title and not any(c in title for c in "«»") and len(self.results)<5:
                self.results[title] = url


def valid_query(query):
    return (2 <= len(query) <= 64 and len(query.split())<=7
            and bool(re.fullmatch(r"[a-zA-Z][a-zA-Z0-9 +'-]*",query))
            and not re.search(r"\d{5}|[A-Za-z0-9]{22}|password|secret|token|api key",query,re.I))


def lookup(query, wiki, timeout):
    if not valid_query(query):
        return {}
    if wiki:
        params = urlencode(dict(action="query",list="search",srsearch=query,srlimit=5,format="json"))
        data = json.loads(fetch("https://en.wikipedia.org/w/api.php?"+params,timeout))
        return {r["title"][:96]:"https://en.wikipedia.org/wiki/"+quote(r["title"].replace(" ","_"),safe="")
                for r in data["query"]["search"][:5]}
    parser = Reader()
    parser.feed(fetch("https://html.duckduckgo.com/html/?"+urlencode({"q":query}),timeout))
    return parser.results


def read(url,timeout):
    if url.startswith("https://en.wikipedia.org/wiki/"):
        from urllib.parse import unquote
        title = unquote(url.split("/wiki/",1)[1])
        params = urlencode(dict(action="query",prop="extracts",exintro=1,
                                explaintext=1,format="json",titles=title,formatversion=2))
        data = json.loads(fetch("https://en.wikipedia.org/w/api.php?"+params,timeout))
        return [w[:96] for w in data["query"]["pages"][0]["extract"].split()[:600]]
    html = fetch(url,timeout)
    parser = Reader()
    parser.feed(html)
    return [w[:96] for w in parser.words[:600]]
