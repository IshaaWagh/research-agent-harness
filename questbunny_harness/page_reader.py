"""Reads one web page safely and returns its main text plus links to follow.

Safety checks, applied to the first URL and to every redirect:
- only http/https on the standard ports, with no username or password in the URL
- a real hostname, never a raw IP address
- every address the hostname resolves to must be public (no loopback,
  private, link-local or reserved networks)
- the site's robots.txt must allow it

Known limitation: the hostname is resolved once for the check and again by the
HTTP client when it connects. A site that changes its DNS answer in between
("DNS rebinding") could slip past the private-network check.
"""

import ipaddress
import re
import socket
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import httpx2

from questbunny_harness.web_search import UNTRUSTED_NOTICE, normalize_url, source_id_for

USER_AGENT = "questbunny-research-harness/0.1"
TIMEOUT_SECONDS = 15
MAX_REDIRECTS = 5
MAX_URL_CHARS = 2048
MAX_DOWNLOAD_BYTES = 2_000_000
MAX_ROBOTS_BYTES = 500_000
MAX_TEXT_CHARS = 12_000
MAX_LEADS = 20
MAX_LEAD_TEXT_CHARS = 120
ALLOWED_PORTS = {None, 80, 443}
REDIRECT_CODES = {301, 302, 303, 307, 308}
HTML_TYPES = {"text/html", "application/xhtml+xml"}
TEXT_TYPES = {"text/plain"}

# Tests replace these so nothing leaves the computer.
_transport: httpx2.BaseTransport | None = None


def _resolve(host: str, port: int) -> list[str]:
    """Return every IP address the hostname resolves to."""
    return [info[4][0] for info in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)]


# robots.txt rules per site for the life of the process: "scheme://host" -> parser.
_robots_cache: dict[str, RobotFileParser] = {}

_HOSTNAME = re.compile(r"^(?=.{1,253}$)([a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z][a-z0-9-]{0,61}[a-z0-9]$")


class Blocked(Exception):
    """The page cannot be read. The message is safe to show the model."""


def read_page(url: str, known_urls: set[str] | None = None) -> dict[str, Any]:
    """Read a web page and return its main text and the links it contains.

    Args:
        url: The page's address, exactly as it appeared in search results or
            in the links of a page read earlier.
        known_urls: If given, only these URLs may be read (compared after
            normalizing). Unknown URLs are refused without any request.

    Returns:
        The page's title, text (cut to a safe length) and up to 20 links.
        Otherwise status "blocked" if the page was refused before any request
        for it was sent (safety checks, robots.txt), or "error" if the site was
        contacted but the page could not be read.
    """
    url = url.strip()
    progress = {"page_requested": False}
    try:
        if known_urls is not None and normalize_url(url) not in {normalize_url(u) for u in known_urls}:
            raise Blocked("This URL has not appeared in search results or on a page read earlier.")
        return _read(url, progress)
    except Blocked as error:
        status = "error" if progress["page_requested"] else "blocked"
        return {"status": status, "url": url, "message": str(error)}


def _read(url: str, progress: dict[str, bool]) -> dict[str, Any]:
    with httpx2.Client(
        timeout=TIMEOUT_SECONDS,
        transport=_transport,
        follow_redirects=False,  # each redirect is checked by hand below
        trust_env=False,  # ignore proxy settings, which would bypass the address check
        headers={"User-Agent": USER_AGENT},
    ) as client:
        current = url
        visited: list[str] = []
        for _ in range(MAX_REDIRECTS + 1):
            check_url(current)
            if current in visited:
                raise Blocked("The page redirects in a loop.")
            visited.append(current)
            _check_robots(client, current)

            try:
                progress["page_requested"] = True  # from here on the website has been contacted
                with client.stream("GET", current) as response:
                    if response.status_code in REDIRECT_CODES:
                        location = response.headers.get("location", "").strip()
                        if not location:
                            raise Blocked(f"The site sent a redirect (HTTP {response.status_code}) with no address.")
                        current = urljoin(current, location)
                        continue
                    if response.status_code != 200:
                        raise Blocked(f"The site answered HTTP {response.status_code}.")
                    content_type = _media_type(response.headers.get("content-type", ""))
                    if content_type not in HTML_TYPES | TEXT_TYPES:
                        raise Blocked(
                            f"The page is {content_type or 'an unknown type'}, not HTML or text, "
                            "so it can't be read yet."
                        )
                    body, cut = _download(response, MAX_DOWNLOAD_BYTES)
                    charset = response.charset_encoding
            except httpx2.TimeoutException:
                raise Blocked(f"The site did not respond within {TIMEOUT_SECONDS} seconds.") from None
            except httpx2.HTTPError as error:
                raise Blocked(f"The page could not be loaded ({type(error).__name__}).") from None
            return _build_result(url, current, content_type, body, charset, cut)
        raise Blocked(f"The page redirected more than {MAX_REDIRECTS} times.")


def check_url(url: str) -> None:
    """Raise Blocked unless the URL is a safe public web address."""
    if len(url) > MAX_URL_CHARS:
        raise Blocked("The URL is too long.")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in url):
        raise Blocked("The URL contains spaces or control characters.")
    parts = urlsplit(url)
    if parts.scheme.lower() not in ("http", "https"):
        raise Blocked("Only http and https pages can be read.")
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise Blocked("URLs with a username or password are not allowed.")
    try:
        port = parts.port
    except ValueError:
        raise Blocked("The URL has an invalid port.") from None
    if port not in ALLOWED_PORTS:
        raise Blocked("Only the standard web ports (80 and 443) are allowed.")

    host = (parts.hostname or "").rstrip(".")
    if not host:
        raise Blocked("The URL has no hostname.")
    if _is_ip_literal(host):
        raise Blocked("URLs with a raw IP address are not allowed.")
    try:
        ascii_host = host.encode("idna").decode("ascii").lower()
    except UnicodeError:
        raise Blocked("The hostname is not valid.") from None
    if not _HOSTNAME.match(ascii_host) or ascii_host == "localhost" or ascii_host.endswith(".localhost"):
        raise Blocked("The hostname is not a public domain.")

    try:
        addresses = _resolve(ascii_host, port or (443 if parts.scheme.lower() == "https" else 80))
    except (OSError, UnicodeError):
        raise Blocked(f"The hostname {ascii_host} could not be found.") from None
    if not addresses:
        raise Blocked(f"The hostname {ascii_host} could not be found.")
    for address in addresses:
        if not _is_public(address):
            raise Blocked(f"{ascii_host} points to a private or reserved network address, so it was blocked.")


def _is_ip_literal(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        # Numeric forms such as "2130706433" or "0x7f.1" are also treated as IPs
        # by some systems; the hostname pattern rejects them because the last
        # label must start with a letter.
        return False


def _is_public(address: str) -> bool:
    try:
        ip = ipaddress.ip_address(address.split("%")[0])  # drop IPv6 zone such as %eth0
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address):
        embedded = ip.ipv4_mapped or ip.sixtofour or (ip.teredo[1] if ip.teredo else None)
        if embedded is not None and not _is_public(str(embedded)):
            return False
    return ip.is_global and not ip.is_multicast


def _download(response: httpx2.Response, limit: int) -> tuple[bytes, bool]:
    """Read at most `limit` bytes (after decompression). Returns (body, was_cut)."""
    chunks: list[bytes] = []
    size = 0
    try:
        for chunk in response.iter_bytes():
            chunks.append(chunk)
            size += len(chunk)
            if size >= limit:
                return b"".join(chunks)[:limit], True
    except httpx2.TimeoutException:
        raise Blocked(f"The page did not finish loading within {TIMEOUT_SECONDS} seconds.") from None
    except httpx2.HTTPError as error:
        raise Blocked(f"The download failed ({type(error).__name__}).") from None
    return b"".join(chunks), False


def _check_robots(client: httpx2.Client, url: str) -> None:
    parts = urlsplit(url)
    site = f"{parts.scheme.lower()}://{parts.netloc.lower()}"
    rules = _robots_cache.get(site)
    if rules is None:
        rules = _fetch_robots(client, site)
        _robots_cache[site] = rules
    if not rules.can_fetch(USER_AGENT, url):
        raise Blocked("The site's robots.txt asks automated tools not to read this page.")


def _fetch_robots(client: httpx2.Client, site: str) -> RobotFileParser:
    """Same conventions as Python's robotparser: 401/403 forbid everything, other errors allow."""
    rules = RobotFileParser()
    try:
        with client.stream("GET", site + "/robots.txt") as response:
            # Redirects are not followed for robots.txt; treat them as "no rules".
            if response.status_code in (401, 403):
                rules.disallow_all = True
            elif response.status_code == 200:
                body, _ = _download(response, MAX_ROBOTS_BYTES)
                rules.parse(body.decode("utf-8", "replace").splitlines())
            else:
                rules.allow_all = True
    except (httpx2.HTTPError, Blocked):
        rules.allow_all = True  # robots.txt is a courtesy check, not a safety one
    return rules


def _media_type(header: str) -> str:
    return header.split(";")[0].strip().lower()


def _decode(body: bytes, charset: str | None) -> str:
    if not charset:
        match = re.search(rb"""<meta[^>]+charset=["']?([\w-]+)""", body[:4096], re.IGNORECASE)
        charset = match.group(1).decode("ascii") if match else "utf-8"
    try:
        return body.decode(charset, "replace")
    except LookupError:
        return body.decode("utf-8", "replace")


def _build_result(
    requested: str, final: str, content_type: str, body: bytes, charset: str | None, download_cut: bool
) -> dict[str, Any]:
    raw = _decode(body, charset)
    if content_type in HTML_TYPES:
        page = PageText(final)
        page.feed(raw)
        page.close()
        area = page.best_area()
        title, text, leads = page.title(), page.text(area), page.leads(area)
    else:
        area, title, text, leads = "page", "", _tidy(raw), []
    text_cut = len(text) > MAX_TEXT_CHARS
    if text_cut:
        text = text[:MAX_TEXT_CHARS].rsplit(" ", 1)[0] + " ..."
    return {
        "status": "ok",
        "source_id": source_id_for(requested),
        "url": requested,
        "final_url": final,
        "title": title or "(untitled)",
        "text": text,
        "text_truncated": text_cut or download_cut,
        "extracted_from": area,
        "leads": leads,
        "notice": UNTRUSTED_NOTICE,
    }


def _tidy(text: str) -> str:
    """Collapse spaces within lines and keep at most one blank line between paragraphs."""
    lines = (" ".join(line.split()) for line in text.splitlines())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


# Links that only move around a site, share a page or sell something.
CLUTTER_LINK_TEXT = {
    "home", "back", "back to main", "back to top", "top", "scroll to top", "skip to content",
    "prev", "previous", "next", "older posts", "newer posts", "read more", "continue reading",
    "menu", "search", "share", "tweet", "reply", "cancel reply", "leave a comment", "comments",
    "log in", "login", "sign in", "sign up", "register", "subscribe", "buy", "buy now",
    "add to cart", "shop", "donate", "privacy policy", "terms of service", "cookie policy",
}
CLUTTER_PATH_SEGMENTS = {
    "tag", "tags", "category", "categories", "author", "login", "signin", "signup", "register",
    "cart", "checkout", "shop", "feed", "share", "sharer", "sharer.php", "wp-login.php",
    "privacy", "privacy-policy", "terms", "cookie-policy", "cdn-cgi",  # cdn-cgi: hidden email links
}
SHOPPING_SITES = {"amazon", "ebay", "aliexpress", "etsy"}  # any country domain, e.g. amazon.co.uk
SHOPPING_HOSTS = {"amzn.to", "amzn.com", "a.co"}  # Amazon's short links
SHARE_HOSTS = {"twitter.com", "x.com", "facebook.com", "linkedin.com", "pinterest.com", "reddit.com"}


def is_clutter_link(url: str, text: str) -> bool:
    """True for obvious navigation, sharing and shopping links; references are kept."""
    if text.strip(" .:»«›‹→←|").lower() in CLUTTER_LINK_TEXT:
        return True
    parts = urlsplit(url)
    host = (parts.hostname or "").removeprefix("www.")
    labels = host.split(".")
    if SHOPPING_SITES & set(labels[:-1]) or any(host == h or host.endswith("." + h) for h in SHOPPING_HOSTS):
        return True
    segments = [segment.lower() for segment in parts.path.split("/") if segment]
    if host in SHARE_HOSTS and ({"intent", "share", "sharer", "sharer.php", "submit", "pin"} & set(segments)
                                or "shareArticle" in parts.path):
        return True
    if "replytocom=" in parts.query or "share=" in parts.query:
        return True
    return any(segment in CLUTTER_PATH_SEGMENTS for segment in segments) or (
        len(segments) == 2 and segments[0] == "page" and segments[1].isdigit()
    )


class _Area:
    """Text and links collected from one part of the page."""

    def __init__(self) -> None:
        self.parts: list[str] = []
        self.links: dict[str, dict[str, str]] = {}


class PageText(HTMLParser):
    """Collects a page's title, readable text and links, skipping menus and code.

    Text is collected three ways at once: inside <article>, inside <main>, and
    the whole page. The first with enough text is used, so pages that mark up
    their main content lose sidebars and comment sections, and pages that
    don't still work.
    """

    # Everything inside these is left out: code, menus, page furniture and forms.
    SKIP = {"script", "style", "noscript", "template", "svg", "math", "iframe", "object",
            "nav", "header", "footer", "aside", "form", "button", "select", "textarea"}
    # Paragraph-level tags are separated by a blank line; LINE tags start a new line.
    BLOCK = {"p", "div", "section", "article", "main", "ul", "ol", "table", "h1", "h2", "h3",
             "h4", "h5", "h6", "blockquote", "pre", "figure", "figcaption", "dl", "hr"}
    LINE = {"br", "li", "tr", "dt", "dd"}
    AREAS = ("article", "main", "page")  # in order of preference
    MIN_AREA_CHARS = 200  # less than this is probably a teaser or a wrapper, not the content

    def __init__(self, base_url: str):
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self._page_key = normalize_url(base_url)
        self._skip_depth = 0
        self._depth = {"article": 0, "main": 0}
        self._in_title = False
        self._title: list[str] = []
        self._areas = {name: _Area() for name in self.AREAS}
        self._link: dict[str, Any] | None = None

    def _active(self) -> list[_Area]:
        names = [name for name, depth in self._depth.items() if depth] + ["page"]
        return [self._areas[name] for name in names]

    def _emit(self, text: str) -> None:
        for area in self._active():
            area.parts.append(text)

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self._in_title = True
        if tag in self.SKIP:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag in self._depth:
            self._depth[tag] += 1
        self._break(tag)
        if tag == "a":
            href = dict(attrs).get("href") or ""
            self._link = {"href": href, "text": [], "areas": self._active()}

    def handle_startendtag(self, tag, attrs):
        # Self-closing tags such as <br/> never contain text.
        if not self._skip_depth:
            self._break(tag)

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        if tag in self.SKIP:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth:
            return
        if tag in self.BLOCK:
            self._emit("\n\n")
        if tag in self._depth:
            self._depth[tag] = max(0, self._depth[tag] - 1)
        if tag == "a" and self._link is not None:
            text = " ".join("".join(self._link["text"]).split())
            for area in self._link["areas"]:
                self._add_lead(area, self._link["href"], text)
            self._link = None

    def _break(self, tag: str) -> None:
        if tag in self.BLOCK:
            self._emit("\n\n")
        elif tag in self.LINE:
            self._emit("\n")

    def handle_data(self, data):
        if self._in_title:
            self._title.append(data)
            return
        if self._skip_depth:
            return
        # As in a browser, line breaks in the HTML source are just spaces.
        data = re.sub(r"\s+", " ", data)
        self._emit(data)
        if self._link is not None:
            self._link["text"].append(data)

    def _add_lead(self, area: _Area, href: str, text: str) -> None:
        if not text or len(area.links) >= MAX_LEADS:
            return
        absolute = urljoin(self.base_url, href.strip())
        parts = urlsplit(absolute)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            return
        absolute = urlunsplit(parts._replace(fragment=""))
        key = normalize_url(absolute)
        if key == self._page_key or key in area.links or is_clutter_link(absolute, text):
            return
        area.links[key] = {"url": absolute, "text": text[:MAX_LEAD_TEXT_CHARS]}

    def best_area(self) -> str:
        """The most specific area with enough text: "article", "main" or "page"."""
        for name in self.AREAS[:-1]:
            if len(self.text(name)) >= self.MIN_AREA_CHARS:
                return name
        return "page"

    def title(self) -> str:
        return " ".join("".join(self._title).split())

    def text(self, area: str = "page") -> str:
        return _tidy("".join(self._areas[area].parts))

    def leads(self, area: str = "page") -> list[dict[str, str]]:
        return list(self._areas[area].links.values())
