from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import re
from typing import Iterable
from urllib.parse import urldefrag, urljoin, urlparse, urlunparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup


@dataclass
class Page:
    url: str
    title: str
    text: str
    links: list[str]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def normalize_url(url: str) -> str:
    url, _ = urldefrag(url.strip())
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    host = parsed.netloc.lower()
    path = re.sub(r"/{2,}", "/", parsed.path or "/")
    if path != "/" and path.endswith("/"):
        path = path[:-1]
    return urlunparse((scheme, host, path, "", parsed.query, ""))


def _extract_text(html: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    for element in soup(["script", "style", "noscript", "svg", "form", "nav", "footer", "header"]):
        element.decompose()
    main = soup.select_one("main, article, div.body, div[role='main']") or soup.body or soup
    title = (soup.title.get_text(" ", strip=True) if soup.title else "Untitled").strip()
    lines: list[str] = []
    for element in main.find_all(["h1", "h2", "h3", "h4", "p", "li", "pre", "td", "th"]):
        text = re.sub(r"\s+", " ", element.get_text(" ", strip=True)).strip()
        if text and (not lines or lines[-1] != text):
            lines.append(text)
    return title, "\n".join(lines)


class WebsiteCrawler:
    def __init__(self, *, user_agent: str = "website-grounded-rag-agent/0.1", timeout: int = 20) -> None:
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": user_agent})
        self.timeout = timeout
        self._robots: dict[str, RobotFileParser] = {}

    def _allowed_by_robots(self, url: str) -> bool:
        parsed = urlparse(url)
        root = f"{parsed.scheme}://{parsed.netloc}"
        if root not in self._robots:
            parser = RobotFileParser(f"{root}/robots.txt")
            try:
                parser.read()
            except Exception:
                # If robots.txt is unavailable, the site is still publicly fetchable.
                return True
            self._robots[root] = parser
        return self._robots[root].can_fetch(self.session.headers["User-Agent"], url)

    def crawl(self, seed_url: str, *, max_pages: int = 20, scope_prefix: str = "/") -> list[Page]:
        seed_url = normalize_url(seed_url)
        seed = urlparse(seed_url)
        host = seed.netloc
        queue: deque[str] = deque([seed_url])
        queued = {seed_url}
        pages: list[Page] = []

        while queue and len(pages) < max_pages:
            url = queue.popleft()
            parsed = urlparse(url)
            if parsed.netloc != host or not parsed.path.startswith(scope_prefix):
                continue
            if not self._allowed_by_robots(url):
                continue
            try:
                response = self.session.get(url, timeout=self.timeout)
                response.raise_for_status()
            except requests.RequestException:
                continue
            content_type = response.headers.get("content-type", "").lower()
            if "text/html" not in content_type:
                continue
            title, text = _extract_text(response.text)
            if len(text) < 300:
                continue
            links: list[str] = []
            soup = BeautifulSoup(response.text, "html.parser")
            for anchor in soup.select("a[href]"):
                candidate = normalize_url(urljoin(url, anchor["href"]))
                candidate_parsed = urlparse(candidate)
                if (
                        candidate_parsed.scheme in {"http", "https"}
                        and candidate_parsed.netloc == host
                        and candidate_parsed.path.startswith(scope_prefix)
                        and candidate not in queued
                ):
                    queued.add(candidate)
                    links.append(candidate)
                    queue.append(candidate)
            pages.append(Page(url=url, title=title, text=text, links=links))
        return pages


def save_pages(path: Path, pages: Iterable[Page]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for page in pages:
            handle.write(json.dumps(page.to_dict(), ensure_ascii=False) + "\n")


def load_pages(path: Path) -> list[Page]:
    return [Page(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
