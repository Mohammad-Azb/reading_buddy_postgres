"""
CONCEPT: Tools
--------------
Three tools are bound to the LLM:

1. search_web      - scrapes DuckDuckGo's HTML results page. No API key needed.
2. scrape_page     - fetches a real URL (e.g. one from search_web) and pulls
                     out readable text. This is the literal "web scraping" piece.
3. propose_memory  - a *deliberately inert* tool. The LLM calls it when the
                     reader states something lasting about their reading life,
                     but its Python body never runs: the graph intercepts this
                     tool call and routes to a human-in-the-loop node instead
                     (see graph.py). The call itself is the signal.
"""
from typing import Literal

import requests
from bs4 import BeautifulSoup
from langchain_core.tools import tool

HEADERS = {"User-Agent": "Mozilla/5.0 (LangGraph learning project)"}


@tool
def search_web(query: str) -> str:
    """Search the web (DuckDuckGo) for books, authors, series, reviews or
    'books like X' lists. Returns a short list of titles, snippets and URLs.
    Use this before scrape_page when you don't have a URL yet."""
    try:
        resp = requests.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query},
            headers=HEADERS,
            timeout=10,
        )
        resp.raise_for_status()
    except requests.RequestException as e:
        return f"Search failed: {e}"

    soup = BeautifulSoup(resp.text, "html.parser")
    results = []
    for block in soup.select(".result__body")[:5]:
        title_tag = block.select_one(".result__a")
        snippet_tag = block.select_one(".result__snippet")
        if not title_tag:
            continue
        title = title_tag.get_text(strip=True)
        url = title_tag.get("href", "")
        snippet = snippet_tag.get_text(strip=True) if snippet_tag else ""
        results.append(f"- {title}\n  {snippet}\n  {url}")

    if not results:
        return f"No results found for '{query}'."
    return "\n\n".join(results)


@tool
def scrape_page(url: str) -> str:
    """Fetch a web page by URL and extract its main readable text (headings
    and paragraphs). Use this to read a book's description, a review, an
    author bio or a reading list that search_web surfaced."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        resp.raise_for_status()
    except requests.RequestException as e:
        return f"Could not fetch {url}: {e}"

    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    chunks = [
        el.get_text(" ", strip=True)
        for el in soup.find_all(["h1", "h2", "h3", "li", "p"])
    ]
    text = "\n".join(c for c in chunks if len(c) > 20)
    return text[:3000] if text else "No readable content found on that page."


@tool
def propose_memory(
    kind: Literal["likes", "dislikes", "has_read", "want_to_read", "goal"],
    item: str,
) -> str:
    """Call this when the reader clearly states something lasting about their
    reading life, so it can be remembered next time:
      likes / dislikes  - a specific book, author or genre they like or dislike
      has_read          - a book they have finished
      want_to_read      - a book they plan to read
      goal              - a reading goal (e.g. '20 books this year')
    `item` is the book, author, genre or goal text.
    IMPORTANT: this requires human approval before anything is saved —
    do not call any other tool in the same turn as this one."""
    # Never actually executed: graph.py routes this call to a
    # human-in-the-loop node instead of the normal tool executor.
    return "pending human review"


SEARCH_TOOLS = [search_web, scrape_page]
ALL_TOOLS = [search_web, scrape_page, propose_memory]
