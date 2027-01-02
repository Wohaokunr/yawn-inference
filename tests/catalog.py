"""An independent web catalog. Uses only the public search types."""

import httpx

from yawn_inference import Hit, SearchResult, Source


async def lookup(http: httpx.AsyncClient, query: str, limit: int) -> SearchResult:
    response = await http.post("/lookup", json={"terms": query, "take": limit})
    response.raise_for_status()
    data = response.json()
    hits = tuple(
        Hit(Source(url, title, excerpt), ()) for title, url, excerpt in data["pages"]
    )
    return SearchResult(hits, {"catalog_units": data["cost"]} if "cost" in data else {})
