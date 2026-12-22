"""Wikipedia API client for grounding historical notes in encyclopedic facts."""

from __future__ import annotations

import re
import urllib.parse
from dataclasses import dataclass

import requests

from walking_tours.services.places_client import haversine_meters

WIKIPEDIA_ACTION_API = "https://en.wikipedia.org/w/api.php"
WIKIPEDIA_REST_SUMMARY = "https://en.wikipedia.org/api/rest_v1/page/summary/"
USER_AGENT = "ScenicWalkingToursADK/1.0 (https://github.com/example/walking-tours)"


@dataclass(frozen=True)
class WikipediaSummary:
    """Extracted Wikipedia context for a point of interest."""

    title: str
    description: str
    extract: str
    url: str


def _tokenize(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", text.lower())
        if len(tok) > 2 and tok not in {"the", "and", "park", "house", "museum"}
    }


def _name_similarity(poi_name: str, wiki_title: str) -> float:
    a = _tokenize(poi_name)
    b = _tokenize(wiki_title)
    if not a or not b:
        return 0.0
    if poi_name.lower() in wiki_title.lower() or wiki_title.lower() in poi_name.lower():
        return 0.95
    return len(a & b) / len(a | b)


class WikipediaClient:
    """Lightweight Wikipedia GeoSearch + REST Summary client (no API key required)."""

    def __init__(
        self,
        *,
        timeout_seconds: int = 8,
        session: requests.Session | None = None,
    ) -> None:
        self._timeout = timeout_seconds
        self._session = session or requests.Session()
        self._headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}

    def lookup_poi(self, name: str, lat: float, lng: float) -> WikipediaSummary | None:
        """Find the closest matching Wikipedia article for a landmark and return its summary."""
        title = self._find_best_title(name, lat, lng)
        if not title:
            return None
        return self._fetch_summary(title, lat, lng)

    def _find_best_title(self, name: str, lat: float, lng: float) -> str | None:
        # 1. GeoSearch near the POI coordinates to prefer geographically verified matches.
        try:
            geo_resp = self._session.get(
                WIKIPEDIA_ACTION_API,
                params={
                    "action": "query",
                    "list": "geosearch",
                    "gscoord": f"{lat}|{lng}",
                    "gsradius": 450,
                    "gslimit": 10,
                    "format": "json",
                },
                headers=self._headers,
                timeout=self._timeout,
            )
            if geo_resp.status_code == 200:
                candidates = geo_resp.json().get("query", {}).get("geosearch", [])
                best_title = None
                best_score = 0.0
                for item in candidates:
                    title = str(item.get("title") or "")
                    sim = _name_similarity(name, title)
                    if sim >= 0.45 and sim > best_score:
                        best_score = sim
                        best_title = title
                if best_title:
                    return best_title
        except requests.RequestException:
            return None

        # 2. Fall back to title search and check coordinate distance if coordinates exist.
        try:
            search_resp = self._session.get(
                WIKIPEDIA_ACTION_API,
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": name,
                    "srlimit": 3,
                    "format": "json",
                },
                headers=self._headers,
                timeout=self._timeout,
            )
            if search_resp.status_code == 200:
                hits = search_resp.json().get("query", {}).get("search", [])
                for hit in hits:
                    title = str(hit.get("title") or "")
                    if _name_similarity(name, title) >= 0.35:
                        return title
        except requests.RequestException:
            return None

        return None

    def _fetch_summary(self, title: str, poi_lat: float, poi_lng: float) -> WikipediaSummary | None:
        encoded = urllib.parse.quote(title.replace(" ", "_"), safe="")
        try:
            resp = self._session.get(
                f"{WIKIPEDIA_REST_SUMMARY}{encoded}",
                headers=self._headers,
                timeout=self._timeout,
            )
            if resp.status_code != 200:
                return None
            data = resp.json()
            if data.get("type") == "disambiguation":
                return None

            coords = data.get("coordinates") or {}
            if not is_coordinate_plausible(poi_lat, poi_lng, coords.get("lat"), coords.get("lon")):
                return None

            extract = str(data.get("extract") or "").strip()
            if not extract:
                return None

            # Optionally fetch fuller intro extract when REST summary is short.
            if len(extract) < 500:
                longer = self._fetch_intro_extract(title)
                if longer and len(longer) > len(extract):
                    extract = longer[:1800]

            page_url = (
                ((data.get("content_urls") or {}).get("desktop") or {}).get("page")
                or f"https://en.wikipedia.org/wiki/{encoded}"
            )
            return WikipediaSummary(
                title=str(data.get("title") or title),
                description=str(data.get("description") or "").strip(),
                extract=extract[:1800],
                url=str(page_url),
            )
        except requests.RequestException:
            return None

    def _fetch_intro_extract(self, title: str) -> str | None:
        try:
            resp = self._session.get(
                WIKIPEDIA_ACTION_API,
                params={
                    "action": "query",
                    "prop": "extracts",
                    "exintro": 1,
                    "explaintext": 1,
                    "titles": title,
                    "format": "json",
                },
                headers=self._headers,
                timeout=self._timeout,
            )
            if resp.status_code != 200:
                return None
            pages = resp.json().get("query", {}).get("pages", {})
            for page in pages.values():
                text = str(page.get("extract") or "").strip()
                if text:
                    return text
        except requests.RequestException:
            return None
        return None


def is_coordinate_plausible(
    poi_lat: float, poi_lng: float, wiki_lat: float | None, wiki_lng: float | None
) -> bool:
    """Ensure a title-matched Wikipedia page isn't an unrelated distant location."""
    if wiki_lat is None or wiki_lng is None:
        return True
    return haversine_meters(poi_lat, poi_lng, wiki_lat, wiki_lng) <= 3000
