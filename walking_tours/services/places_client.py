"""Google Places API (New) client for discovering nearby landmarks and viewpoints."""

from __future__ import annotations

import math
from typing import Any

import requests

from walking_tours.models import POI

SEARCH_NEARBY_URL = "https://places.googleapis.com/v1/places:searchNearby"
SEARCH_TEXT_URL = "https://places.googleapis.com/v1/places:searchText"

FIELD_MASK = ",".join([
    "places.id",
    "places.displayName",
    "places.location",
    "places.types",
    "places.primaryType",
    "places.rating",
    "places.userRatingCount",
    "places.editorialSummary",
    "places.formattedAddress",
    "places.businessStatus",
])

LANDMARK_TYPES = [
    "tourist_attraction",
    "historical_landmark",
    "historical_place",
    "cultural_landmark",
    "monument",
    "museum",
    "art_gallery",
]

SCENIC_TYPES = [
    "observation_deck",
    "park",
    "garden",
    "botanical_garden",
    "plaza",
    "hiking_area",
]

CORE_FALLBACK_TYPES = ["tourist_attraction", "museum", "park"]


class MapsAPIError(RuntimeError):
    """Raised when a Google Maps Platform API call fails."""


def haversine_meters(lat1: float, lng1: float, lat2: float, lng2: float) -> int:
    """Calculate great-circle distance between two coordinates in meters."""
    earth_radius_m = 6_371_000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lng2 - lng1)
    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    return int(round(earth_radius_m * 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))))


def bearing_degrees(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Compute initial compass bearing from point 1 to point 2 in degrees [0, 360)."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_lambda = math.radians(lng2 - lng1)
    y = math.sin(d_lambda) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(d_lambda)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def compass_sector(bearing_deg: float) -> str:
    """Map a bearing in degrees to an 8-point compass sector."""
    sectors = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    idx = int(((bearing_deg + 22.5) % 360.0) // 45.0)
    return sectors[idx]


def default_search_radius_meters(duration_minutes: int, circular: bool) -> int:
    """Scale search radius to requested walk duration and circularity."""
    walk_budget_m = duration_minutes * 75  # ~4.5 km/h pedestrian pace
    if circular:
        return max(750, min(int(walk_budget_m * 0.40), 8500))
    return max(1000, min(int(walk_budget_m * 0.85), 12000))


def _place_prominence_score(poi: POI) -> float:
    rating = poi.rating or 4.0
    reviews = math.log1p(max(0, poi.user_rating_count))
    heritage_bonus = 1.2 if any(
        t in {"historical_landmark", "historical_place", "cultural_landmark", "monument", "observation_deck"}
        for t in poi.types
    ) else 0.0
    return rating * 1.5 + reviews * 0.85 + heritage_bonus


class PlacesClient:
    """Wrapper around Google Places API (New) for discovering walkable POIs."""

    def __init__(
        self,
        api_key: str,
        *,
        timeout_seconds: int = 15,
        session: requests.Session | None = None,
    ) -> None:
        self._api_key = api_key
        self._timeout = timeout_seconds
        self._session = session or requests.Session()

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "X-Goog-Api-Key": self._api_key,
            "X-Goog-FieldMask": FIELD_MASK,
        }

    def _post_places(self, url: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
        response = self._session.post(
            url,
            headers=self._headers(),
            json=payload,
            timeout=self._timeout,
        )
        if response.status_code != 200:
            raise MapsAPIError(
                f"Google Places API error ({response.status_code}): {response.text[:300]}"
            )
        return response.json().get("places", [])

    def _search_nearby_with_fallback(
        self,
        lat: float,
        lng: float,
        radius_m: float,
        included_types: list[str],
        max_result_count: int = 20,
    ) -> list[dict[str, Any]]:
        payload = {
            "includedTypes": included_types,
            "maxResultCount": min(max_result_count, 20),
            "rankPreference": "POPULARITY",
            "locationRestriction": {
                "circle": {
                    "center": {"latitude": lat, "longitude": lng},
                    "radius": float(radius_m),
                }
            },
        }
        try:
            return self._post_places(SEARCH_NEARBY_URL, payload)
        except MapsAPIError as exc:
            # Retry once with universally supported core types if a newer Table A type is rejected.
            if "(400)" in str(exc) and included_types != CORE_FALLBACK_TYPES:
                fallback_payload = dict(payload, includedTypes=CORE_FALLBACK_TYPES)
                return self._post_places(SEARCH_NEARBY_URL, fallback_payload)
            raise

    def _search_text(self, lat: float, lng: float, radius_m: float, query: str) -> list[dict[str, Any]]:
        payload = {
            "textQuery": query,
            "maxResultCount": 20,
            "locationBias": {
                "circle": {
                    "center": {"latitude": lat, "longitude": lng},
                    "radius": float(min(radius_m, 50000.0)),
                }
            },
        }
        return self._post_places(SEARCH_TEXT_URL, payload)

    @staticmethod
    def _parse_place(raw: dict[str, Any], start_lat: float, start_lng: float) -> POI | None:
        if raw.get("businessStatus") == "CLOSED_PERMANENTLY":
            return None
        place_id = raw.get("id")
        loc = raw.get("location") or {}
        lat = loc.get("latitude")
        lng = loc.get("longitude")
        if not place_id or lat is None or lng is None:
            return None

        display_name = (raw.get("displayName") or {}).get("text", "").strip()
        if not display_name:
            return None

        dist = haversine_meters(start_lat, start_lng, lat, lng)
        bearing = bearing_degrees(start_lat, start_lng, lat, lng)
        editorial = (raw.get("editorialSummary") or {}).get("text", "").strip()

        return POI(
            place_id=place_id,
            name=display_name,
            lat=float(lat),
            lng=float(lng),
            types=list(raw.get("types") or []),
            primary_type=str(raw.get("primaryType") or ""),
            rating=raw.get("rating"),
            user_rating_count=int(raw.get("userRatingCount") or 0),
            editorial_summary=editorial,
            formatted_address=str(raw.get("formattedAddress") or ""),
            distance_from_start_m=dist,
            bearing_deg=round(bearing, 1),
            compass_sector=compass_sector(bearing),
        )

    def discover_pois(
        self,
        start_lat: float,
        start_lng: float,
        *,
        duration_minutes: int,
        circular: bool,
        radius_override_m: int | None = None,
        min_count: int = 20,
        max_count: int = 30,
    ) -> list[POI]:
        """Identify 20-30 unique nearby landmarks, parks, and scenic viewpoints."""
        radius_m = float(
            radius_override_m
            if radius_override_m is not None
            else default_search_radius_meters(duration_minutes, circular)
        )

        raw_places: list[dict[str, Any]] = []
        raw_places.extend(
            self._search_nearby_with_fallback(start_lat, start_lng, radius_m, LANDMARK_TYPES, 20)
        )
        raw_places.extend(
            self._search_nearby_with_fallback(start_lat, start_lng, radius_m, SCENIC_TYPES, 20)
        )

        deduped: dict[str, POI] = {}
        for raw in raw_places:
            parsed = self._parse_place(raw, start_lat, start_lng)
            if parsed and parsed.place_id not in deduped:
                deduped[parsed.place_id] = parsed

        # Supplement with text search if fewer than min_count unique places were found.
        if len(deduped) < min_count:
            extra_raw = self._search_text(
                start_lat,
                start_lng,
                radius_m,
                "historic landmark monument museum scenic viewpoint",
            )
            for raw in extra_raw:
                parsed = self._parse_place(raw, start_lat, start_lng)
                if parsed and parsed.place_id not in deduped:
                    deduped[parsed.place_id] = parsed

        # If still sparse, widen radius once (up to 15 km) to capture regional attractions.
        if len(deduped) < min_count and radius_m < 15000.0:
            wider_radius = min(radius_m * 1.75, 15000.0)
            for raw in self._search_nearby_with_fallback(
                start_lat, start_lng, wider_radius, CORE_FALLBACK_TYPES, 20
            ):
                parsed = self._parse_place(raw, start_lat, start_lng)
                if parsed and parsed.place_id not in deduped:
                    deduped[parsed.place_id] = parsed

        ranked = sorted(deduped.values(), key=_place_prominence_score, reverse=True)
        return ranked[:max_count]
