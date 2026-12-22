"""Google Routes API v2 client for computing pedestrian walking routes."""

from __future__ import annotations

from typing import Any

import requests

from walking_tours.models import (
    POI,
    ComputedRoute,
    LatLng,
    RouteLegSummary,
    RouteStep,
)
from walking_tours.services.places_client import MapsAPIError

COMPUTE_ROUTES_URL = "https://routes.googleapis.com/directions/v2:computeRoutes"

ROUTES_FIELD_MASK = ",".join([
    "routes.duration",
    "routes.distanceMeters",
    "routes.polyline.encodedPolyline",
    "routes.optimizedIntermediateWaypointIndex",
    "routes.warnings",
    "routes.legs.distanceMeters",
    "routes.legs.duration",
    "routes.legs.steps.distanceMeters",
    "routes.legs.steps.staticDuration",
    "routes.legs.steps.navigationInstruction",
    "routes.legs.steps.travelMode",
])


def parse_google_duration_seconds(raw_duration: str | None) -> int:
    """Convert Routes API duration string like '1842s' into integer seconds."""
    if not raw_duration:
        return 0
    cleaned = raw_duration.strip().rstrip("s")
    try:
        return int(round(float(cleaned)))
    except ValueError:
        return 0


def _split_warnings(raw_warnings: list[str]) -> tuple[list[str], list[str]]:
    """Separate Google's standard walking beta disclaimer from other route warnings."""
    beta_notices: list[str] = []
    other_warnings: list[str] = []
    for warning in raw_warnings:
        lower = warning.lower()
        if "walking directions are in beta" in lower or "may be missing sidewalks" in lower:
            beta_notices.append(warning)
        else:
            other_warnings.append(warning)
    return beta_notices, other_warnings


class RoutesClient:
    """Wrapper around Google Maps Routes API v2 (computeRoutes) for WALK mode."""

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

    @staticmethod
    def _waypoint_payload(lat: float, lng: float) -> dict[str, Any]:
        return {"location": {"latLng": {"latitude": lat, "longitude": lng}}}

    def compute_walking_route(
        self,
        *,
        start: LatLng,
        stops: list[POI],
        circular: bool,
        optimize_order: bool = True,
    ) -> ComputedRoute:
        """Compute a WALK route from start through selected POIs."""
        if not stops:
            raise ValueError("At least one POI stop is required to compute a walking route.")

        if circular:
            destination_latlng = start
            intermediate_pois = list(stops)
            terminal_stop: POI | None = None
        else:
            terminal_stop = stops[-1]
            destination_latlng = LatLng(lat=terminal_stop.lat, lng=terminal_stop.lng)
            intermediate_pois = list(stops[:-1])

        # Google Routes API limits intermediate waypoints to 25 (keep <= 20 for reliability).
        if len(intermediate_pois) > 20:
            intermediate_pois = intermediate_pois[:20]

        payload: dict[str, Any] = {
            "origin": self._waypoint_payload(start.lat, start.lng),
            "destination": self._waypoint_payload(destination_latlng.lat, destination_latlng.lng),
            "travelMode": "WALK",
            "polylineEncoding": "ENCODED_POLYLINE",
            "computeAlternativeRoutes": False,
            "languageCode": "en-US",
        }
        if intermediate_pois:
            payload["intermediates"] = [
                self._waypoint_payload(p.lat, p.lng) for p in intermediate_pois
            ]
            if optimize_order and len(intermediate_pois) >= 2:
                payload["optimizeWaypointOrder"] = True

        headers = {
            "Content-Type": "application/json",
            "X-Goog-Api-Key": self._api_key,
            "X-Goog-FieldMask": ROUTES_FIELD_MASK,
        }

        response = self._session.post(
            COMPUTE_ROUTES_URL,
            headers=headers,
            json=payload,
            timeout=self._timeout,
        )
        if response.status_code != 200:
            raise MapsAPIError(
                f"Google Routes API error ({response.status_code}): {response.text[:300]}"
            )

        routes = response.json().get("routes", [])
        if not routes:
            raise MapsAPIError("Google Routes API returned no walkable route for these stops.")

        route = routes[0]
        ordered_intermediates = self._apply_optimized_indices(
            intermediate_pois, route.get("optimizedIntermediateWaypointIndex")
        )
        ordered_stops = (
            ordered_intermediates if circular else [*ordered_intermediates, terminal_stop]
        )
        ordered_poi_ids = [poi.place_id for poi in ordered_stops if poi is not None]

        # Build human-readable leg labels matching Google's legs array.
        point_names = ["Start", *[p.name for p in ordered_stops if p is not None]]
        if circular:
            point_names.append("Start")

        steps: list[RouteStep] = []
        legs_summary: list[RouteLegSummary] = []
        for idx, leg in enumerate(route.get("legs", [])):
            from_name = point_names[idx] if idx < len(point_names) else f"Stop {idx}"
            to_name = (
                point_names[idx + 1] if idx + 1 < len(point_names) else f"Stop {idx + 1}"
            )
            legs_summary.append(
                RouteLegSummary(
                    from_name=from_name,
                    to_name=to_name,
                    distance_meters=int(leg.get("distanceMeters") or 0),
                    duration_seconds=parse_google_duration_seconds(leg.get("duration")),
                )
            )
            for raw_step in leg.get("steps", []):
                nav = raw_step.get("navigationInstruction") or {}
                steps.append(
                    RouteStep(
                        instruction=str(nav.get("instructions") or "").strip(),
                        maneuver=str(nav.get("maneuver") or "").strip(),
                        distance_meters=int(raw_step.get("distanceMeters") or 0),
                        duration_seconds=parse_google_duration_seconds(
                            raw_step.get("staticDuration")
                        ),
                        travel_mode=str(raw_step.get("travelMode") or "WALK"),
                    )
                )

        raw_warnings = [str(w) for w in (route.get("warnings") or []) if str(w).strip()]
        beta_notices, non_beta_warnings = _split_warnings(raw_warnings)

        return ComputedRoute(
            ordered_poi_ids=ordered_poi_ids,
            origin=start,
            destination=destination_latlng,
            circular=circular,
            encoded_polyline=str((route.get("polyline") or {}).get("encodedPolyline") or ""),
            total_distance_meters=int(route.get("distanceMeters") or 0),
            walking_duration_seconds=parse_google_duration_seconds(route.get("duration")),
            warnings=non_beta_warnings + beta_notices,
            beta_notices=beta_notices,
            steps=steps,
            legs_summary=legs_summary,
        )

    @staticmethod
    def _apply_optimized_indices(
        intermediates: list[POI], optimized_indices: list[int] | None
    ) -> list[POI]:
        if not optimized_indices or len(optimized_indices) != len(intermediates):
            return list(intermediates)
        if sorted(optimized_indices) != list(range(len(intermediates))):
            return list(intermediates)
        return [intermediates[i] for i in optimized_indices]
