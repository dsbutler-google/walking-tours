"""ADK FunctionTool definitions and deterministic validators for walking tour agents."""

from __future__ import annotations

import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from google.adk.tools import ToolContext
from pydantic import BaseModel, Field

from walking_tours.config import AppConfig
from walking_tours.models import (
    POI,
    CategorizedPOI,
    ComputedRoute,
    DurationValidation,
    HistoricalNote,
    LatLng,
    POICategory,
    SafetyValidation,
    TourRequest,
)
from walking_tours.services.places_client import MapsAPIError, PlacesClient
from walking_tours.services.routes_client import RoutesClient
from walking_tours.services.wikipedia_client import WikipediaClient

MIN_NOTE_WORDS = 100
MAX_NOTE_WORDS = 200

_HAZARD_RE = re.compile(
    r"\b(motorway|freeway|interstate|expressway|on-ramp|off-ramp|highway ramp|no pedestrians)\b",
    re.IGNORECASE,
)


class NoteItem(BaseModel):
    """Single POI historical note payload passed by the Historical Notes Agent."""

    place_id: str = Field(..., description="Exact place_id of the stop.")
    note: str = Field(..., description="Engaging historical narrative between 100 and 200 words.")


class CategorizedAnnotation(BaseModel):
    """Compact categorization output produced per discovered POI."""

    place_id: str
    category: POICategory
    location_cluster: str
    significance_score: int = Field(..., ge=1, le=10)
    significance_reason: str


class CategorizedPOIList(BaseModel):
    """Structured output schema for poi_categorizer_agent."""

    items: list[CategorizedAnnotation]


def count_words(text: str) -> int:
    """Count whitespace-delimited words in a historical note."""
    return len(re.findall(r"\S+", (text or "").strip()))


def infer_fallback_category(poi: dict[str, Any]) -> POICategory:
    """Map Google Places types to a supported POICategory when an item needs fallback."""
    types = set(poi.get("types") or [])
    primary = str(poi.get("primary_type") or "")
    all_types = types | {primary}
    if all_types & {"observation_deck", "hiking_area", "scenic_spot"}:
        return "scenic_viewpoint"
    if all_types & {"park", "garden", "botanical_garden", "national_park", "state_park"}:
        return "park_garden"
    if all_types & {"museum", "art_gallery"}:
        return "museum_cultural"
    if "monument" in all_types:
        return "monument"
    if "plaza" in all_types:
        return "architectural_site"
    return "historical_landmark"


def merge_categorized_pois(
    discovered_raw: list[dict[str, Any]],
    payload_raw: Any,
) -> list[dict[str, Any]]:
    """Combine raw Places metadata with categorizer annotations, filling any omissions."""
    annotations_by_id: dict[str, dict[str, Any]] = {}

    parsed_payload: Any = payload_raw
    if isinstance(payload_raw, BaseModel):
        parsed_payload = payload_raw.model_dump()
    elif isinstance(payload_raw, str):
        try:
            parsed_payload = json.loads(payload_raw)
        except json.JSONDecodeError:
            parsed_payload = {}

    raw_items: list[dict[str, Any]] = []
    if isinstance(parsed_payload, dict):
        raw_items = list(parsed_payload.get("items") or [])
    elif isinstance(parsed_payload, list):
        raw_items = list(parsed_payload)

    for item in raw_items:
        if isinstance(item, BaseModel):
            item = item.model_dump()
        if isinstance(item, dict) and item.get("place_id"):
            annotations_by_id[str(item["place_id"])] = item

    merged: list[dict[str, Any]] = []
    for raw in discovered_raw:
        pid = str(raw["place_id"])
        ann = annotations_by_id.get(pid) or {}
        rating = float(raw.get("rating") or 4.2)
        reviews = int(raw.get("user_rating_count") or 0)
        default_score = max(3, min(9, int(round(rating * 1.1 + min(3.0, math.log1p(reviews) * 0.45)))))

        score = ann.get("significance_score", default_score)
        try:
            score_int = max(1, min(10, int(score)))
        except (TypeError, ValueError):
            score_int = default_score

        category = ann.get("category") or infer_fallback_category(raw)
        if category not in {
            "historical_landmark",
            "monument",
            "scenic_viewpoint",
            "museum_cultural",
            "park_garden",
            "architectural_site",
        }:
            category = infer_fallback_category(raw)

        sector = str(raw.get("compass_sector") or "Central")
        cluster = str(ann.get("location_cluster") or f"{sector} Sector").strip()
        reason = str(
            ann.get("significance_reason")
            or f"Notable {category.replace('_', ' ')} located in the {sector} sector."
        ).strip()

        enriched = CategorizedPOI(
            **raw,
            category=category,
            location_cluster=cluster,
            significance_score=score_int,
            significance_reason=reason,
        )
        merged.append(enriched.model_dump())

    merged.sort(
        key=lambda item: (item["significance_score"], item.get("user_rating_count", 0)),
        reverse=True,
    )
    return merged


def evaluate_duration_bounds(
    *,
    target_minutes: int,
    walking_seconds: int,
    unused_poi_count: int,
    iteration: int,
) -> tuple[bool, float, float, str, str]:
    """Deterministically assess whether pure walking duration matches target budget."""
    walking_minutes = round(walking_seconds / 60.0, 1)
    delta_minutes = round(walking_minutes - target_minutes, 1)
    max_allowed = max(target_minutes * 1.08, target_minutes + 5.0)
    min_desired = target_minutes * 0.60

    if walking_minutes > max_allowed:
        over_by = round(walking_minutes - target_minutes, 1)
        return (
            False,
            walking_minutes,
            delta_minutes,
            f"Walking duration ({walking_minutes} min) exceeds target ({target_minutes} min) by {over_by} min.",
            "Remove 1 to 3 furthest or lowest-significance stops and recompute the walking route.",
        )

    if walking_minutes < min_desired and unused_poi_count > 0 and iteration < 3:
        under_by = round(target_minutes - walking_minutes, 1)
        return (
            False,
            walking_minutes,
            delta_minutes,
            f"Walking duration ({walking_minutes} min) is {under_by} min shorter than target ({target_minutes} min) and additional POIs remain unused.",
            "Add 1 to 3 nearby high-significance landmarks or viewpoints to better utilize the walk duration.",
        )

    return (
        True,
        walking_minutes,
        delta_minutes,
        f"Walking duration ({walking_minutes} min) fits within target ({target_minutes} min).",
        "",
    )


def analyze_route_safety(route: ComputedRoute) -> tuple[bool, bool, list[str]]:
    """Inspect step instructions, travel modes, and non-beta warnings for footpath safety."""
    flagged: list[str] = []
    uses_footpaths = True

    for step in route.steps:
        if step.travel_mode.upper() != "WALK":
            uses_footpaths = False
            flagged.append(
                f"Non-walking mode ({step.travel_mode}): {step.instruction or 'segment'}"
            )
            continue

        maneuver = step.maneuver.upper()
        instruction = step.instruction or ""
        if "FERRY" in maneuver or "ferry" in instruction.lower():
            uses_footpaths = False
            flagged.append(f"Ferry crossing detected: {instruction}")
            continue

        if _HAZARD_RE.search(instruction):
            uses_footpaths = False
            flagged.append(f"Unsafe roadway instruction: {instruction}")

    beta_set = set(route.beta_notices)
    for warning in route.warnings:
        if warning not in beta_set:
            flagged.append(f"Route warning: {warning}")

    is_safe = len(flagged) == 0 and uses_footpaths
    return is_safe, uses_footpaths, flagged


def select_best_route_attempt(
    attempts: list[dict[str, Any]],
    target_minutes: int,
) -> dict[str, Any] | None:
    """Select the highest-scoring route attempt across loop iterations."""
    if not attempts:
        return None
    max_allowed = max(target_minutes * 1.08, target_minutes + 5.0)

    def rank_key(attempt: dict[str, Any]) -> tuple[int, int, int, float]:
        safe_ok = int(bool(attempt.get("safety_valid", True)))
        walk_min = float(attempt.get("walking_minutes", 0.0))
        duration_ok = int(walk_min <= max_allowed)
        score = int(attempt.get("total_significance", 0)) + int(attempt.get("stop_count", 0)) * 3
        closeness = -abs(walk_min - target_minutes)
        return (safe_ok, duration_ok, score, closeness)

    return max(attempts, key=rank_key)


class WalkingTourToolbox:
    """Request-scoped ADK toolset bound to Places, Routes, and Wikipedia clients."""

    def __init__(
        self,
        *,
        config: AppConfig,
        places_client: PlacesClient,
        routes_client: RoutesClient,
        wikipedia_client: WikipediaClient,
    ) -> None:
        self._config = config
        self._places_client = places_client
        self._routes_client = routes_client
        self._wikipedia_client = wikipedia_client

    def discover_nearby_pois(
        self,
        tool_context: ToolContext,
        radius_override_m: int | None = None,
    ) -> dict[str, Any]:
        """Discover 20-30 nearby landmarks, parks, monuments, and scenic viewpoints.

        Args:
            radius_override_m: Optional search radius override in meters (up to 15000).
        """
        req = TourRequest.model_validate(tool_context.state["tour_request"])
        clamped_radius = (
            max(500, min(int(radius_override_m), 15000))
            if radius_override_m is not None
            else None
        )
        pois = self._places_client.discover_pois(
            req.start_lat,
            req.start_lng,
            duration_minutes=req.duration_minutes,
            circular=req.circular,
            radius_override_m=clamped_radius,
            min_count=20,
            max_count=30,
        )
        tool_context.state["discovered_pois"] = [poi.model_dump() for poi in pois]
        return {
            "count": len(pois),
            "target_range": "20-30",
            "sample_pois": [
                {
                    "place_id": p.place_id,
                    "name": p.name,
                    "distance_from_start_m": p.distance_from_start_m,
                    "compass_sector": p.compass_sector,
                    "primary_type": p.primary_type,
                }
                for p in pois[:10]
            ],
        }

    def compute_walking_route(
        self,
        tool_context: ToolContext,
        selected_place_ids: list[str],
        optimize_order: bool = True,
    ) -> dict[str, Any]:
        """Compute a pedestrian WALK route through the chosen ordered POI IDs.

        Args:
            selected_place_ids: Ordered list of POI place_ids to visit. For one-way routes,
                put the intended final destination landmark last.
            optimize_order: Whether Google Routes may optimize intermediate stop order.
        """
        req = TourRequest.model_validate(tool_context.state["tour_request"])
        raw_catalog = (
            tool_context.state.get("categorized_pois")
            or tool_context.state.get("discovered_pois")
            or []
        )
        catalog_by_id = {str(item["place_id"]): item for item in raw_catalog}

        seen: set[str] = set()
        selected_pois: list[POI] = []
        for pid in selected_place_ids:
            if pid in catalog_by_id and pid not in seen:
                seen.add(pid)
                selected_pois.append(POI.model_validate(catalog_by_id[pid]))

        if not selected_pois:
            return {
                "error": "No valid place_ids matched categorized_pois. Provide exact place_id strings."
            }

        # Enforce Routes API intermediate cap (<= 20 intermediates).
        max_stops = 20 if req.circular else 21
        if len(selected_pois) > max_stops:
            selected_pois = selected_pois[:max_stops]

        try:
            computed = self._routes_client.compute_walking_route(
                start=LatLng(lat=req.start_lat, lng=req.start_lng),
                stops=selected_pois,
                circular=req.circular,
                optimize_order=optimize_order,
            )
        except MapsAPIError as exc:
            return {"error": str(exc)}

        route_dump = computed.model_dump()
        tool_context.state["proposed_route"] = route_dump
        tool_context.state["proposed_route_summary"] = {
            "ordered_poi_ids": computed.ordered_poi_ids,
            "circular": computed.circular,
            "total_distance_meters": computed.total_distance_meters,
            "walking_minutes": round(computed.walking_duration_seconds / 60.0, 1),
            "target_minutes": req.duration_minutes,
            "warnings": computed.warnings,
            "beta_notices": computed.beta_notices,
            "legs_summary": [leg.model_dump() for leg in computed.legs_summary],
            "steps": [
                {
                    "instruction": s.instruction,
                    "maneuver": s.maneuver,
                    "travel_mode": s.travel_mode,
                    "distance_meters": s.distance_meters,
                }
                for s in computed.steps[:40]
            ],
        }

        total_sig = sum(
            int(catalog_by_id[pid].get("significance_score", 5))
            for pid in computed.ordered_poi_ids
            if pid in catalog_by_id
        )
        walking_minutes = round(computed.walking_duration_seconds / 60.0, 1)

        attempts = list(tool_context.state.get("route_attempts") or [])
        attempts.append(
            {
                "iteration": len(attempts) + 1,
                "ordered_poi_ids": computed.ordered_poi_ids,
                "stop_count": len(computed.ordered_poi_ids),
                "total_significance": total_sig,
                "walking_minutes": walking_minutes,
                "total_distance_meters": computed.total_distance_meters,
                "duration_valid": False,
                "safety_valid": False,
                "route_dump": route_dump,
            }
        )
        tool_context.state["route_attempts"] = attempts

        return {
            "iteration": len(attempts),
            "ordered_poi_ids": computed.ordered_poi_ids,
            "stop_count": len(computed.ordered_poi_ids),
            "total_significance": total_sig,
            "walking_minutes": walking_minutes,
            "target_minutes": req.duration_minutes,
            "total_distance_meters": computed.total_distance_meters,
            "warnings": computed.warnings,
            "beta_notices": computed.beta_notices,
            "legs_summary": [leg.model_dump() for leg in computed.legs_summary],
            "sample_steps": [
                {
                    "instruction": s.instruction,
                    "maneuver": s.maneuver,
                    "travel_mode": s.travel_mode,
                    "distance_meters": s.distance_meters,
                }
                for s in computed.steps[:25]
            ],
        }

    def record_duration_validation(
        self,
        tool_context: ToolContext,
        is_valid: bool,
        feedback: str,
        recommended_action: str = "",
    ) -> dict[str, Any]:
        """Validate the proposed route's pure walking duration against the requested duration.

        Args:
            is_valid: Agent assessment of whether the route fits the walking duration.
            feedback: Concise explanation of pacing and time fit.
            recommended_action: Suggested stop adjustment if invalid.
        """
        req = TourRequest.model_validate(tool_context.state["tour_request"])
        raw_route = tool_context.state.get("proposed_route")
        if not raw_route:
            validation = DurationValidation(
                is_valid=False,
                target_minutes=req.duration_minutes,
                walking_minutes=0.0,
                delta_minutes=float(-req.duration_minutes),
                feedback="No route has been computed yet.",
                recommended_action="Call compute_walking_route with selected POIs.",
            )
            tool_context.state["duration_validation"] = validation.model_dump()
            return validation.model_dump()

        route = ComputedRoute.model_validate(raw_route)
        catalog = tool_context.state.get("categorized_pois") or []
        unused_count = max(0, len(catalog) - len(route.ordered_poi_ids))
        attempts = list(tool_context.state.get("route_attempts") or [])
        iteration = len(attempts)

        det_valid, walking_minutes, delta_minutes, det_feedback, det_action = (
            evaluate_duration_bounds(
                target_minutes=req.duration_minutes,
                walking_seconds=route.walking_duration_seconds,
                unused_poi_count=unused_count,
                iteration=iteration,
            )
        )

        # Enforce hard upper bound deterministically while allowing agent nuance within bounds.
        max_allowed = max(req.duration_minutes * 1.08, req.duration_minutes + 5.0)
        final_valid = det_valid if walking_minutes > max_allowed or walking_minutes < req.duration_minutes * 0.60 else bool(is_valid and det_valid)
        if not det_valid:
            final_valid = False

        validation = DurationValidation(
            is_valid=final_valid,
            target_minutes=req.duration_minutes,
            walking_minutes=walking_minutes,
            delta_minutes=delta_minutes,
            feedback=feedback.strip() or det_feedback,
            recommended_action=recommended_action.strip() or det_action,
        )
        tool_context.state["duration_validation"] = validation.model_dump()

        if attempts:
            attempts[-1]["duration_valid"] = final_valid
            tool_context.state["route_attempts"] = attempts

        return validation.model_dump()

    def record_safety_validation_and_check_exit(
        self,
        tool_context: ToolContext,
        is_safe: bool,
        uses_footpaths: bool,
        flagged_segments: list[str],
        feedback: str,
        recommended_action: str = "",
    ) -> dict[str, Any]:
        """Validate footpath/pedestrian safety and exit the planning loop if all checks pass.

        Args:
            is_safe: Whether the route avoids dangerous non-pedestrian roads.
            uses_footpaths: Whether turn-by-turn steps use footpaths/sidewalks/walkways.
            flagged_segments: List of any unsafe segments or non-beta warnings found.
            feedback: Concise summary of route safety and footpath compliance.
            recommended_action: Suggested modification if unsafe.
        """
        raw_route = tool_context.state.get("proposed_route")
        if not raw_route:
            validation = SafetyValidation(
                is_safe=False,
                uses_footpaths=False,
                flagged_segments=["No computed route available to inspect."],
                beta_notices=[],
                feedback="No route has been computed yet.",
                recommended_action="Compute a walking route first.",
            )
            tool_context.state["safety_validation"] = validation.model_dump()
            return {"loop_exited": False, **validation.model_dump()}

        route = ComputedRoute.model_validate(raw_route)
        det_safe, det_footpaths, det_flagged = analyze_route_safety(route)

        combined_flagged = list(dict.fromkeys([*det_flagged, *[s for s in flagged_segments if s]]))
        final_safe = bool(is_safe and det_safe)
        final_footpaths = bool(uses_footpaths and det_footpaths)

        validation = SafetyValidation(
            is_safe=final_safe,
            uses_footpaths=final_footpaths,
            flagged_segments=combined_flagged,
            beta_notices=route.beta_notices,
            feedback=feedback.strip()
            or (
                "Route uses pedestrian walkways and sidewalks safely."
                if final_safe
                else "Flagged pedestrian safety issues require route adjustment."
            ),
            recommended_action=recommended_action.strip(),
        )
        tool_context.state["safety_validation"] = validation.model_dump()

        attempts = list(tool_context.state.get("route_attempts") or [])
        if attempts:
            attempts[-1]["safety_valid"] = bool(final_safe and final_footpaths)
            tool_context.state["route_attempts"] = attempts

        duration_val = tool_context.state.get("duration_validation") or {}
        duration_ok = bool(duration_val.get("is_valid"))

        should_exit = bool(duration_ok and final_safe and final_footpaths)
        if should_exit:
            tool_context.actions.escalate = True

        return {
            "loop_exited": should_exit,
            "duration_valid": duration_ok,
            **validation.model_dump(),
        }

    def fetch_poi_historical_context(self, tool_context: ToolContext) -> dict[str, Any]:
        """Load Wikipedia summaries and Google Places metadata for each included route stop."""
        final_route_raw = tool_context.state.get("final_route") or tool_context.state.get(
            "proposed_route"
        )
        if not final_route_raw:
            return {"stops": [], "error": "No finalized walking route found."}

        route = ComputedRoute.model_validate(final_route_raw)
        raw_catalog = (
            tool_context.state.get("categorized_pois")
            or tool_context.state.get("discovered_pois")
            or []
        )
        catalog_by_id = {str(item["place_id"]): item for item in raw_catalog}
        stops = [catalog_by_id[pid] for pid in route.ordered_poi_ids if pid in catalog_by_id]

        def _fetch_one(stop: dict[str, Any]) -> dict[str, Any]:
            wiki = None
            if self._config.enable_wikipedia:
                wiki = self._wikipedia_client.lookup_poi(
                    stop["name"], float(stop["lat"]), float(stop["lng"])
                )
            return {
                "place_id": stop["place_id"],
                "name": stop["name"],
                "category": stop.get("category", "historical_landmark"),
                "formatted_address": stop.get("formatted_address", ""),
                "places_editorial_summary": stop.get("editorial_summary", ""),
                "significance_reason": stop.get("significance_reason", ""),
                "wikipedia_title": wiki.title if wiki else None,
                "wikipedia_description": wiki.description if wiki else None,
                "wikipedia_extract": wiki.extract if wiki else None,
                "wikipedia_url": wiki.url if wiki else None,
            }

        with ThreadPoolExecutor(max_workers=min(6, max(1, len(stops)))) as pool:
            enriched = list(pool.map(_fetch_one, stops))

        tool_context.state["poi_historical_sources"] = {
            item["place_id"]: item for item in enriched
        }
        return {"stops": enriched}

    def save_historical_notes(
        self,
        tool_context: ToolContext,
        notes: list[NoteItem],
    ) -> dict[str, Any]:
        """Validate that every included POI has a 100-200 word historical note and store them.

        Args:
            notes: List of NoteItem objects (place_id and 100-200 word historical note).
        """
        final_route_raw = tool_context.state.get("final_route") or tool_context.state.get(
            "proposed_route"
        )
        if not final_route_raw:
            return {"saved": False, "issues": ["No finalized route found."]}

        route = ComputedRoute.model_validate(final_route_raw)
        sources_map = tool_context.state.get("poi_historical_sources") or {}

        submitted: dict[str, str] = {}
        for item in notes:
            submitted[item.place_id] = item.note.strip()

        issues: list[str] = []
        existing = dict(tool_context.state.get("historical_notes") or {})

        for pid in route.ordered_poi_ids:
            text = submitted.get(pid)
            if text is None and pid in existing:
                text = existing[pid]["note"]
            if text is None:
                issues.append(f"{pid}: missing historical note.")
                continue

            wc = count_words(text)
            if wc < MIN_NOTE_WORDS:
                issues.append(
                    f"{pid} ({sources_map.get(pid, {}).get('name', pid)}): "
                    f"too short ({wc} words; must be {MIN_NOTE_WORDS}-{MAX_NOTE_WORDS} words, add ~{MIN_NOTE_WORDS + 20 - wc} words)."
                )
            elif wc > MAX_NOTE_WORDS:
                issues.append(
                    f"{pid} ({sources_map.get(pid, {}).get('name', pid)}): "
                    f"too long ({wc} words; must be {MIN_NOTE_WORDS}-{MAX_NOTE_WORDS} words, trim ~{wc - (MAX_NOTE_WORDS - 15)} words)."
                )

            # Save valid notes incrementally so revisions only need to fix flagged items.
            if MIN_NOTE_WORDS <= wc <= MAX_NOTE_WORDS:
                src_info = sources_map.get(pid, {})
                used_sources = []
                if src_info.get("wikipedia_extract"):
                    used_sources.append("wikipedia")
                used_sources.append("google_places")
                existing[pid] = HistoricalNote(
                    place_id=pid,
                    name=str(src_info.get("name") or pid),
                    word_count=wc,
                    note=text,
                    sources=used_sources,
                    wikipedia_url=src_info.get("wikipedia_url"),
                ).model_dump()

        tool_context.state["historical_notes"] = existing
        if issues:
            return {
                "saved": False,
                "valid_count": len(existing),
                "required_count": len(route.ordered_poi_ids),
                "issues": issues,
            }

        return {
            "saved": True,
            "count": len(route.ordered_poi_ids),
        }
