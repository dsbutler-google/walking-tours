"""Unit tests for ADK FunctionTools, validators, and deterministic guardrails."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from walking_tours.agents.tools import (
    NoteItem,
    WalkingTourToolbox,
    analyze_route_safety,
    count_words,
    evaluate_duration_bounds,
    merge_categorized_pois,
    select_best_route_attempt,
)
from walking_tours.config import AppConfig
from walking_tours.models import POI, ComputedRoute, LatLng, RouteStep


def _dummy_tool_context(initial_state: dict) -> SimpleNamespace:
    return SimpleNamespace(
        state=initial_state,
        actions=SimpleNamespace(escalate=False),
    )


def _words(n: int) -> str:
    return " ".join(["history"] * n)


def test_merge_categorized_pois_handles_partial_llm_output():
    discovered = [
        POI(
            place_id="p1",
            name="Abbey",
            lat=51.5,
            lng=-0.12,
            types=["historical_landmark"],
            primary_type="historical_landmark",
            rating=4.8,
            user_rating_count=12000,
            compass_sector="SW",
        ).model_dump(),
        POI(
            place_id="p2",
            name="Riverside Lookout",
            lat=51.505,
            lng=-0.11,
            types=["observation_deck"],
            primary_type="observation_deck",
            rating=4.5,
            user_rating_count=400,
            compass_sector="NE",
        ).model_dump(),
    ]
    llm_payload = {
        "items": [
            {
                "place_id": "p1",
                "category": "historical_landmark",
                "location_cluster": "SW Heritage Quarter",
                "significance_score": 10,
                "significance_reason": "Royal coronation church.",
            }
        ]
    }
    merged = merge_categorized_pois(discovered, llm_payload)
    assert len(merged) == 2
    assert merged[0]["place_id"] == "p1"
    assert merged[0]["significance_score"] == 10
    assert merged[1]["place_id"] == "p2"
    assert merged[1]["category"] == "scenic_viewpoint"


def test_evaluate_duration_bounds():
    ok, walk_min, delta, _, _ = evaluate_duration_bounds(
        target_minutes=60,
        walking_seconds=3420,  # 57 min
        unused_poi_count=10,
        iteration=1,
    )
    assert ok is True
    assert walk_min == 57.0
    assert delta == -3.0

    too_long, _, _, fb_long, _ = evaluate_duration_bounds(
        target_minutes=60,
        walking_seconds=5100,  # 85 min
        unused_poi_count=10,
        iteration=1,
    )
    assert too_long is False
    assert "exceeds" in fb_long.lower()

    too_short, _, _, fb_short, _ = evaluate_duration_bounds(
        target_minutes=60,
        walking_seconds=1200,  # 20 min
        unused_poi_count=12,
        iteration=1,
    )
    assert too_short is False
    assert "shorter" in fb_short.lower()


def test_analyze_route_safety_distinguishes_beta_notice_from_hazards():
    safe_route = ComputedRoute(
        ordered_poi_ids=["p1"],
        origin=LatLng(lat=51.5, lng=-0.12),
        destination=LatLng(lat=51.5, lng=-0.12),
        circular=True,
        encoded_polyline="poly",
        total_distance_meters=1200,
        walking_duration_seconds=900,
        warnings=[
            "Walking directions are in beta. Use caution – This route may be missing sidewalks or pedestrian paths."
        ],
        beta_notices=[
            "Walking directions are in beta. Use caution – This route may be missing sidewalks or pedestrian paths."
        ],
        steps=[
            RouteStep(
                instruction="Follow the Thames Path along Victoria Embankment",
                maneuver="STRAIGHT",
                distance_meters=500,
                duration_seconds=380,
                travel_mode="WALK",
            )
        ],
    )
    is_safe, uses_fp, flagged = analyze_route_safety(safe_route)
    assert is_safe is True
    assert uses_fp is True
    assert flagged == []

    unsafe_route = safe_route.model_copy(
        update={
            "steps": [
                RouteStep(
                    instruction="Take the motorway on-ramp toward A40",
                    maneuver="RAMP_RIGHT",
                    distance_meters=300,
                    duration_seconds=180,
                    travel_mode="WALK",
                )
            ]
        }
    )
    is_safe2, uses_fp2, flagged2 = analyze_route_safety(unsafe_route)
    assert is_safe2 is False
    assert uses_fp2 is False
    assert len(flagged2) == 1


def test_toolbox_loop_exit_and_word_count_validation():
    cfg = AppConfig(
        gemini_api_key="gkey",
        google_maps_api_key="mkey",
        google_maps_browser_api_key="mkey",
        google_maps_server_api_key="mkey",
    )
    places = MagicMock()
    routes = MagicMock()
    wiki = MagicMock()

    routes.compute_walking_route.return_value = ComputedRoute(
        ordered_poi_ids=["p1", "p2"],
        origin=LatLng(lat=51.5, lng=-0.12),
        destination=LatLng(lat=51.5, lng=-0.12),
        circular=True,
        encoded_polyline="poly",
        total_distance_meters=3800,
        walking_duration_seconds=3300,  # 55 min
        warnings=[],
        beta_notices=[],
        steps=[
            RouteStep(
                instruction="Walk through St James's Park footpath",
                maneuver="STRAIGHT",
                distance_meters=800,
                duration_seconds=600,
                travel_mode="WALK",
            )
        ],
    )
    wiki.lookup_poi.return_value = None

    tb = WalkingTourToolbox(
        config=cfg,
        places_client=places,
        routes_client=routes,
        wikipedia_client=wiki,
    )

    state = {
        "tour_request": {
            "start_lat": 51.5,
            "start_lng": -0.12,
            "duration_minutes": 60,
            "circular": True,
        },
        "categorized_pois": [
            {
                "place_id": "p1",
                "name": "Landmark 1",
                "lat": 51.501,
                "lng": -0.121,
                "category": "historical_landmark",
                "location_cluster": "NW",
                "significance_score": 9,
                "significance_reason": "Historic site",
            },
            {
                "place_id": "p2",
                "name": "Viewpoint 2",
                "lat": 51.502,
                "lng": -0.119,
                "category": "scenic_viewpoint",
                "location_cluster": "NE",
                "significance_score": 8,
                "significance_reason": "Park vista",
            },
        ],
        "route_attempts": [],
        "historical_notes": {},
    }
    ctx = _dummy_tool_context(state)

    tb.compute_walking_route(ctx, ["p1", "p2"])
    dur_res = tb.record_duration_validation(ctx, True, "Fits well")
    assert dur_res["is_valid"] is True

    safety_res = tb.record_safety_validation_and_check_exit(
        ctx,
        is_safe=True,
        uses_footpaths=True,
        flagged_segments=[],
        feedback="Uses park paths",
    )
    assert safety_res["loop_exited"] is True
    assert ctx.actions.escalate is True

    # Test historical note word bounds (100-200 words)
    tb.fetch_poi_historical_context(ctx)
    bad_save = tb.save_historical_notes(
        ctx,
        [
            NoteItem(place_id="p1", note=_words(50)),   # too short
            NoteItem(place_id="p2", note=_words(230)),  # too long
        ],
    )
    assert bad_save["saved"] is False
    assert len(bad_save["issues"]) == 2

    good_save = tb.save_historical_notes(
        ctx,
        [
            NoteItem(place_id="p1", note=_words(135)),
            NoteItem(place_id="p2", note=_words(165)),
        ],
    )
    assert good_save["saved"] is True
    assert good_save["count"] == 2
    assert count_words(state["historical_notes"]["p1"]["note"]) == 135


def test_select_best_route_attempt_prefers_safe_duration_compliant():
    attempts = [
        {"walking_minutes": 95.0, "stop_count": 10, "total_significance": 90, "safety_valid": True},
        {"walking_minutes": 56.0, "stop_count": 6, "total_significance": 54, "safety_valid": True},
        {"walking_minutes": 58.0, "stop_count": 7, "total_significance": 65, "safety_valid": False},
    ]
    best = select_best_route_attempt(attempts, target_minutes=60)
    assert best is not None
    assert best["walking_minutes"] == 56.0
