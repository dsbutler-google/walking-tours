"""Integration tests for configuration, Flask API endpoints, SSE stream, and pipeline guards."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncGenerator
from types import SimpleNamespace
from unittest.mock import MagicMock

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from walking_tours.agents.pipeline import (
    _enforce_note_word_bounds,
    _finalize_route_after_loop_callback,
    run_walking_tour_pipeline,
)
from walking_tours.app import create_app
from walking_tours.config import AppConfig
from walking_tours.models import (
    POI,
    ComputedRoute,
    DurationValidation,
    LatLng,
    RouteStep,
    SafetyValidation,
    TourRequest,
    TourResult,
    TourStop,
)
from walking_tours.services.wikipedia_client import WikipediaSummary


def _sample_result(req: TourRequest) -> TourResult:
    note_text = " ".join(["landmark"] * 130)
    return TourResult(
        request=req,
        discovered_poi_count=24,
        encoded_polyline="encoded_test_polyline",
        total_distance_meters=4200,
        walking_duration_seconds=3300,
        walking_minutes=55.0,
        stops=[
            TourStop(
                order=1,
                place_id="stop_1",
                name="Sample Historic Bridge",
                lat=req.start_lat + 0.003,
                lng=req.start_lng + 0.003,
                category="architectural_site",
                location_cluster="NE Quadrant",
                significance_score=9,
                significance_reason="Iconic river crossing.",
                historical_note=note_text,
                note_word_count=130,
                wikipedia_url="https://en.wikipedia.org/wiki/Sample",
                sources=["wikipedia", "google_places"],
            )
        ],
        warnings=["Walking directions are in beta. Use caution – This route may be missing sidewalks or pedestrian paths."],
        duration_validation=DurationValidation(
            is_valid=True,
            target_minutes=req.duration_minutes,
            walking_minutes=55.0,
            delta_minutes=-5.0,
            feedback="Within budget.",
        ),
        safety_validation=SafetyValidation(
            is_safe=True,
            uses_footpaths=True,
            flagged_segments=[],
            beta_notices=["Walking directions are in beta."],
            feedback="Uses footpaths.",
        ),
        agent_trace=["poi_discovery_agent", "poi_categorizer_agent"],
    )


def test_config_from_env_and_missing_keys(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_MAPS_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_MAPS_BROWSER_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_MAPS_SERVER_API_KEY", raising=False)

    cfg = AppConfig.from_env(load_dotenv_file=False)
    assert cfg.missing_required_keys() == ["GEMINI_API_KEY", "GOOGLE_MAPS_API_KEY"]

    monkeypatch.setenv("GEMINI_API_KEY", "gem-secret")
    monkeypatch.setenv("GOOGLE_MAPS_API_KEY", "maps-secret")
    cfg_ok = AppConfig.from_env(load_dotenv_file=False)
    assert cfg_ok.missing_required_keys() == []
    assert cfg_ok.google_maps_browser_api_key == "maps-secret"
    assert cfg_ok.google_maps_server_api_key == "maps-secret"


def test_flask_health_and_missing_keys_returns_503():
    cfg = AppConfig(
        gemini_api_key="",
        google_maps_api_key="",
        google_maps_browser_api_key="",
        google_maps_server_api_key="",
    )
    app = create_app(cfg)
    client = app.test_client()

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.get_json()["status"] == "missing_keys"

    index_resp = client.get("/")
    assert index_resp.status_code == 200
    assert b"API Keys Required" in index_resp.data

    gen_resp = client.post(
        "/api/tours/generate",
        json={"start_lat": 51.5, "start_lng": -0.12, "duration_minutes": 60, "circular": True},
    )
    assert gen_resp.status_code == 503
    assert "GEMINI_API_KEY" in gen_resp.get_json()["error"]


def test_flask_generate_validation_and_job_lifecycle():
    cfg = AppConfig(
        gemini_api_key="gem",
        google_maps_api_key="maps",
        google_maps_browser_api_key="maps",
        google_maps_server_api_key="maps",
    )

    def mock_runner(req, _cfg, progress_cb):
        if progress_cb:
            progress_cb("categorizing_pois", "Categorizing")
            progress_cb("generating_notes", "Writing")
        return _sample_result(req)

    app = create_app(cfg, tour_runner=mock_runner)
    client = app.test_client()

    # Invalid latitude rejected
    bad = client.post(
        "/api/tours/generate",
        json={"start_lat": 200.0, "start_lng": -0.12, "duration_minutes": 60, "circular": True},
    )
    assert bad.status_code == 400

    # Valid submission
    resp = client.post(
        "/api/tours/generate",
        json={"start_lat": 51.5074, "start_lng": -0.1278, "duration_minutes": 60, "circular": True},
    )
    assert resp.status_code == 202
    job_id = resp.get_json()["job_id"]

    # Poll until job finishes
    snapshot = None
    for _ in range(25):
        status_resp = client.get(f"/api/tours/{job_id}")
        assert status_resp.status_code == 200
        snapshot = status_resp.get_json()
        if snapshot["status"] == "completed":
            break
        time.sleep(0.05)

    assert snapshot is not None
    assert snapshot["status"] == "completed"
    assert snapshot["result"]["discovered_poi_count"] == 24
    assert snapshot["result"]["stops"][0]["note_word_count"] == 130

    # Verify SSE stream emits completed event cleanly for finished job
    sse_resp = client.get(f"/api/tours/{job_id}/events")
    assert sse_resp.status_code == 200
    assert b"event: completed" in sse_resp.data


def test_post_loop_callback_trims_oversized_route_and_note_guard_bounds():
    routes_client = MagicMock()
    trimmed_route = ComputedRoute(
        ordered_poi_ids=["p1"],
        origin=LatLng(lat=51.5, lng=-0.12),
        destination=LatLng(lat=51.5, lng=-0.12),
        circular=True,
        encoded_polyline="trimmed_poly",
        total_distance_meters=2000,
        walking_duration_seconds=1600,  # 26.7 min <= 30 min
        steps=[
            RouteStep(
                instruction="Walk along footpath",
                maneuver="STRAIGHT",
                distance_meters=2000,
                duration_seconds=1600,
                travel_mode="WALK",
            )
        ],
    )
    routes_client.compute_walking_route.return_value = trimmed_route

    overlong_route = trimmed_route.model_copy(
        update={
            "ordered_poi_ids": ["p1", "p2"],
            "walking_duration_seconds": 3600,  # 60 min > 30 min target
        }
    )

    state = {
        "tour_request": {
            "start_lat": 51.5,
            "start_lng": -0.12,
            "duration_minutes": 30,
            "circular": True,
        },
        "categorized_pois": [
            {
                "place_id": "p1",
                "name": "Near Landmark",
                "lat": 51.501,
                "lng": -0.12,
                "category": "historical_landmark",
                "location_cluster": "Central",
                "significance_score": 9,
                "significance_reason": "Major site",
                "distance_from_start_m": 200,
            },
            {
                "place_id": "p2",
                "name": "Distant Minor Stop",
                "lat": 51.53,
                "lng": -0.15,
                "category": "monument",
                "location_cluster": "NW",
                "significance_score": 4,
                "significance_reason": "Farther plaque",
                "distance_from_start_m": 3200,
            },
        ],
        "route_attempts": [
            {
                "iteration": 1,
                "ordered_poi_ids": ["p1", "p2"],
                "stop_count": 2,
                "total_significance": 13,
                "walking_minutes": 60.0,
                "safety_valid": True,
                "route_dump": overlong_route.model_dump(),
            }
        ],
        "proposed_route": overlong_route.model_dump(),
    }

    cb = _finalize_route_after_loop_callback(routes_client)
    cb(SimpleNamespace(state=state))

    assert state["final_route"]["ordered_poi_ids"] == ["p1"]
    assert state["duration_validation"]["is_valid"] is True

    # Deterministic note guardrail enforces 100-200 words without Gemini calls.
    cfg_no_key = AppConfig(
        gemini_api_key="",
        google_maps_api_key="m",
        google_maps_browser_api_key="m",
        google_maps_server_api_key="m",
    )
    note = _enforce_note_word_bounds(
        config=cfg_no_key,
        stop=state["categorized_pois"][0],
        source_ctx={
            "wikipedia_extract": "Constructed in 1742, this landmark witnessed centuries of civic history.",
            "wikipedia_url": "https://en.wikipedia.org/wiki/Near_Landmark",
            "places_editorial_summary": "A beloved historic square.",
        },
        existing_note=None,
    )
    assert 100 <= note.word_count <= 200
    assert note.sources == ["wikipedia", "google_places"]


class _ScriptedFakeLlm(BaseLlm):
    """Deterministic BaseLlm driving all 6 ADK agents through real Runner & LoopAgent."""

    model: str = "fake-gemini-2.5-flash"

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        sys_inst = ""
        if llm_request.config and llm_request.config.system_instruction:
            sys_inst = str(llm_request.config.system_instruction)

        tool_names = set()
        if llm_request.config and llm_request.config.tools:
            for t in llm_request.config.tools:
                for decl in getattr(t, "function_declarations", None) or []:
                    tool_names.add(decl.name)

        # Check if the latest content already contains a function_response from this turn.
        last_fn_response = None
        for content in reversed(llm_request.contents or []):
            for part in content.parts or []:
                if getattr(part, "function_response", None):
                    last_fn_response = part.function_response
                    break
            if last_fn_response is not None or content.role == "model":
                break

        def _fn_call(name: str, args: dict) -> LlmResponse:
            return LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_function_call(name=name, args=args)],
                ),
                partial=False,
            )

        def _text(txt: str) -> LlmResponse:
            return LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=txt)],
                ),
                partial=False,
            )

        if "discover_nearby_pois" in tool_names:
            if last_fn_response is None:
                yield _fn_call("discover_nearby_pois", {})
            else:
                yield _text("Discovered 22 nearby landmarks and scenic viewpoints.")
            return

        if "Categorize EVERY point of interest" in sys_inst:
            items = [
                {
                    "place_id": f"poi_{i}",
                    "category": "scenic_viewpoint" if i % 4 == 0 else "historical_landmark",
                    "location_cluster": "Central Heritage",
                    "significance_score": 10 if i <= 3 else 7,
                    "significance_reason": f"Historic site {i} along the riverfront.",
                }
                for i in range(1, 23)
            ]
            yield _text(json.dumps({"items": items}))
            return

        if "compute_walking_route" in tool_names:
            if last_fn_response is None:
                yield _fn_call(
                    "compute_walking_route",
                    {"selected_place_ids": ["poi_1", "poi_2", "poi_4"], "optimize_order": True},
                )
            else:
                yield _text("Planned scenic loop route through 3 top landmarks.")
            return

        if "record_duration_validation" in tool_names:
            if last_fn_response is None:
                yield _fn_call(
                    "record_duration_validation",
                    {
                        "is_valid": True,
                        "feedback": "54 minutes fits the 60-minute target walking budget.",
                        "recommended_action": "",
                    },
                )
            else:
                yield _text("Duration validated.")
            return

        if "record_safety_validation_and_check_exit" in tool_names:
            if last_fn_response is None:
                yield _fn_call(
                    "record_safety_validation_and_check_exit",
                    {
                        "is_safe": True,
                        "uses_footpaths": True,
                        "flagged_segments": [],
                        "feedback": "Route follows pedestrian footpaths and park walkways.",
                        "recommended_action": "",
                    },
                )
            else:
                yield _text("Safety validated and loop exited.")
            return

        if "fetch_poi_historical_context" in tool_names:
            if last_fn_response is None:
                yield _fn_call("fetch_poi_historical_context", {})
                return
            if last_fn_response.name == "fetch_poi_historical_context":
                note_body = " ".join(["heritage"] * 135)
                notes = [
                    {"place_id": pid, "note": note_body}
                    for pid in ["poi_1", "poi_2", "poi_4"]
                ]
                yield _fn_call("save_historical_notes", {"notes": notes})
                return
            yield _text("Generated 100-200 word historical notes for all included stops.")
            return

        yield _text("Done.")


def test_full_adk_runner_executes_all_six_agents_end_to_end():
    cfg = AppConfig(
        gemini_api_key="test-gem",
        google_maps_api_key="test-maps",
        google_maps_browser_api_key="test-maps",
        google_maps_server_api_key="test-maps",
    )

    mock_places = MagicMock()
    mock_places.discover_pois.return_value = [
        POI(
            place_id=f"poi_{i}",
            name=f"Landmark {i}",
            lat=51.5074 + i * 0.0005,
            lng=-0.1278 + i * 0.0005,
            types=["historical_landmark"],
            primary_type="historical_landmark",
            rating=4.7,
            user_rating_count=1000 - i * 10,
            editorial_summary=f"Editorial summary for Landmark {i}.",
            formatted_address=f"{i} Westminster Walk, London",
            distance_from_start_m=200 + i * 50,
            bearing_deg=45.0,
            compass_sector="NE",
        )
        for i in range(1, 23)
    ]

    mock_routes = MagicMock()
    mock_routes.compute_walking_route.return_value = ComputedRoute(
        ordered_poi_ids=["poi_1", "poi_2", "poi_4"],
        origin=LatLng(lat=51.5074, lng=-0.1278),
        destination=LatLng(lat=51.5074, lng=-0.1278),
        circular=True,
        encoded_polyline="real_runner_poly",
        total_distance_meters=4050,
        walking_duration_seconds=3240,  # 54 min
        warnings=["Walking directions are in beta. Use caution – This route may be missing sidewalks or pedestrian paths."],
        beta_notices=["Walking directions are in beta. Use caution – This route may be missing sidewalks or pedestrian paths."],
        steps=[
            RouteStep(
                instruction="Follow the Thames Path pedestrian footpath",
                maneuver="STRAIGHT",
                distance_meters=1200,
                duration_seconds=900,
                travel_mode="WALK",
            )
        ],
    )

    mock_wiki = MagicMock()
    mock_wiki.lookup_poi.return_value = WikipediaSummary(
        title="Landmark History",
        description="Historic site in London",
        extract="Built in 1820, this monument shaped the skyline of Westminster.",
        url="https://en.wikipedia.org/wiki/Landmark_History",
    )

    stages_seen: list[str] = []
    result = run_walking_tour_pipeline(
        tour_request=TourRequest(
            start_lat=51.5074,
            start_lng=-0.1278,
            duration_minutes=60,
            circular=True,
        ),
        config=cfg,
        progress_callback=lambda stage, _detail: stages_seen.append(stage),
        places_client=mock_places,
        routes_client=mock_routes,
        wikipedia_client=mock_wiki,
        model_override=_ScriptedFakeLlm(),
    )

    assert result.discovered_poi_count == 22
    assert result.encoded_polyline == "real_runner_poly"
    assert result.walking_minutes == 54.0
    assert len(result.stops) == 3
    assert all(100 <= s.note_word_count <= 200 for s in result.stops)
    assert all("wikipedia" in s.sources for s in result.stops)
    assert result.duration_validation.is_valid is True
    assert result.safety_validation.is_safe is True
    assert result.safety_validation.uses_footpaths is True
    assert stages_seen == [
        "discovering_pois",
        "categorizing_pois",
        "planning_route",
        "validating_duration",
        "validating_safety",
        "generating_notes",
    ]

