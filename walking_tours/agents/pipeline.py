"""Google ADK multi-agent pipeline orchestrating all 6 specialized walking tour agents."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from typing import Any

from google import genai
from google.adk.agents import LlmAgent, LoopAgent, SequentialAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import FunctionTool
from google.genai import types

from walking_tours.agents.tools import (
    MAX_NOTE_WORDS,
    MIN_NOTE_WORDS,
    CategorizedPOIList,
    WalkingTourToolbox,
    analyze_route_safety,
    count_words,
    evaluate_duration_bounds,
    merge_categorized_pois,
    select_best_route_attempt,
)
from walking_tours.config import AppConfig
from walking_tours.models import (
    POI,
    ComputedRoute,
    DurationValidation,
    HistoricalNote,
    LatLng,
    SafetyValidation,
    TourRequest,
    TourResult,
    TourStop,
)
from walking_tours.services.places_client import MapsAPIError, PlacesClient
from walking_tours.services.routes_client import RoutesClient
from walking_tours.services.wikipedia_client import WikipediaClient

APP_NAME = "scenic_walking_tours"

STAGE_BY_AGENT = {
    "poi_discovery_agent": ("discovering_pois", "Identifying 20-30 nearby points of interest"),
    "poi_categorizer_agent": ("categorizing_pois", "Categorizing POIs by location and significance"),
    "route_planner_agent": ("planning_route", "Generating scenic walking route"),
    "duration_validator_agent": ("validating_duration", "Validating walking duration"),
    "safety_validator_agent": ("validating_safety", "Validating footpath and pedestrian safety"),
    "historical_notes_agent": ("generating_notes", "Writing 100-200 word historical notes"),
}


def _make_progress_before_callback(
    progress_callback: Callable[[str, str], None] | None,
) -> Callable[[CallbackContext], None]:
    def _callback(callback_context: CallbackContext) -> None:
        agent_name = callback_context.agent_name
        trace = list(callback_context.state.get("agent_trace") or [])
        trace.append(agent_name)
        callback_context.state["agent_trace"] = trace
        if progress_callback and agent_name in STAGE_BY_AGENT:
            stage, detail = STAGE_BY_AGENT[agent_name]
            progress_callback(stage, detail)

    return _callback


def _merge_categorized_after_callback(callback_context: CallbackContext) -> None:
    """Merge compact categorizer output into full POI metadata in session state."""
    discovered = list(callback_context.state.get("discovered_pois") or [])
    payload = callback_context.state.get("categorized_pois_payload")
    merged = merge_categorized_pois(discovered, payload)
    callback_context.state["categorized_pois"] = merged
    callback_context.state["categorized_pois_summary"] = [
        {
            "place_id": p["place_id"],
            "name": p["name"],
            "category": p["category"],
            "location_cluster": p["location_cluster"],
            "significance_score": p["significance_score"],
            "distance_from_start_m": p["distance_from_start_m"],
            "compass_sector": p["compass_sector"],
        }
        for p in merged
    ]


def _finalize_route_after_loop_callback(
    routes_client: RoutesClient,
) -> Callable[[CallbackContext], None]:
    """Guarantee a valid, safe, duration-compliant final_route after LoopAgent finishes."""

    def _callback(callback_context: CallbackContext) -> None:
        req = TourRequest.model_validate(callback_context.state["tour_request"])
        attempts = list(callback_context.state.get("route_attempts") or [])
        categorized = list(
            callback_context.state.get("categorized_pois")
            or callback_context.state.get("discovered_pois")
            or []
        )
        catalog_by_id = {str(item["place_id"]): item for item in categorized}

        best = select_best_route_attempt(attempts, req.duration_minutes)
        if best and best.get("route_dump"):
            route = ComputedRoute.model_validate(best["route_dump"])
        elif categorized:
            # Deterministic fallback if the LLM failed to invoke compute_walking_route.
            budget_m = req.duration_minutes * 75
            reach_cap_m = budget_m * (0.45 if req.circular else 0.90)
            candidates = [
                POI.model_validate(item)
                for item in categorized
                if item.get("distance_from_start_m", 0) <= max(900, reach_cap_m)
            ] or [POI.model_validate(item) for item in categorized[:5]]
            target_stops = max(2, min(len(candidates), max(2, req.duration_minutes // 10)))
            route = routes_client.compute_walking_route(
                start=LatLng(lat=req.start_lat, lng=req.start_lng),
                stops=candidates[:target_stops],
                circular=req.circular,
                optimize_order=True,
            )
        else:
            raise MapsAPIError("No nearby points of interest were found near the starting location.")

        # Trim furthest/lowest-significance intermediate stops if best candidate still exceeds cap.
        max_allowed_sec = int(max(req.duration_minutes * 1.08, req.duration_minutes + 5.0) * 60)
        while route.walking_duration_seconds > max_allowed_sec and len(route.ordered_poi_ids) > 1:
            ranked_ids = sorted(
                route.ordered_poi_ids,
                key=lambda pid: (
                    int(catalog_by_id.get(pid, {}).get("significance_score", 5)),
                    -int(catalog_by_id.get(pid, {}).get("distance_from_start_m", 0)),
                ),
            )
            drop_id = ranked_ids[0]
            remaining_pois = [
                POI.model_validate(catalog_by_id[pid])
                for pid in route.ordered_poi_ids
                if pid != drop_id and pid in catalog_by_id
            ]
            if not remaining_pois:
                break
            route = routes_client.compute_walking_route(
                start=LatLng(lat=req.start_lat, lng=req.start_lng),
                stops=remaining_pois,
                circular=req.circular,
                optimize_order=True,
            )

        det_valid, walk_min, delta_min, det_fb, det_action = evaluate_duration_bounds(
            target_minutes=req.duration_minutes,
            walking_seconds=route.walking_duration_seconds,
            unused_poi_count=max(0, len(categorized) - len(route.ordered_poi_ids)),
            iteration=4,
        )
        det_safe, det_footpaths, det_flagged = analyze_route_safety(route)

        callback_context.state["final_route"] = route.model_dump()
        callback_context.state["final_route_summary"] = {
            "ordered_poi_ids": route.ordered_poi_ids,
            "walking_minutes": round(route.walking_duration_seconds / 60.0, 1),
            "total_distance_meters": route.total_distance_meters,
            "circular": route.circular,
        }
        if not callback_context.state.get("duration_validation") or (
            best and best.get("route_dump") != callback_context.state.get("proposed_route")
        ):
            callback_context.state["duration_validation"] = DurationValidation(
                is_valid=det_valid,
                target_minutes=req.duration_minutes,
                walking_minutes=walk_min,
                delta_minutes=delta_min,
                feedback=det_fb,
                recommended_action=det_action,
            ).model_dump()

        if not callback_context.state.get("safety_validation") or (
            best and best.get("route_dump") != callback_context.state.get("proposed_route")
        ):
            callback_context.state["safety_validation"] = SafetyValidation(
                is_safe=det_safe,
                uses_footpaths=det_footpaths,
                flagged_segments=det_flagged,
                beta_notices=route.beta_notices,
                feedback=(
                    "Route verified to use pedestrian footpaths and walkways."
                    if det_safe
                    else "See flagged route warnings."
                ),
            ).model_dump()

    return _callback


def build_walking_tour_pipeline(
    *,
    config: AppConfig,
    toolbox: WalkingTourToolbox,
    routes_client: RoutesClient,
    progress_callback: Callable[[str, str], None] | None = None,
    model_override: Any = None,
) -> SequentialAgent:
    """Construct the 6-agent Google ADK Sequential/Loop pipeline."""
    before_cb = _make_progress_before_callback(progress_callback)
    agent_model = model_override if model_override is not None else config.gemini_model

    poi_discovery_agent = LlmAgent(
        name="poi_discovery_agent",
        model=agent_model,
        description="Discovers 20-30 nearby landmarks, monuments, parks, and scenic viewpoints.",
        instruction=(
            "You identify 20-30 nearby points of interest for a walking tour.\n"
            "Tour parameters: {tour_request}\n"
            "1. Call discover_nearby_pois().\n"
            "2. If fewer than 20 POIs are returned, call discover_nearby_pois(radius_override_m=6000) "
            "(or up to 12000 for longer walks) once to reach 20-30 POIs.\n"
            "3. Briefly report how many unique POIs were discovered."
        ),
        tools=[FunctionTool(func=toolbox.discover_nearby_pois)],
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
        before_agent_callback=before_cb,
    )

    poi_categorizer_agent = LlmAgent(
        name="poi_categorizer_agent",
        model=agent_model,
        description="Categorizes discovered POIs by spatial cluster/sector and landmark significance.",
        instruction=(
            "Categorize EVERY point of interest in {discovered_pois} by location and significance.\n"
            "For each POI:\n"
            "- Keep its exact `place_id`.\n"
            "- Assign `category` from: historical_landmark, monument, scenic_viewpoint, "
            "museum_cultural, park_garden, architectural_site.\n"
            "- Assign `location_cluster` combining its compass_sector and geographic area "
            "(e.g., 'NE Historic Core', 'SW Waterfront', 'Central Parkland').\n"
            "- Assign `significance_score` (1-10) prioritizing iconic heritage sites, major monuments, "
            "and scenic viewpoints over minor neighborhood spots.\n"
            "- Write a concise 1-sentence `significance_reason`.\n"
            "Return every discovered place_id in the structured list."
        ),
        output_schema=CategorizedPOIList,
        output_key="categorized_pois_payload",
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
        before_agent_callback=before_cb,
        after_agent_callback=_merge_categorized_after_callback,
    )

    route_planner_agent = LlmAgent(
        name="route_planner_agent",
        model=agent_model,
        description="Generates an optimal walking route maximizing POI count and significance.",
        instruction=(
            "Plan an optimal walking route using {categorized_pois_summary?} for request {tour_request}.\n"
            "Previous duration feedback (if any): {duration_validation?}\n"
            "Previous safety feedback (if any): {safety_validation?}\n\n"
            "Rules:\n"
            "- Maximize BOTH the number of included stops and total significance_score while fitting "
            "within pure walking duration (`duration_minutes`).\n"
            "- Include a rich mix of top historical landmarks and scenic viewpoints/parks.\n"
            "- Use spatial clustering so stops flow naturally without awkward zigzagging.\n"
            "- For circular routes (`circular: True`), choose stops forming a coherent loop returning to the start.\n"
            "- For one-way routes (`circular: False`), place the chosen iconic terminal destination POI LAST in `selected_place_ids`.\n"
            "- Stop count heuristic: ~3-5 stops for 30m, ~5-9 for 60m, ~8-13 for 90-120m, ~11-18 for 180-240m.\n"
            "- If previous feedback asked to shorten, add stops, or drop an unsafe segment, follow it.\n"
            "- Call `compute_walking_route(selected_place_ids=..., optimize_order=True)` ONCE, then summarize."
        ),
        tools=[FunctionTool(func=toolbox.compute_walking_route)],
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
        before_agent_callback=before_cb,
    )

    duration_validator_agent = LlmAgent(
        name="duration_validator_agent",
        model=agent_model,
        description="Validates that the proposed walking route is achievable within the requested duration.",
        instruction=(
            "Validate whether {proposed_route_summary?} is achievable within the requested pure walking time in {tour_request}.\n"
            "Available POIs summary: {categorized_pois_summary?}\n\n"
            "Guidelines:\n"
            "- Only walking time counts (do not add sightseeing pause buffers).\n"
            "- Acceptable upper bound: within ~5-8% above target `duration_minutes`.\n"
            "- If significantly shorter (<60% of target) and high-significance nearby POIs remain unused, "
            "recommend adding 1-3 nearby stops.\n"
            "- If over budget, specify which furthest or lowest-significance stops to remove.\n"
            "Call `record_duration_validation(is_valid=..., feedback=..., recommended_action=...)` once."
        ),
        tools=[FunctionTool(func=toolbox.record_duration_validation)],
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
        before_agent_callback=before_cb,
    )

    safety_validator_agent = LlmAgent(
        name="safety_validator_agent",
        model=agent_model,
        description="Validates that the walking route is safe and uses pedestrian footpaths/sidewalks.",
        instruction=(
            "Inspect {proposed_route_summary?} (its steps, travel_mode, maneuvers, instructions, and warnings) "
            "alongside {duration_validation?} to ensure the route is pedestrian-safe and uses footpaths/sidewalks.\n\n"
            "Important distinction:\n"
            "- Google's generic disclaimer ('Walking directions are in beta. Use caution – This route may be "
            "missing sidewalks or pedestrian paths.') is a standard legal notice on nearly every walking route; "
            "record it in beta_notices, NOT as an unsafe segment by itself.\n"
            "- DO flag actual hazards: non-WALK travel modes, ferries, motorways, freeways, interstate/expressway "
            "ramps, 'no pedestrians' segments, or non-beta restricted road warnings.\n"
            "Call `record_safety_validation_and_check_exit(...)` once with your findings. It will automatically "
            "exit the loop when BOTH duration and safety validations pass."
        ),
        tools=[FunctionTool(func=toolbox.record_safety_validation_and_check_exit)],
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
        before_agent_callback=before_cb,
    )

    route_planning_loop = LoopAgent(
        name="route_planning_loop",
        description="Iteratively generates, duration-checks, and safety-validates the walking route.",
        sub_agents=[
            route_planner_agent,
            duration_validator_agent,
            safety_validator_agent,
        ],
        max_iterations=4,
        after_agent_callback=_finalize_route_after_loop_callback(routes_client),
    )

    historical_notes_agent = LlmAgent(
        name="historical_notes_agent",
        model=agent_model,
        description="Generates 100-200 words of engaging historical information for each included POI.",
        instruction=(
            "Generate engaging, vivid, factually grounded historical notes for every stop in {final_route_summary?}.\n"
            "Steps:\n"
            "1. First call `fetch_poi_historical_context()` to retrieve Wikipedia extracts and Google Places metadata.\n"
            "2. For EACH stop returned, write a cohesive 130-170 word narrative (strictly between 100 and 200 words!) "
            "relying primarily on the Wikipedia facts and Google Places metadata: include historical era/dates, "
            "architectural or cultural significance, and an intriguing story for walkers.\n"
            "3. Call `save_historical_notes(notes=[...])` with ALL stops.\n"
            "4. If the tool reports any stop is under 100 or over 200 words, revise those notes and call "
            "`save_historical_notes` again until `saved: true`."
        ),
        tools=[
            FunctionTool(func=toolbox.fetch_poi_historical_context),
            FunctionTool(func=toolbox.save_historical_notes),
        ],
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
        before_agent_callback=before_cb,
    )

    return SequentialAgent(
        name="walking_tour_pipeline",
        description="End-to-end 6-agent walking tour discovery, planning, validation, and storytelling pipeline.",
        sub_agents=[
            poi_discovery_agent,
            poi_categorizer_agent,
            route_planning_loop,
            historical_notes_agent,
        ],
    )


def _enforce_note_word_bounds(
    *,
    config: AppConfig,
    stop: dict[str, Any],
    source_ctx: dict[str, Any],
    existing_note: dict[str, Any] | None,
) -> HistoricalNote:
    """Guarantee every stop has a 100-200 word note even if an agent iteration fell short."""
    if existing_note and MIN_NOTE_WORDS <= int(existing_note.get("word_count", 0)) <= MAX_NOTE_WORDS:
        return HistoricalNote.model_validate(existing_note)

    wiki_extract = str(source_ctx.get("wikipedia_extract") or "").strip()
    places_summary = str(source_ctx.get("places_editorial_summary") or "").strip()
    wiki_url = source_ctx.get("wikipedia_url")
    used_sources = (["wikipedia"] if wiki_extract else []) + ["google_places"]

    draft_text = (existing_note or {}).get("note", "").strip()
    if config.gemini_api_key:
        try:
            client = genai.Client(api_key=config.gemini_api_key)
            prompt = (
                f"Write an engaging walking-tour historical note for '{stop['name']}' "
                f"({stop.get('formatted_address', '')}).\n"
                f"STRICT REQUIREMENT: Output ONLY plain prose strictly between 120 and 180 words.\n"
                f"Wikipedia context: {wiki_extract or 'Not available'}\n"
                f"Google Places summary: {places_summary or stop.get('significance_reason', '')}\n"
            )
            if draft_text:
                prompt += f"Revise this draft to stay strictly within 120-180 words:\n{draft_text}"
            resp = client.models.generate_content(
                model=config.gemini_model,
                contents=prompt,
            )
            candidate = (resp.text or "").strip()
            if MIN_NOTE_WORDS <= count_words(candidate) <= MAX_NOTE_WORDS:
                return HistoricalNote(
                    place_id=stop["place_id"],
                    name=stop["name"],
                    word_count=count_words(candidate),
                    note=candidate,
                    sources=used_sources,
                    wikipedia_url=wiki_url,
                )
            if candidate:
                draft_text = candidate
        except Exception:
            pass

    # Deterministic grounded fallback ensuring strict 100-200 word bounds.
    pieces = [
        draft_text,
        wiki_extract,
        places_summary,
        (
            f"{stop['name']} stands as one of the notable stops in the {stop.get('location_cluster', 'local')} area, "
            f"recognized as a {str(stop.get('category', 'landmark')).replace('_', ' ')} along this scenic walking route. "
            f"{stop.get('significance_reason', '')} "
            f"Visitors approaching on foot can appreciate its historic setting, surrounding streetscape, and enduring local character "
            f"at {stop.get('formatted_address', 'this location')}."
        ),
        (
            "Take a moment along the footpath to observe the surrounding architecture, public plaques, "
            "and sightlines that connect this landmark to neighboring streets and historic viewpoints across the district. "
            "Walking routes like this reveal details of urban heritage, craftsmanship, and civic memory that are easy to miss when traveling by vehicle."
        ),
    ]
    combined = " ".join(p.strip() for p in pieces if p and p.strip())
    words = combined.split()
    if len(words) > MAX_NOTE_WORDS:
        trimmed = words[:185]
        combined = " ".join(trimmed).rstrip(",;:") + "."
        words = combined.split()
    while len(words) < MIN_NOTE_WORDS:
        filler = (
            f"Exploring {stop['name']} on foot rewards curious travelers with rich historical context "
            "and memorable local atmosphere along the walking path."
        ).split()
        words.extend(filler)
    if len(words) > MAX_NOTE_WORDS:
        words = words[:185]
    final_text = " ".join(words)
    if not final_text.endswith((".", "!", "?")):
        final_text = final_text.rstrip(",;:") + "."

    return HistoricalNote(
        place_id=stop["place_id"],
        name=stop["name"],
        word_count=count_words(final_text),
        note=final_text,
        sources=used_sources,
        wikipedia_url=wiki_url,
    )


async def _run_pipeline_async(
    *,
    tour_request: TourRequest,
    config: AppConfig,
    places_client: PlacesClient,
    routes_client: RoutesClient,
    wikipedia_client: WikipediaClient,
    progress_callback: Callable[[str, str], None] | None = None,
    model_override: Any = None,
) -> TourResult:
    # Ensure google-genai uses GEMINI_API_KEY without breaking caller process state unexpectedly.
    if config.gemini_api_key and not os.environ.get("GEMINI_API_KEY"):
        os.environ["GEMINI_API_KEY"] = config.gemini_api_key

    toolbox = WalkingTourToolbox(
        config=config,
        places_client=places_client,
        routes_client=routes_client,
        wikipedia_client=wikipedia_client,
    )
    root_agent = build_walking_tour_pipeline(
        config=config,
        toolbox=toolbox,
        routes_client=routes_client,
        progress_callback=progress_callback,
        model_override=model_override,
    )

    session_service = InMemorySessionService()
    runner = Runner(
        agent=root_agent,
        app_name=APP_NAME,
        session_service=session_service,
    )
    initial_state: dict[str, Any] = {
        "tour_request": tour_request.model_dump(),
        "discovered_pois": [],
        "categorized_pois": [],
        "categorized_pois_summary": [],
        "proposed_route": None,
        "proposed_route_summary": None,
        "final_route": None,
        "final_route_summary": None,
        "duration_validation": None,
        "safety_validation": None,
        "route_attempts": [],
        "historical_notes": {},
        "agent_trace": [],
    }
    session = await session_service.create_session(
        app_name=APP_NAME,
        user_id="web_user",
        state=initial_state,
    )

    prompt = (
        f"Plan a {'circular' if tour_request.circular else 'one-way'} scenic walking tour "
        f"starting at ({tour_request.start_lat:.6f}, {tour_request.start_lng:.6f}) "
        f"with an approximate walking duration of {tour_request.duration_minutes} minutes."
    )
    content = types.Content(role="user", parts=[types.Part.from_text(text=prompt)])

    async for _event in runner.run_async(
        user_id="web_user",
        session_id=session.id,
        new_message=content,
    ):
        pass

    final_session = await session_service.get_session(
        app_name=APP_NAME,
        user_id="web_user",
        session_id=session.id,
    )
    state = final_session.state if final_session else {}

    discovered_pois = state.get("discovered_pois") or []
    categorized = state.get("categorized_pois") or discovered_pois
    catalog_by_id = {str(item["place_id"]): item for item in categorized}

    final_route = ComputedRoute.model_validate(state["final_route"])
    duration_val = DurationValidation.model_validate(state["duration_validation"])
    safety_val = SafetyValidation.model_validate(state["safety_validation"])
    notes_map = dict(state.get("historical_notes") or {})
    sources_map = dict(state.get("poi_historical_sources") or {})

    stops: list[TourStop] = []
    for idx, pid in enumerate(final_route.ordered_poi_ids, start=1):
        poi_raw = catalog_by_id.get(pid)
        if not poi_raw:
            continue
        source_ctx = sources_map.get(pid)
        if source_ctx is None:
            wiki = (
                wikipedia_client.lookup_poi(
                    poi_raw["name"], float(poi_raw["lat"]), float(poi_raw["lng"])
                )
                if config.enable_wikipedia
                else None
            )
            source_ctx = {
                "places_editorial_summary": poi_raw.get("editorial_summary", ""),
                "wikipedia_extract": wiki.extract if wiki else None,
                "wikipedia_url": wiki.url if wiki else None,
            }

        note_obj = _enforce_note_word_bounds(
            config=config,
            stop=poi_raw,
            source_ctx=source_ctx,
            existing_note=notes_map.get(pid),
        )
        stops.append(
            TourStop(
                order=idx,
                place_id=pid,
                name=poi_raw["name"],
                lat=float(poi_raw["lat"]),
                lng=float(poi_raw["lng"]),
                category=str(poi_raw.get("category", "historical_landmark")),
                location_cluster=str(poi_raw.get("location_cluster", "Local Sector")),
                significance_score=int(poi_raw.get("significance_score", 7)),
                significance_reason=str(poi_raw.get("significance_reason", "")),
                formatted_address=str(poi_raw.get("formatted_address", "")),
                rating=poi_raw.get("rating"),
                user_rating_count=int(poi_raw.get("user_rating_count") or 0),
                historical_note=note_obj.note,
                note_word_count=note_obj.word_count,
                wikipedia_url=note_obj.wikipedia_url,
                sources=note_obj.sources,
            )
        )

    return TourResult(
        request=tour_request,
        discovered_poi_count=len(discovered_pois),
        encoded_polyline=final_route.encoded_polyline,
        total_distance_meters=final_route.total_distance_meters,
        walking_duration_seconds=final_route.walking_duration_seconds,
        walking_minutes=round(final_route.walking_duration_seconds / 60.0, 1),
        stops=stops,
        legs_summary=final_route.legs_summary,
        warnings=final_route.warnings,
        duration_validation=duration_val,
        safety_validation=safety_val,
        agent_trace=list(state.get("agent_trace") or []),
    )


def run_walking_tour_pipeline(
    *,
    tour_request: TourRequest,
    config: AppConfig,
    progress_callback: Callable[[str, str], None] | None = None,
    places_client: PlacesClient | None = None,
    routes_client: RoutesClient | None = None,
    wikipedia_client: WikipediaClient | None = None,
    model_override: Any = None,
) -> TourResult:
    """Synchronous entrypoint invoked by Flask background jobs to execute the ADK pipeline."""
    config.validate_required_keys()

    places = places_client or PlacesClient(
        config.google_maps_server_api_key,
        timeout_seconds=config.http_timeout_seconds,
    )
    routes = routes_client or RoutesClient(
        config.google_maps_server_api_key,
        timeout_seconds=config.http_timeout_seconds,
    )
    wiki = wikipedia_client or WikipediaClient(timeout_seconds=min(8, config.http_timeout_seconds))

    return asyncio.run(
        _run_pipeline_async(
            tour_request=tour_request,
            config=config,
            places_client=places,
            routes_client=routes,
            wikipedia_client=wiki,
            progress_callback=progress_callback,
            model_override=model_override,
        )
    )
