"""Pydantic data models for walking tour requests, POIs, routes, validations, and output."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

POICategory = Literal[
    "historical_landmark",
    "monument",
    "scenic_viewpoint",
    "museum_cultural",
    "park_garden",
    "architectural_site",
]


class LatLng(BaseModel):
    """Geographic coordinate pair."""

    lat: float = Field(..., ge=-90.0, le=90.0)
    lng: float = Field(..., ge=-180.0, le=180.0)


class TourRequest(BaseModel):
    """Parameters selected by the user before generating a route."""

    start_lat: float = Field(..., ge=-90.0, le=90.0)
    start_lng: float = Field(..., ge=-180.0, le=180.0)
    duration_minutes: int = Field(..., ge=15, le=360)
    circular: bool = True


class POI(BaseModel):
    """Nearby point of interest returned by Google Places API (New)."""

    place_id: str
    name: str
    lat: float
    lng: float
    types: list[str] = Field(default_factory=list)
    primary_type: str = ""
    rating: float | None = None
    user_rating_count: int = 0
    editorial_summary: str = ""
    formatted_address: str = ""
    distance_from_start_m: int = 0
    bearing_deg: float = 0.0
    compass_sector: str = "N"


class CategorizedPOI(POI):
    """POI enriched by the categorizer agent with cluster and significance score."""

    category: POICategory
    location_cluster: str = Field(
        ...,
        description="Spatial grouping label (e.g., compass quadrant or neighborhood cluster).",
    )
    significance_score: int = Field(
        ...,
        ge=1,
        le=10,
        description="Landmark/scenic significance score from 1 (minor) to 10 (iconic).",
    )
    significance_reason: str


class RouteStep(BaseModel):
    """Single pedestrian step returned by Google Routes API."""

    instruction: str = ""
    maneuver: str = ""
    distance_meters: int = 0
    duration_seconds: int = 0
    travel_mode: str = "WALK"


class RouteLegSummary(BaseModel):
    """Summary of one leg between consecutive stops."""

    from_name: str
    to_name: str
    distance_meters: int
    duration_seconds: int


class ComputedRoute(BaseModel):
    """Walking route computed by Google Routes API."""

    ordered_poi_ids: list[str]
    origin: LatLng
    destination: LatLng
    circular: bool
    encoded_polyline: str
    total_distance_meters: int
    walking_duration_seconds: int
    warnings: list[str] = Field(default_factory=list)
    beta_notices: list[str] = Field(default_factory=list)
    steps: list[RouteStep] = Field(default_factory=list)
    legs_summary: list[RouteLegSummary] = Field(default_factory=list)


class DurationValidation(BaseModel):
    """Outcome from the duration validation agent."""

    is_valid: bool
    target_minutes: int
    walking_minutes: float
    delta_minutes: float
    feedback: str
    recommended_action: str = ""


class SafetyValidation(BaseModel):
    """Outcome from the safety and footpath validation agent."""

    is_safe: bool
    uses_footpaths: bool
    flagged_segments: list[str] = Field(default_factory=list)
    beta_notices: list[str] = Field(default_factory=list)
    feedback: str
    recommended_action: str = ""


class HistoricalNote(BaseModel):
    """100-200 word historical narrative for a single included POI."""

    place_id: str
    name: str
    word_count: int
    note: str
    sources: list[str] = Field(default_factory=list)
    wikipedia_url: str | None = None


class TourStop(BaseModel):
    """Stop included in the final walking tour response."""

    order: int
    place_id: str
    name: str
    lat: float
    lng: float
    category: str
    location_cluster: str
    significance_score: int
    significance_reason: str
    formatted_address: str = ""
    rating: float | None = None
    user_rating_count: int = 0
    historical_note: str
    note_word_count: int
    wikipedia_url: str | None = None
    sources: list[str] = Field(default_factory=list)


class TourResult(BaseModel):
    """Complete walking tour payload consumed by the Flask UI."""

    request: TourRequest
    discovered_poi_count: int
    encoded_polyline: str
    total_distance_meters: int
    walking_duration_seconds: int
    walking_minutes: float
    stops: list[TourStop]
    legs_summary: list[RouteLegSummary] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    duration_validation: DurationValidation
    safety_validation: SafetyValidation
    agent_trace: list[str] = Field(default_factory=list)
