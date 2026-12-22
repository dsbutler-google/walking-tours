"""Unit tests for Google Places (New), Google Routes v2, and Wikipedia clients."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import requests

from walking_tours.models import POI, LatLng
from walking_tours.services.places_client import MapsAPIError, PlacesClient
from walking_tours.services.routes_client import RoutesClient, parse_google_duration_seconds
from walking_tours.services.wikipedia_client import WikipediaClient


def _make_raw_place(idx: int, *, closed: bool = False) -> dict:
    return {
        "id": f"place_{idx}",
        "displayName": {"text": f"Historic Landmark {idx}"},
        "location": {"latitude": 51.5074 + idx * 0.001, "longitude": -0.1278 + idx * 0.001},
        "types": ["historical_landmark", "tourist_attraction"],
        "primaryType": "historical_landmark",
        "rating": 4.6,
        "userRatingCount": 250 + idx * 10,
        "editorialSummary": {"text": f"Notable site {idx}."},
        "formattedAddress": f"{idx} Heritage Lane, London",
        "businessStatus": "CLOSED_PERMANENTLY" if closed else "OPERATIONAL",
    }


def test_places_client_discovers_20_to_30_deduped_pois():
    session = MagicMock(spec=requests.Session)

    landmark_resp = MagicMock()
    landmark_resp.status_code = 200
    landmark_resp.json.return_value = {
        "places": [_make_raw_place(i) for i in range(1, 18)] + [_make_raw_place(99, closed=True)]
    }

    scenic_resp = MagicMock()
    scenic_resp.status_code = 200
    # Overlaps IDs 15-17 and adds 18-28 -> 28 total unique open POIs
    scenic_resp.json.return_value = {"places": [_make_raw_place(i) for i in range(15, 29)]}

    session.post.side_effect = [landmark_resp, scenic_resp]

    client = PlacesClient("fake-maps-key", session=session)
    pois = client.discover_pois(51.5074, -0.1278, duration_minutes=60, circular=True)

    assert 20 <= len(pois) <= 30
    assert len(pois) == 28
    assert all(p.place_id != "place_99" for p in pois)
    assert all(p.compass_sector in {"N", "NE", "E", "SE", "S", "SW", "W", "NW"} for p in pois)


def test_places_client_supplements_with_text_search_when_sparse():
    session = MagicMock(spec=requests.Session)

    resp_a = MagicMock(status_code=200)
    resp_a.json.return_value = {"places": [_make_raw_place(i) for i in range(1, 8)]}
    resp_b = MagicMock(status_code=200)
    resp_b.json.return_value = {"places": [_make_raw_place(i) for i in range(8, 12)]}
    resp_text = MagicMock(status_code=200)
    resp_text.json.return_value = {"places": [_make_raw_place(i) for i in range(12, 24)]}

    session.post.side_effect = [resp_a, resp_b, resp_text]

    client = PlacesClient("fake-maps-key", session=session)
    pois = client.discover_pois(51.5074, -0.1278, duration_minutes=30, circular=False)

    assert len(pois) == 23
    assert session.post.call_count == 3


def test_places_client_raises_on_http_error():
    session = MagicMock(spec=requests.Session)
    err_resp = MagicMock(status_code=403, text="API key invalid")
    session.post.return_value = err_resp

    client = PlacesClient("bad-key", session=session)
    with pytest.raises(MapsAPIError, match="403"):
        client.discover_pois(51.5074, -0.1278, duration_minutes=60, circular=True)


def test_routes_client_circular_and_waypoint_optimization():
    session = MagicMock(spec=requests.Session)
    resp = MagicMock(status_code=200)
    resp.json.return_value = {
        "routes": [
            {
                "distanceMeters": 4120,
                "duration": "3240s",
                "polyline": {"encodedPolyline": "abc_encoded_poly"},
                "optimizedIntermediateWaypointIndex": [1, 0],
                "warnings": [
                    "Walking directions are in beta. Use caution – This route may be missing sidewalks or pedestrian paths."
                ],
                "legs": [
                    {
                        "distanceMeters": 1400,
                        "duration": "1100s",
                        "steps": [
                            {
                                "distanceMeters": 300,
                                "staticDuration": "240s",
                                "travelMode": "WALK",
                                "navigationInstruction": {
                                    "maneuver": "TURN_LEFT",
                                    "instructions": "Walk north along Parliament St",
                                },
                            }
                        ],
                    },
                    {"distanceMeters": 1500, "duration": "1200s", "steps": []},
                    {"distanceMeters": 1220, "duration": "940s", "steps": []},
                ],
            }
        ]
    }
    session.post.return_value = resp

    stops = [
        POI(place_id="p1", name="Stop One", lat=51.501, lng=-0.125),
        POI(place_id="p2", name="Stop Two", lat=51.505, lng=-0.120),
    ]
    client = RoutesClient("fake-maps-key", session=session)
    route = client.compute_walking_route(
        start=LatLng(lat=51.500, lng=-0.124),
        stops=stops,
        circular=True,
        optimize_order=True,
    )

    sent_payload = session.post.call_args.kwargs["json"]
    assert sent_payload["travelMode"] == "WALK"
    assert sent_payload["origin"]["location"]["latLng"] == {"latitude": 51.5, "longitude": -0.124}
    assert sent_payload["destination"]["location"]["latLng"] == {"latitude": 51.5, "longitude": -0.124}
    assert len(sent_payload["intermediates"]) == 2

    # Waypoint index [1, 0] reorders p2 before p1.
    assert route.ordered_poi_ids == ["p2", "p1"]
    assert route.walking_duration_seconds == 3240
    assert route.encoded_polyline == "abc_encoded_poly"
    assert len(route.beta_notices) == 1
    assert route.legs_summary[0].from_name == "Start"
    assert route.legs_summary[0].to_name == "Stop Two"
    assert route.legs_summary[-1].to_name == "Start"


def test_routes_client_one_way_sets_last_stop_as_destination():
    session = MagicMock(spec=requests.Session)
    resp = MagicMock(status_code=200)
    resp.json.return_value = {
        "routes": [
            {
                "distanceMeters": 2200,
                "duration": "1740s",
                "polyline": {"encodedPolyline": "xyz"},
                "warnings": [],
                "legs": [],
            }
        ]
    }
    session.post.return_value = resp

    stops = [
        POI(place_id="p1", name="Mid Stop", lat=51.501, lng=-0.125),
        POI(place_id="p2", name="Terminal Landmark", lat=51.510, lng=-0.110),
    ]
    client = RoutesClient("fake-maps-key", session=session)
    route = client.compute_walking_route(
        start=LatLng(lat=51.500, lng=-0.124),
        stops=stops,
        circular=False,
    )

    sent_payload = session.post.call_args.kwargs["json"]
    assert sent_payload["destination"]["location"]["latLng"] == {
        "latitude": 51.510,
        "longitude": -0.110,
    }
    assert len(sent_payload["intermediates"]) == 1
    assert route.ordered_poi_ids == ["p1", "p2"]


def test_parse_google_duration_seconds():
    assert parse_google_duration_seconds("1842s") == 1842
    assert parse_google_duration_seconds("12.6s") == 13
    assert parse_google_duration_seconds(None) == 0


def test_wikipedia_client_geosearch_and_summary():
    session = MagicMock(spec=requests.Session)

    geo_resp = MagicMock(status_code=200)
    geo_resp.json.return_value = {
        "query": {"geosearch": [{"title": "Big Ben", "dist": 45}]}
    }
    summary_resp = MagicMock(status_code=200)
    summary_resp.json.return_value = {
        "title": "Big Ben",
        "description": "Great Bell of the Great Clock of Westminster",
        "extract": "Big Ben is the nickname for the Great Bell of the Elizabeth Tower completed in 1859 " * 10,
        "coordinates": {"lat": 51.5007, "lon": -0.1246},
        "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Big_Ben"}},
    }
    session.get.side_effect = [geo_resp, summary_resp]

    client = WikipediaClient(session=session)
    wiki = client.lookup_poi("Big Ben", 51.5007, -0.1246)
    assert wiki is not None
    assert wiki.title == "Big Ben"
    assert "1859" in wiki.extract
    assert wiki.url == "https://en.wikipedia.org/wiki/Big_Ben"
