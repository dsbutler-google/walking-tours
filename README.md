# Scenic Walking Tours (Flask + Google ADK + Google Maps)

A Python/Flask web application powered by **Google Agent Development Kit (ADK)** and **Google Maps Platform** that plans scenic, pedestrian-safe walking tours from any selected starting location.

## Features

- **Interactive Map Start Selection**: Click anywhere on Google Maps (or search/use geolocation) to position your starting marker.
- **Flexible Walk Parameters**: Choose approximate walking duration (`30 mins` to `4 hrs`) and toggle between a **circular loop** returning to the start or a **one-way scenic route**.
- **6 Specialized Google ADK Agents**:
  1. **POI Discovery Agent**: Identifies 20–30 nearby landmarks, parks, and scenic viewpoints via Google Places API (New).
  2. **POI Categorizer Agent**: Groups POIs by compass quadrant/location cluster and scores significance (`1–10`).
  3. **Route Planner Agent**: Maximizes the number and significance of stops along a walkable route via Google Routes API (`travelMode="WALK"`).
  4. **Duration Validator Agent**: Ensures pure walking time aligns with the requested duration inside an iterative ADK `LoopAgent`.
  5. **Safety & Footpath Validator Agent**: Inspects turn-by-turn steps and route advisories to confirm pedestrian-safe footpaths/sidewalks are used.
  6. **Historical Notes Agent**: Generates engaging 100–200 word narratives for each included stop, grounded primarily in Wikipedia summaries and Google Places metadata.
- **Clickable Map Markers**: Click any numbered stop on the route to show or hide its 100–200 word historical notes.

---

## Required API Keys & Google Cloud Setup

All API keys are consumed via environment variables (or a local `.env` file loaded automatically via `python-dotenv`).

| Variable | Required | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | Yes | Authenticates Google ADK / Gemini (`google-genai`) models |
| `GOOGLE_MAPS_API_KEY` | Yes | Authenticates Google Maps JavaScript API, Places API (New), and Routes API |
| `GOOGLE_MAPS_BROWSER_API_KEY` | No | Optional browser-only Maps JS key override (HTTP-referrer restricted) |
| `GOOGLE_MAPS_SERVER_API_KEY` | No | Optional server-only Maps key override (for Places New & Routes API) |
| `GEMINI_MODEL` | No | Gemini model name (defaults to `gemini-2.5-flash`) |
| `ENABLE_WIKIPEDIA` | No | Set to `false` to disable Wikipedia lookup (defaults to `true`) |
| `PORT` | No | Flask port (defaults to `5000`) |

> **Note:** Enable **Maps JavaScript API**, **Places API (New)**, and **Routes API** in your Google Cloud project for `GOOGLE_MAPS_API_KEY`. Avoid naming your Maps key `GOOGLE_API_KEY`, as `google-genai` prioritizes `GOOGLE_API_KEY` over `GEMINI_API_KEY`.

---

## Setup & Running Locally

```bash
# 1. Activate the local virtual environment
source .venv/bin/activate

# 2. Configure environment variables
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY and GOOGLE_MAPS_API_KEY

# 3. Run the Flask server
python run.py
```

Then open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

---

## Running Tests

```bash
.venv/bin/pytest -v
```
