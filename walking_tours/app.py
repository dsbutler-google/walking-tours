"""Flask web server and job orchestration for Scenic Walking Tours."""

from __future__ import annotations

import json
import queue
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from flask import Flask, Response, jsonify, render_template, request, stream_with_context
from pydantic import ValidationError

from walking_tours.config import AppConfig, ConfigurationError
from walking_tours.models import TourRequest, TourResult

TourRunner = Callable[
    [TourRequest, AppConfig, Callable[[str, str], None] | None],
    TourResult,
]


@dataclass
class TourJob:
    """Tracks execution state and SSE subscribers for one tour generation request."""

    job_id: str
    status: str = "queued"
    stage: str = "queued"
    detail: str = ""
    result: TourResult | None = None
    error: str | None = None
    subscribers: list[queue.Queue[tuple[str, dict[str, Any]]]] = field(default_factory=list)


class JobManager:
    """Thread-safe in-memory manager for asynchronous walking tour generation jobs."""

    def __init__(self, max_workers: int = 4) -> None:
        self._jobs: dict[str, TourJob] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="tour-job")

    def submit(
        self,
        tour_request: TourRequest,
        config: AppConfig,
        runner: TourRunner,
    ) -> str:
        """Schedule a tour generation job and return its job_id."""
        job_id = uuid.uuid4().hex
        with self._lock:
            self._jobs[job_id] = TourJob(job_id=job_id)

        self._executor.submit(self._execute, job_id, tour_request, config, runner)
        return job_id

    def _publish(self, job: TourJob, event_name: str, payload: dict[str, Any]) -> None:
        for subscriber in list(job.subscribers):
            subscriber.put((event_name, payload))

    def _execute(
        self,
        job_id: str,
        tour_request: TourRequest,
        config: AppConfig,
        runner: TourRunner,
    ) -> None:
        def on_progress(stage: str, detail: str = "") -> None:
            with self._lock:
                job = self._jobs.get(job_id)
                if not job:
                    return
                job.status = "running"
                job.stage = stage
                job.detail = detail
                self._publish(job, "progress", {"stage": stage, "detail": detail})

        on_progress("discovering_pois", "Starting ADK walking tour pipeline...")
        try:
            result = runner(tour_request, config, on_progress)
            with self._lock:
                job = self._jobs.get(job_id)
                if not job:
                    return
                job.status = "completed"
                job.stage = "completed"
                job.result = result
                self._publish(job, "completed", {"result": result.model_dump()})
        except Exception as exc:
            with self._lock:
                job = self._jobs.get(job_id)
                if not job:
                    return
                job.status = "failed"
                job.stage = "failed"
                job.error = str(exc) or "Unexpected tour generation failure."
                self._publish(job, "failed", {"error": job.error})

    def get_snapshot(self, job_id: str) -> dict[str, Any] | None:
        """Return a JSON-serializable snapshot of a job."""
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            return {
                "job_id": job.job_id,
                "status": job.status,
                "stage": job.stage,
                "detail": job.detail,
                "error": job.error,
                "result": job.result.model_dump() if job.result else None,
            }

    def subscribe(
        self, job_id: str
    ) -> tuple[queue.Queue[tuple[str, dict[str, Any]]] | None, dict[str, Any] | None]:
        """Register an SSE listener and return its queue plus current snapshot."""
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None, None
            snapshot = {
                "job_id": job.job_id,
                "status": job.status,
                "stage": job.stage,
                "detail": job.detail,
                "error": job.error,
                "result": job.result.model_dump() if job.result else None,
            }
            if job.status in {"completed", "failed"}:
                return None, snapshot
            q: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
            job.subscribers.append(q)
            return q, snapshot

    def unsubscribe(
        self, job_id: str, q: queue.Queue[tuple[str, dict[str, Any]]]
    ) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job and q in job.subscribers:
                job.subscribers.remove(q)


def _default_tour_runner(
    tour_request: TourRequest,
    config: AppConfig,
    progress_callback: Callable[[str, str], None] | None = None,
) -> TourResult:
    from walking_tours.agents.pipeline import run_walking_tour_pipeline

    return run_walking_tour_pipeline(
        tour_request=tour_request,
        config=config,
        progress_callback=progress_callback,
    )


def create_app(
    config: AppConfig | None = None,
    *,
    tour_runner: TourRunner | None = None,
) -> Flask:
    """Create and configure the Flask application."""
    app_config = config or AppConfig.from_env()
    runner = tour_runner or _default_tour_runner
    jobs = JobManager()

    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )
    app.config["APP_CONFIG"] = app_config
    app.config["JOB_MANAGER"] = jobs

    @app.get("/")
    def index() -> str:
        return render_template(
            "index.html",
            maps_browser_key=app_config.google_maps_browser_api_key,
            default_lat=app_config.default_center_lat,
            default_lng=app_config.default_center_lng,
            default_zoom=app_config.default_zoom,
            missing_keys=app_config.missing_required_keys(),
        )

    @app.get("/api/health")
    def health() -> Response:
        missing = app_config.missing_required_keys()
        return jsonify(
            {
                "status": "ok" if not missing else "missing_keys",
                "missing_required_keys": missing,
                "gemini_model": app_config.gemini_model,
                "wikipedia_enabled": app_config.enable_wikipedia,
            }
        )

    @app.post("/api/tours/generate")
    def generate_tour() -> tuple[Response, int]:
        try:
            app_config.validate_required_keys()
        except ConfigurationError as exc:
            return jsonify({"error": str(exc)}), 503

        raw_payload = request.get_json(silent=True)
        if not isinstance(raw_payload, dict):
            return jsonify({"error": "Request body must be a JSON object."}), 400

        try:
            tour_request = TourRequest.model_validate(raw_payload)
        except ValidationError as exc:
            return jsonify({"error": "Invalid tour parameters.", "details": exc.errors()}), 400

        job_id = jobs.submit(tour_request, app_config, runner)
        return jsonify({"job_id": job_id, "status": "queued"}), 202

    @app.get("/api/tours/<job_id>")
    def get_tour_status(job_id: str) -> tuple[Response, int]:
        snapshot = jobs.get_snapshot(job_id)
        if snapshot is None:
            return jsonify({"error": "Tour job not found."}), 404
        return jsonify(snapshot), 200

    @app.get("/api/tours/<job_id>/events")
    def stream_tour_events(job_id: str) -> Response | tuple[Response, int]:
        subscriber_queue, snapshot = jobs.subscribe(job_id)
        if snapshot is None:
            return jsonify({"error": "Tour job not found."}), 404

        def format_sse(event_name: str, data: dict[str, Any]) -> str:
            return f"event: {event_name}\ndata: {json.dumps(data)}\n\n"

        @stream_with_context
        def event_stream():
            if snapshot["status"] == "completed":
                yield format_sse("completed", {"result": snapshot["result"]})
                return
            if snapshot["status"] == "failed":
                yield format_sse("failed", {"error": snapshot["error"]})
                return

            yield format_sse(
                "progress",
                {"stage": snapshot["stage"], "detail": snapshot["detail"]},
            )
            assert subscriber_queue is not None
            try:
                while True:
                    try:
                        event_name, payload = subscriber_queue.get(timeout=10.0)
                    except queue.Empty:
                        yield ": keepalive\n\n"
                        continue
                    yield format_sse(event_name, payload)
                    if event_name in {"completed", "failed"}:
                        break
            finally:
                jobs.unsubscribe(job_id, subscriber_queue)

        return Response(
            event_stream(),
            mimetype="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return app
