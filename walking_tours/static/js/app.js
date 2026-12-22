(() => {
  const STAGE_ORDER = [
    "discovering_pois",
    "categorizing_pois",
    "planning_route",
    "validating_duration",
    "validating_safety",
    "generating_notes",
  ];

  const state = {
    map: null,
    startMarker: null,
    startPoint: null,
    durationMinutes: 60,
    circular: true,
    isGenerating: false,
    routePolylines: [],
    poiMarkers: [],
    infoWindow: null,
    activePoiId: null,
    currentStops: [],
    activeEventSource: null,
  };

  const els = {
    searchInput: document.getElementById("place-search-input"),
    geolocateBtn: document.getElementById("geolocate-btn"),
    startStatus: document.getElementById("start-status"),
    startStatusText: document.getElementById("start-status-text"),
    durationChips: Array.from(document.querySelectorAll(".duration-chip")),
    circularToggle: document.getElementById("circular-toggle"),
    circularHint: document.getElementById("circular-hint"),
    generateBtn: document.getElementById("generate-btn"),
    progressPanel: document.getElementById("progress-panel"),
    agentStepItems: Array.from(document.querySelectorAll("#agent-steps li")),
    errorBanner: document.getElementById("error-banner"),
    mapAuthAlert: document.getElementById("map-auth-alert"),
    mapOverlayHint: document.getElementById("map-overlay-hint"),
    resultsPanel: document.getElementById("results-panel"),
    metricDuration: document.getElementById("metric-duration"),
    metricDistance: document.getElementById("metric-distance"),
    metricStops: document.getElementById("metric-stops"),
    validationBadges: document.getElementById("validation-badges"),
    warningsBanner: document.getElementById("warnings-banner"),
    stopsList: document.getElementById("stops-list"),
  };

  window.gm_authFailure = () => {
    showMapAuthError(
      "Google Maps authentication failed. Verify GOOGLE_MAPS_API_KEY and enable Maps JavaScript API, Places API (New), and Routes API."
    );
  };

  function showMapAuthError(message) {
    els.mapAuthAlert.textContent = message;
    els.mapAuthAlert.classList.remove("hidden");
  }

  function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text ?? "";
    return div.innerHTML;
  }

  function formatCategory(raw) {
    return String(raw || "landmark")
      .replaceAll("_", " ")
      .replace(/\b\w/g, (ch) => ch.toUpperCase());
  }

  function updateGenerateButtonState() {
    if (state.isGenerating) {
      els.generateBtn.disabled = true;
      els.generateBtn.textContent = "Generating Scenic Route...";
      return;
    }
    const ready = Boolean(state.startPoint && state.durationMinutes);
    els.generateBtn.disabled = !ready;
    els.generateBtn.textContent = ready
      ? "Generate Route"
      : "Select a Start Point on Map";
  }

  function setStartPoint(lat, lng, label) {
    state.startPoint = { lat, lng };
    els.startStatus.classList.remove("start-pill--empty");
    els.startStatus.classList.add("start-pill--ready");
    els.startStatusText.textContent =
      label || `Start: ${lat.toFixed(5)}, ${lng.toFixed(5)}`;
    els.mapOverlayHint.textContent =
      "Drag or click map to adjust start point, then click Generate Route";

    if (state.map && window.google?.maps) {
      if (!state.startMarker) {
        state.startMarker = new google.maps.Marker({
          position: { lat, lng },
          map: state.map,
          draggable: true,
          title: "Starting Point (drag to reposition)",
          label: {
            text: "S",
            color: "#ffffff",
            fontWeight: "700",
          },
          icon: {
            path: google.maps.SymbolPath.CIRCLE,
            scale: 12,
            fillColor: "#0e533f",
            fillOpacity: 1,
            strokeColor: "#ffffff",
            strokeWeight: 2.5,
          },
          zIndex: 999,
        });
        state.startMarker.addListener("dragend", (event) => {
          if (event.latLng) {
            setStartPoint(event.latLng.lat(), event.latLng.lng());
          }
        });
      } else {
        state.startMarker.setPosition({ lat, lng });
      }
    }

    updateGenerateButtonState();
  }

  function clearRenderedRoute() {
    for (const poly of state.routePolylines) {
      poly.setMap(null);
    }
    state.routePolylines = [];

    for (const item of state.poiMarkers) {
      item.marker.setMap(null);
    }
    state.poiMarkers = [];

    if (state.infoWindow) {
      state.infoWindow.close();
    }
    state.activePoiId = null;
    state.currentStops = [];
    els.stopsList.innerHTML = "";
    els.resultsPanel.classList.add("hidden");
  }

  function resetProgressUI() {
    els.progressPanel.classList.remove("hidden");
    for (const li of els.agentStepItems) {
      li.classList.remove("active", "done");
    }
  }

  function updateStageProgress(stageName) {
    const activeIdx = STAGE_ORDER.indexOf(stageName);
    if (activeIdx === -1) return;
    els.agentStepItems.forEach((li) => {
      const idx = STAGE_ORDER.indexOf(li.dataset.stage);
      li.classList.remove("active", "done");
      if (idx < activeIdx) {
        li.classList.add("done");
      } else if (idx === activeIdx) {
        li.classList.add("active");
      }
    });
  }

  function markAllStagesDone() {
    els.agentStepItems.forEach((li) => {
      li.classList.remove("active");
      li.classList.add("done");
    });
  }

  function buildInfoWindowHtml(stop) {
    const category = escapeHtml(formatCategory(stop.category));
    const note = escapeHtml(stop.historical_note);
    const name = escapeHtml(stop.name);
    const cluster = escapeHtml(stop.location_cluster);
    const wikiLink = stop.wikipedia_url
      ? `<a href="${escapeHtml(stop.wikipedia_url)}" target="_blank" rel="noopener noreferrer">Wikipedia</a>`
      : `<span>Places Metadata</span>`;

    return `
      <div class="poi-infowindow">
        <h4>${stop.order}. ${name}</h4>
        <div class="poi-infowindow-meta">
          ${category} · ${cluster} · Significance ${stop.significance_score}/10
        </div>
        <p class="poi-infowindow-body">${note}</p>
        <div class="poi-infowindow-footer">
          <span>${stop.note_word_count} words</span>
          ${wikiLink}
        </div>
      </div>
    `;
  }

  function toggleStopDetails(placeId) {
    const entry = state.poiMarkers.find((item) => item.stop.place_id === placeId);
    if (!entry) return;

    // Clicking the currently open marker hides it.
    if (state.activePoiId === placeId) {
      if (state.infoWindow) {
        state.infoWindow.close();
      }
      state.activePoiId = null;
      syncSidebarStopCards();
      return;
    }

    state.activePoiId = placeId;
    if (!state.infoWindow) {
      state.infoWindow = new google.maps.InfoWindow();
      state.infoWindow.addListener("closeclick", () => {
        state.activePoiId = null;
        syncSidebarStopCards();
      });
    }

    state.infoWindow.setContent(buildInfoWindowHtml(entry.stop));
    state.infoWindow.open({
      anchor: entry.marker,
      map: state.map,
    });
    if (state.map) {
      state.map.panTo(entry.marker.getPosition());
    }
    syncSidebarStopCards();
  }

  function syncSidebarStopCards() {
    const cards = Array.from(els.stopsList.querySelectorAll(".stop-card"));
    for (const card of cards) {
      const isSelected = card.dataset.placeId === state.activePoiId;
      card.classList.toggle("active", isSelected);
      const preview = card.querySelector(".stop-note-preview");
      if (preview) {
        preview.classList.toggle("hidden", !isSelected);
      }
    }
  }

  function renderTourResult(result) {
    clearRenderedRoute();
    markAllStagesDone();

    state.currentStops = result.stops || [];
    const bounds = new google.maps.LatLngBounds();
    if (state.startPoint) {
      bounds.extend(state.startPoint);
    }

    // Decode and draw the walking route polyline.
    if (result.encoded_polyline && google.maps.geometry?.encoding) {
      const path = google.maps.geometry.encoding.decodePath(result.encoded_polyline);
      if (path.length > 0) {
        const casing = new google.maps.Polyline({
          path,
          geodesic: true,
          strokeColor: "#ffffff",
          strokeOpacity: 0.9,
          strokeWeight: 8,
          map: state.map,
          zIndex: 10,
        });
        const line = new google.maps.Polyline({
          path,
          geodesic: true,
          strokeColor: "#146c53",
          strokeOpacity: 0.95,
          strokeWeight: 5,
          icons: [
            {
              icon: {
                path: google.maps.SymbolPath.FORWARD_CLOSED_ARROW,
                scale: 2.5,
                strokeColor: "#ffffff",
                fillColor: "#0e533f",
                fillOpacity: 1,
              },
              offset: "25%",
              repeat: "120px",
            },
          ],
          map: state.map,
          zIndex: 11,
        });
        state.routePolylines.push(casing, line);
        path.forEach((pt) => bounds.extend(pt));
      }
    }

    // Render clickable numbered POI markers.
    state.currentStops.forEach((stop) => {
      const position = { lat: stop.lat, lng: stop.lng };
      bounds.extend(position);

      const marker = new google.maps.Marker({
        position,
        map: state.map,
        title: `${stop.order}. ${stop.name} (click to show/hide historical notes)`,
        label: {
          text: String(stop.order),
          color: "#ffffff",
          fontWeight: "700",
          fontSize: "12px",
        },
        icon: {
          path: google.maps.SymbolPath.CIRCLE,
          scale: 13,
          fillColor: "#1d4ed8",
          fillOpacity: 1,
          strokeColor: "#ffffff",
          strokeWeight: 2,
        },
        zIndex: 100 + stop.order,
      });

      marker.addListener("click", () => {
        toggleStopDetails(stop.place_id);
      });

      state.poiMarkers.push({ stop, marker });
    });

    if (!bounds.isEmpty()) {
      state.map.fitBounds(bounds, 56);
    }

    // Populate summary metrics and validation badges.
    const km = (result.total_distance_meters / 1000).toFixed(2);
    els.metricDuration.textContent = `${Math.round(result.walking_minutes)} min`;
    els.metricDistance.textContent = `${km} km`;
    els.metricStops.textContent = `${state.currentStops.length}`;

    const badges = [];
    badges.push(
      `<span class="status-badge">${result.request.circular ? "Circular Loop" : "One-Way Walk"}</span>`
    );
    badges.push(
      `<span class="status-badge">${result.discovered_poi_count} POIs Analyzed</span>`
    );
    if (result.duration_validation?.is_valid) {
      badges.push(`<span class="status-badge">Duration Verified</span>`);
    } else {
      badges.push(`<span class="status-badge status-badge--warn">Best-Fit Duration</span>`);
    }
    if (result.safety_validation?.is_safe && result.safety_validation?.uses_footpaths) {
      badges.push(`<span class="status-badge">Footpaths Verified</span>`);
    } else {
      badges.push(`<span class="status-badge status-badge--warn">Review Path Warnings</span>`);
    }
    els.validationBadges.innerHTML = badges.join("");

    const warnings = result.warnings || [];
    if (warnings.length > 0) {
      els.warningsBanner.innerHTML = warnings.map((w) => escapeHtml(w)).join("<br />");
      els.warningsBanner.classList.remove("hidden");
    } else {
      els.warningsBanner.classList.add("hidden");
    }

    // Populate synchronized sidebar itinerary.
    els.stopsList.innerHTML = "";
    state.currentStops.forEach((stop) => {
      const li = document.createElement("li");
      li.className = "stop-card";
      li.dataset.placeId = stop.place_id;
      li.innerHTML = `
        <div class="stop-card-header">
          <span class="stop-number">${stop.order}</span>
          <div class="stop-title-wrap">
            <span class="stop-name">${escapeHtml(stop.name)}</span>
            <span class="stop-meta">
              ${escapeHtml(formatCategory(stop.category))} · Significance ${stop.significance_score}/10
            </span>
          </div>
        </div>
        <div class="stop-note-preview hidden">
          ${escapeHtml(stop.historical_note)}
        </div>
      `;
      li.addEventListener("click", () => toggleStopDetails(stop.place_id));
      els.stopsList.appendChild(li);
    });

    els.resultsPanel.classList.remove("hidden");
    els.mapOverlayHint.textContent = "Click any numbered landmark pin to show or hide its historical story";
  }

  async function pollJobUntilDone(jobId) {
    while (true) {
      const resp = await fetch(`/api/tours/${encodeURIComponent(jobId)}`);
      const payload = await resp.json();
      if (!resp.ok) {
        throw new Error(payload.error || "Failed to fetch tour generation status.");
      }
      if (payload.stage) {
        updateStageProgress(payload.stage);
      }
      if (payload.status === "completed") {
        return payload.result;
      }
      if (payload.status === "failed") {
        throw new Error(payload.error || "Walking tour generation failed.");
      }
      await new Promise((resolve) => setTimeout(resolve, 1000));
    }
  }

  function monitorJobProgress(jobId) {
    return new Promise((resolve, reject) => {
      if (state.activeEventSource) {
        state.activeEventSource.close();
      }
      if (typeof EventSource === "undefined") {
        pollJobUntilDone(jobId).then(resolve, reject);
        return;
      }

      const es = new EventSource(`/api/tours/${encodeURIComponent(jobId)}/events`);
      state.activeEventSource = es;
      let settled = false;

      es.addEventListener("progress", (evt) => {
        try {
          const data = JSON.parse(evt.data);
          if (data.stage) updateStageProgress(data.stage);
        } catch (_) {
          // Ignore malformed keepalive payload.
        }
      });

      es.addEventListener("completed", (evt) => {
        settled = true;
        es.close();
        state.activeEventSource = null;
        try {
          const data = JSON.parse(evt.data);
          resolve(data.result);
        } catch (err) {
          reject(err);
        }
      });

      es.addEventListener("failed", (evt) => {
        settled = true;
        es.close();
        state.activeEventSource = null;
        try {
          const data = JSON.parse(evt.data);
          reject(new Error(data.error || "Walking tour generation failed."));
        } catch (_) {
          reject(new Error("Walking tour generation failed."));
        }
      });

      es.onerror = () => {
        if (settled) return;
        es.close();
        state.activeEventSource = null;
        pollJobUntilDone(jobId).then(resolve, reject);
      };
    });
  }

  async function handleGenerateRoute() {
    if (!state.startPoint || state.isGenerating) return;

    state.isGenerating = true;
    updateGenerateButtonState();
    els.errorBanner.classList.add("hidden");
    clearRenderedRoute();
    resetProgressUI();

    try {
      const response = await fetch("/api/tours/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          start_lat: state.startPoint.lat,
          start_lng: state.startPoint.lng,
          duration_minutes: state.durationMinutes,
          circular: state.circular,
        }),
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error || "Unable to start route generation.");
      }

      const result = await monitorJobProgress(data.job_id);
      renderTourResult(result);
    } catch (err) {
      els.errorBanner.textContent = err.message || "Unexpected error generating walking tour.";
      els.errorBanner.classList.remove("hidden");
      els.progressPanel.classList.add("hidden");
    } finally {
      state.isGenerating = false;
      updateGenerateButtonState();
    }
  }

  function wireControls() {
    els.durationChips.forEach((chip) => {
      chip.addEventListener("click", () => {
        els.durationChips.forEach((other) => {
          other.classList.remove("active");
          other.setAttribute("aria-checked", "false");
        });
        chip.classList.add("active");
        chip.setAttribute("aria-checked", "true");
        state.durationMinutes = Number(chip.dataset.minutes);
        updateGenerateButtonState();
      });
    });

    els.circularToggle.addEventListener("change", () => {
      state.circular = Boolean(els.circularToggle.checked);
      els.circularHint.textContent = state.circular
        ? "Returns to your starting point"
        : "One-way walk ending at a major landmark";
    });

    els.geolocateBtn.addEventListener("click", () => {
      if (!navigator.geolocation) {
        els.errorBanner.textContent = "Browser geolocation is not supported.";
        els.errorBanner.classList.remove("hidden");
        return;
      }
      navigator.geolocation.getCurrentPosition(
        (pos) => {
          const lat = pos.coords.latitude;
          const lng = pos.coords.longitude;
          if (state.map) {
            state.map.setCenter({ lat, lng });
            state.map.setZoom(15);
          }
          setStartPoint(lat, lng, `My Location (${lat.toFixed(4)}, ${lng.toFixed(4)})`);
        },
        () => {
          els.errorBanner.textContent = "Could not access your location. Click on the map to choose a starting point.";
          els.errorBanner.classList.remove("hidden");
        },
        { enableHighAccuracy: true, timeout: 8000 }
      );
    });

    els.generateBtn.addEventListener("click", handleGenerateRoute);
  }

  window.initWalkingToursMap = () => {
    const cfg = window.APP_CONFIG || {
      defaultCenter: { lat: 51.5074, lng: -0.1278 },
      defaultZoom: 14,
    };

    state.map = new google.maps.Map(document.getElementById("map"), {
      center: cfg.defaultCenter,
      zoom: cfg.defaultZoom,
      mapTypeControl: false,
      streetViewControl: false,
      fullscreenControl: true,
    });

    state.map.addListener("click", (event) => {
      if (!event.latLng || state.isGenerating) return;
      setStartPoint(event.latLng.lat(), event.latLng.lng());
    });

    if (google.maps.places?.Autocomplete && els.searchInput) {
      const autocomplete = new google.maps.places.Autocomplete(els.searchInput, {
        fields: ["geometry", "name", "formatted_address"],
      });
      autocomplete.addListener("place_changed", () => {
        const place = autocomplete.getPlace();
        if (!place?.geometry?.location) return;
        const lat = place.geometry.location.lat();
        const lng = place.geometry.location.lng();
        state.map.setCenter({ lat, lng });
        state.map.setZoom(15);
        setStartPoint(lat, lng, place.name || place.formatted_address);
      });
    }
  };

  wireControls();
  updateGenerateButtonState();
})();
